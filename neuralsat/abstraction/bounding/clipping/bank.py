from beartype import beartype
import torch
from ..intervals.bounds import Bounds
from ..intervals.propagation import propagate
from ..optimization.parameters import initialize
from ..propagation.crown import backward
from ...representation.wedges.identity import coordinate_objective
from ...representation.wedges.state import dense
from .halfspaces import Halfspaces
from .aliases import identical_boxes
from .publication import publish


@beartype
class PlaneBank:
    # Cache unconditional signed coordinate planes on immutable original input boxes.
    def __init__(self, graph, inputs):
        # Keep root geometry outside queued domain tensors and reserve a harmless missing row.
        self.graph = graph
        self.inputs = {name: Bounds.from_validated(value.lower.detach().clone(), value.upper.detach().clone())
                       for name, value in inputs.items()}
        self.aliases = identical_boxes(self.inputs)
        with torch.no_grad():
            self.values = propagate(graph, self.inputs)
        prototype = next(iter(inputs.values())).lower
        self.bias = prototype.new_zeros(1, 2)
        self.wedges = {name: prototype.new_zeros(1, 2, *value.lower.shape[1:]) for name, value in inputs.items()}
        self.indices = {}
        self.captured = set()
        self.bytes = 0

    def publish(self, name, roots, positions, result, settings):
        # Accept existing unconditional root certificates without another backward computation.
        publish(self, name, roots, positions, result, settings)

    def gather(self, name, roots, positions, settings, budget=None, active=None):
        # Retrieve lower planes for positive and negative coordinates in the requested batch order.
        roots_host, positions_host = self.aliases[roots].tolist(), positions.tolist()
        enabled = torch.ones_like(positions, dtype=torch.bool) if active is None else active
        active_host = enabled.tolist()
        missing = {}
        for root, coordinates, flags in zip(roots_host, positions_host, active_host, strict=True):
            for coordinate, flag in zip(coordinates, flags, strict=True):
                if flag and (root, name, coordinate) not in self.indices:
                    missing.setdefault(root, set()).add(coordinate)
        self.__fill(name, missing, settings, budget)
        indices = torch.tensor([[self.indices.get((root, name, coordinate), 0) if flag else 0
                                 for coordinate, flag in zip(coordinates, flags, strict=True)]
                                for root, coordinates, flags in zip(roots_host, positions_host, active_host, strict=True)],
                               device=roots.device, dtype=torch.long)
        selected = indices.flatten()
        batch, count = positions.shape
        bias = self.bias.index_select(0, selected).reshape(batch, count, 2).transpose(1, 2).reshape(batch, 2*count)
        wedges = {key: value.index_select(0, selected).reshape(batch, count, 2, *value.shape[2:])
                  .transpose(1, 2).reshape(batch, 2*count, *value.shape[2:]) for key, value in self.wedges.items()}
        return Halfspaces(wedges, bias), indices != 0

    def __fill(self, name, missing, settings, budget):
        # Compute missing rows only from root intervals without splits, beta terms, or mining premises.
        row_bytes = 2*(1+sum(value.lower[0].numel() for value in self.inputs.values()))*self.bias.element_size()
        pieces, keys = [], []
        available = max(0, (settings.clipping_cache_bytes-self.bytes)//row_bytes)
        for root, requested in missing.items():
            coordinates = sorted(requested)[:available-len(keys)]
            values = {key: Bounds.from_validated(value.lower[root:root+1], value.upper[root:root+1])
                      for key, value in self.values.items()}
            ancestors = self.graph.ancestors((name,))
            for start in range(0, len(coordinates), settings.clipping_chunk_size):
                if budget is not None and budget.expired:
                    break
                positions = torch.tensor(coordinates[start:start+settings.clipping_chunk_size],
                                         device=self.bias.device, dtype=torch.long)
                count = positions.numel()
                objective = coordinate_objective(values[name], positions, settings)
                state = initialize(ancestors, values, 2*count, settings)
                result = backward(ancestors, values, {name: objective}, state)
                bias = result.intercept.reshape(2, count).transpose(0, 1).detach()
                wedges = {}
                for key, interval in self.inputs.items():
                    value = dense(result.input_wedges[key]) if key in result.input_wedges else bias.new_zeros(1, 2*count, *interval.lower.shape[1:])
                    wedges[key] = value.reshape(2, count, *interval.lower.shape[1:]).transpose(0, 1).detach()
                pieces.append((wedges, bias))
                keys.extend((root, name, coordinate) for coordinate in coordinates[start:start+count])
            if len(keys) >= available:
                break
        if pieces:
            offset = self.bias.shape[0]
            self.bias = torch.cat((self.bias, *(bias for _, bias in pieces)))
            self.wedges = {key: torch.cat((value, *(wedges[key] for wedges, _ in pieces)))
                           for key, value in self.wedges.items()}
            self.indices.update({key: offset+index for index, key in enumerate(keys)})
            self.bytes += len(keys)*row_bytes
