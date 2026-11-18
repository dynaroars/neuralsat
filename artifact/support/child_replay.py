from contextlib import nullcontext
import csv
from pathlib import Path
from unittest.mock import patch
from neuralsat.abstraction.bounding.problems import margins
from neuralsat.abstraction.bounding.intervals.policies import Fixed
import torch
from neuralsat.search.policies.activation import children
from artifact.support.reference_history import restore


class ChildReplay:
    # Compare optimized children on the unchanged reference trajectory without replacing its returned bounds.
    def __init__(self, replay, output):
        # Create a separate diagnostic report whose wall-clock cost is excluded from performance claims.
        self.replay = replay
        self.output = output
        path = Path(output)
        self.stream = path.with_name(path.stem+'.children.tsv').open('w', newline='')
        self.writer = csv.writer(self.stream, delimiter='\t')
        self.writer.writerow(('iteration', 'parent', 'side', 'depth', 'native_margin', 'reference_margin', 'difference', 'native_raw_margin', 'parent_margin', 'fixed_intermediate_margin', 'native_iterations', 'reference_iterations'))

    def prepare(self, abstractor, params, decisions):
        # Snapshot full parent split state before the original child optimizer mutates its module.
        replay = self.replay
        batch = replay.prepare(abstractor, params)
        names = tuple(node.name for node in abstractor.net.split_nodes)
        if len(names) != len(replay.names) or len(set(names)) != len(names):
            raise ValueError('Reference split nodes must map one-to-one to native branch nodes.')
        for original, native in zip(names, replay.names, strict=True):
            expected = (len(batch), 1, *params.lower_bounds[original].shape[1:])
            if tuple(batch.cache.tensors['lower', native].shape) != expected:
                raise ValueError('Reference split-node features do not match the explicit native node mapping.')
        restore(batch, names, params.histories, params.betas)
        batch.tensors['bound',] = (params.output_lbs.to(batch.tensors['bound',])-params.rhs.to(batch.tensors['bound',])).flatten().clone()
        device = batch.tensors['bound',].device
        nodes = torch.tensor([names.index(decision[0]) for decision in decisions], device=device)
        coordinates = torch.tensor([decision[1] for decision in decisions], device=device)
        points = batch.tensors['bound',].new_tensor([decision[2] for decision in decisions])
        return children(batch, nodes, coordinates, points, replay.names)

    def compare(self, batch, result, observation=None):
        # Compare every actual chosen child's native retained margin with the original retained certificate.
        replay = self.replay
        _, _, _, lower = replay.problem.bound(batch.inputs, replay.settings, replay.budget, batch.cache)
        from artifact.support.gradient_replay import NativeSteps, write
        native = NativeSteps() if observation is not None else None
        with patch.object(margins, 'refine', fixed_refinement), native if native is not None else nullcontext():
            _, _, _, fixed = replay.problem.bound(batch.inputs, replay.settings, replay.budget, batch.cache)
        if observation is not None:
            write(self.output, observation, native, replay, batch)
        fixed = torch.maximum(fixed, batch.tensors['bound',])
        raw = lower
        lower = torch.maximum(raw, batch.tensors['bound',])
        reference = (result.output_lbs.to(lower)-result.rhs.to(lower)).reshape(len(batch), -1).amax(1)
        half = len(batch)//2
        for index in range(len(batch)):
            self.writer.writerow((replay.iteration-1, index % half, 'positive' if index < half else 'negative',
                int(batch.tensors['depth',][index]), float(lower[index]), float(reference[index]),
                float(lower[index]-reference[index]), float(raw[index]), float(batch.tensors['bound',][index]), float(fixed[index]), replay.settings.branch_iterations, 20))
        self.stream.flush()

    def close(self):
        # Flush diagnostic comparisons at the end of the reference execution.
        self.stream.close()


def fixed_refinement(graph, inputs, settings, *, cache, **options):
    # Isolate reference-style inherited intermediate bounds without altering either solver's production implementation.
    return Fixed().intervals(graph, inputs, cache)
