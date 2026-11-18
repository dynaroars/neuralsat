from beartype import beartype
import torch
from pyscipopt import Model, quicksum
from ...abstraction.representation.wedges.sparse import SparseWedge
from ...abstraction.representation.wedges.dispatch import propagate
from .coefficients import rows


@beartype
class LeafModel:
    # Encode an affine computation region as node equations with bounded continuous variables.
    def __init__(self, graph, values, settings, budget):
        # Allocate bounded node variables and generate exact local affine equations in GPU chunks.
        self.model = Model()
        self.model.hideOutput()
        self.variables = {}
        self.settings, self.budget = settings, budget
        for name, value in values.items():
            self.__check_budget()
            self.variables[name] = [self.model.addVar(lb=float(lower), ub=float(upper))
                                    for lower, upper in zip(value.lower.flatten().tolist(), value.upper.flatten().tolist(), strict=True)]
        for node in graph.nodes:
            self.__equations(node, values)

    def __equations(self, node, values):
        # Reuse registered exact backward maps to connect each output coordinate to its parents.
        output = values[node.name].lower
        width = output.numel()
        inputs = tuple(values[name] for name in node.parents)
        elements = width+sum(value.lower.numel() for value in inputs)
        chunk = min(self.settings.intermediate_chunk_size, max(1, self.settings.leaf_coefficient_elements//elements))
        for start in range(0, width, chunk):
            self.__check_budget()
            count = min(chunk, width-start)
            row_ids = torch.arange(count, device=output.device)
            indices = torch.stack((torch.zeros_like(row_ids), row_ids, row_ids+start))
            tensor = torch.sparse_coo_tensor(indices, output.new_ones(count), (1, count, width))
            wedge = SparseWedge(tensor, tuple(output.shape[1:]))
            parents, bias = propagate(wedge, node.operator, inputs, None)
            coefficients = [(name, rows(value, count))
                            for name, value in zip(node.parents, parents, strict=True) if value is not None]
            intercepts = bias.flatten().detach().cpu().tolist()
            for row in range(count):
                terms = []
                for name, value in coefficients:
                    terms.extend(coefficient*self.variables[name][coordinate] for coordinate, coefficient in value[row])
                self.model.addCons(self.variables[node.name][start+row] == quicksum(terms)+intercepts[row])

    def expression(self, terms):
        # Construct one sparse linear expression from named node coefficient tensors.
        values = []
        for name, coefficient in terms.items():
            flat = coefficient.flatten().detach().cpu()
            values.extend(float(flat[index])*self.variables[name][index] for index in flat.nonzero().flatten().tolist())
        return quicksum(values)

    def __check_budget(self):
        # Abort model construction at node and chunk boundaries when the shared deadline expires.
        if self.budget.expired:
            self.model.freeProb()
            raise TimeoutError('Leaf construction exceeded the shared deadline.')
