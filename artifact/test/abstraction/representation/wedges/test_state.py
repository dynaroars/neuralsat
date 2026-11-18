import unittest
import torch
from neuralsat.abstraction import Bounds, BoundState, Graph, Node, backward
from neuralsat.abstraction.operators import Scale
from neuralsat.abstraction.representation.wedges import SparseWedge
from neuralsat.abstraction.representation.wedges.dispatch import propagate, concretize
from neuralsat.abstraction.representation.wedges.state import detach, retain
from neuralsat.settings import DEFAULTS


class Wrapped:
    # Wrap coefficient tensors to test extension of the shared wedge protocol.
    def __init__(self, value):
        # Retain a dense tensor behind the example wedge representation.
        self.value = value

    @property
    def shape(self):
        # Expose the tensor dimensions represented by the test coefficient wrapper.
        return self.value.shape

    def new_zeros(self, shape):
        # Allocate zeros with the wrapped tensor's device and dtype.
        return self.value.new_zeros(shape)

    def __add__(self, other):
        # Combine wrapped coefficient tensors reaching the same graph input.
        return Wrapped(self.value+getattr(other, 'value', other))


@propagate.register(Wrapped)
def propagate_wrapped(wedge, operator, inputs, slope):
    # Adapt wrapped coefficients to the shared backward-propagation interface.
    return operator.backward(wedge.value, inputs, slope)


@concretize.register(Wrapped)
def concretize_wrapped(wedge, bounds):
    # Minimize wrapped coefficients over the supplied input interval.
    return bounds.minimum(wedge.value)


class WedgeStateTests(unittest.TestCase):
    # Group regression checks for wedge state behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}

    def test_sparse_retention_matches_dense_for_batch_and_row_masks(self):
        # Check sparse retention matches dense for batch and row masks.
        current = torch.arange(24, **self.options).reshape(2, 3, 4).requires_grad_()
        best = -current.detach()
        for mask in (torch.tensor([True, False], device=DEFAULTS.device),
                     torch.tensor([[True, False, True], [False, True, False]], device=DEFAULTS.device)):
            selected = retain(SparseWedge.from_dense(current), SparseWedge.from_dense(best), mask)
            torch.testing.assert_close(selected.dense(), retain(current, best, mask))
            self.assertFalse(detach(selected).tensor.requires_grad)

    def test_new_representation_runs_through_unchanged_crown_traversal(self):
        # Check new representation runs through unchanged crown traversal.
        lower = torch.ones(2, 3, **self.options)
        graph = Graph(('x',), (Node('out', Scale(2), ('x',)),))
        values = {'x': Bounds(lower, lower+1), 'out': Bounds(2*lower, 2*lower+2)}
        wedge = torch.ones(2, 1, 3, **self.options)
        for name, factor in (('x', 1), ('out', 2)):
            result = backward(graph, values, {name: Wrapped(wedge)}, BoundState())
            torch.testing.assert_close(result.lower, factor*values['x'].minimum(wedge))
