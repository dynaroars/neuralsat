import unittest
import torch
from neuralsat.abstraction.constraints.hidden.sparse import HiddenCuts, allocate


class IncidenceTests(unittest.TestCase):
    # Compare prepared sparse cuts with dense coefficient contraction and multiplier gradients.
    def setUp(self):
        # Exercise independent verification batches and multiple objectives on CUDA.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        torch.manual_seed(71)
        self.names, self.shapes = ('a', 'b', 'unused'), ((2, 3), (4,), (2,))
        prototype = torch.zeros(3, 2, device='cuda', dtype=torch.float64)
        self.data = allocate(prototype, 5, 7)
        self.data['node'].copy_(torch.randint(0, 2, self.data['node'].shape, device='cuda'))
        self.data['coordinate'].copy_(torch.randint(0, 4, self.data['coordinate'].shape, device='cuda'))
        self.data['coefficient'].copy_(torch.randn_like(self.data['coefficient']))
        self.data['coefficient'][..., -1] = 0
        self.data['active'].copy_(torch.rand_like(self.data['rhs']) > .3)
        self.data['rhs'].copy_(torch.randn_like(self.data['rhs']))
        self.data['active'][1].zero_()

    def test_values_and_gradients(self):
        # Preserve repeated literals, inactive objectives, and gradients through every cut multiplier.
        cut = HiddenCuts('test', 'value', self.names, self.shapes, self.data)
        self.assertEqual(cut.nodes, ('a', 'b'))
        actual_beta = torch.rand_like(self.data['rhs'], requires_grad=True)
        expected_beta = actual_beta.detach().clone().requires_grad_(True)
        actual, bias = cut.terms(actual_beta)
        expected = {}
        for index, (name, shape) in enumerate(zip(self.names[:2], self.shapes[:2])):
            dense = expected_beta.new_zeros(*expected_beta.shape, torch.Size(shape).numel())
            coefficient = self.data['coefficient']*(self.data['node'] == index)*self.data['active'][..., None]
            dense.scatter_add_(3, self.data['coordinate'], coefficient)
            expected[name] = torch.einsum('bqc,bqcn->bqn', expected_beta, dense).reshape(3, 2, *shape)
            torch.testing.assert_close(actual[name], expected[name])
        expected_bias = -(expected_beta*self.data['rhs']*self.data['active']).sum(-1)
        torch.testing.assert_close(bias, expected_bias)
        actual_loss = bias.square().sum()+sum(value.square().sum() for value in actual.values())
        expected_loss = expected_bias.square().sum()+sum(value.square().sum() for value in expected.values())
        torch.testing.assert_close(torch.autograd.grad(actual_loss, actual_beta)[0],
                                   torch.autograd.grad(expected_loss, expected_beta)[0])

    def test_empty_and_inactive_banks(self):
        # Return no graph terms when there are no active literals without indexing padded nodes.
        for capacity in (0, 5):
            data = allocate(self.data['rhs'][..., 0], capacity, 1)
            cut = HiddenCuts('empty', 'value', self.names, self.shapes, data)
            terms, bias = cut.terms(torch.zeros_like(data['rhs']))
            self.assertEqual(cut.nodes, ())
            self.assertEqual(terms, {})
            torch.testing.assert_close(bias, torch.zeros_like(bias))

    def test_coefficient_precision(self):
        # Preserve float64 coefficients when multiplier parameters use float32 storage.
        cut = HiddenCuts('mixed', 'value', self.names, self.shapes, self.data)
        multiplier = torch.ones_like(self.data['rhs'], dtype=torch.float32, requires_grad=True)
        terms, bias = cut.terms(multiplier)
        self.assertTrue(all(value.dtype == torch.float64 for value in terms.values()))
        self.assertEqual(bias.dtype, torch.float64)
        loss = bias.sum()+sum(value.sum() for value in terms.values())
        self.assertTrue(bool(torch.isfinite(torch.autograd.grad(loss, multiplier)[0]).all()))

    def test_invalid_active_indices(self):
        # Reject malformed active coordinates without interpreting negative indices as valid graph nodes.
        for field, value in (('node', -1), ('node', len(self.names)), ('coordinate', -1), ('coordinate', 100)):
            data = {name: tensor.clone() for name, tensor in self.data.items()}
            data['active'][0, 0, 0] = True
            data['coefficient'][0, 0, 0, 0] = 1
            data[field][0, 0, 0, 0] = value
            with self.assertRaises(ValueError):
                HiddenCuts('invalid', 'value', self.names, self.shapes, data)
