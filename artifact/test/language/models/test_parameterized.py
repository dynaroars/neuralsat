import unittest
import torch

import neuralsat as ns
from artifact.support.mask_evaluation import evaluate
from neuralsat.language.applications.bitflip import ParameterBits, WordBits


class ParameterTests(unittest.TestCase):
    # Group regression checks for parameter behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        self.weight = torch.tensor([[1, -2, 3], [4, 5, -6]], dtype=torch.int8, device='cuda')
        self.bias = torch.tensor([7, -8], dtype=torch.int32, device='cuda')
        self.network = ns.Network('classifier', inputs={'x': (1, 3)}, outputs={'scores': (1, 2)},
                                  parameters={'weight': ns.Port((2, 3), 'int8'), 'bias': ns.Port((2,), 'int32')},
                                  parameter_values={'weight': self.weight, 'bias': self.bias})

    def test_mixed_storage_widths_and_distinct_budgets(self):
        # Check mixed storage widths and distinct budgets.
        masks = ns.BitMasks('flips', like=self.network.parameter_bits)
        self.assertEqual(masks.words['weight'].bits.shape, (2, 3, 8))
        self.assertEqual(masks.words['bias'].bits.shape, (2, 32))
        changed_words = ns.Count(masks != 0)
        bit_counts = ns.PopCount(masks)
        self.assertEqual(bit_counts.shape, (8,))
        values = {word.bits.value: torch.zeros(word.bits.shape, dtype=torch.bool, device='cuda')
                  for word in masks.words.values()}
        weight = values[masks.words['weight'].bits.value]
        bias = values[masks.words['bias'].bits.value]
        weight[0, 0, [0, 7]] = True
        weight[1, 2, 1] = True
        bias[0, [0, 31]] = True
        self.assertEqual(evaluate(changed_words, values).item(), 3)
        self.assertEqual(evaluate(bit_counts, values).tolist(), [2, 0, 0, 0, 0, 1, 2, 0])
        self.assertTrue(evaluate(ns.All(bit_counts <= 2), values).item())
        bias[0, 5] = True
        self.assertFalse(evaluate(ns.All(bit_counts <= 2), values).item())
        self.assertTrue(evaluate(changed_words <= 4, values).item())
        weight[0, 1, 0] = weight[0, 2, 0] = True
        self.assertFalse(evaluate(changed_words <= 4, values).item())

    def test_parameter_expression_does_not_mutate_original(self):
        # Check parameter expression does not mutate original.
        original_bits = self.network.parameter_bits
        flips = ns.BitMasks('flips', like=original_bits)
        perturbed = self.network.with_parameter_bits(original_bits ^ flips)
        x = ns.Tensor('x', shape=(1, 3))
        scores, original_scores = perturbed(x), self.network(x)
        attributes = dict(scores.attributes)
        self.assertEqual(attributes['parameter_names'], ('weight', 'bias'))
        self.assertEqual(dict(original_scores.attributes)['parameter_names'], ())
        self.assertIs(attributes['network'], self.network)
        self.assertEqual(scores.operands[1].operator, 'bitcast')
        self.assertEqual(scores.operands[1].operands[0].operator, 'bitxor')
        self.assertEqual(dict(scores.operands[1].attributes)['storage_dtype'], 'int8')
        self.weight.zero_()
        original = self.network.parameter_values['weight']
        self.assertEqual(evaluate(original, {}).tolist(), [[1, -2, 3], [4, 5, -6]])
        solver = ns.Solver(timeout=300)
        solver.add(ns.In(x, ns.Box(0, 1)))
        solver.add(ns.Count(flips != 0) <= 4)
        solver.add(ns.All(ns.PopCount(flips) <= 2))
        competitors = ns.Concat(scores[0, :0], scores[0, 1:])
        solver.add(ns.Any(competitors >= scores[0, 0]))
        self.assertEqual(set(solver.specification.symbols), {'x', "flips['weight']", "flips['bias']"})

    def test_generic_parameter_substitution_is_immutable(self):
        # Check generic parameter substitution is immutable.
        weight = ns.Tensor('weight', shape=(2, 3), dtype='int8')
        bias = ns.Tensor('bias', shape=(2,), dtype='int32')
        first = self.network.with_parameters({'weight': weight})
        second = first.with_parameters({'bias': bias})
        self.assertEqual(set(first.parameters), {'weight'})
        self.assertEqual(set(second.parameters), {'weight', 'bias'})
        with self.assertRaises(TypeError):
            first.parameters['bias'] = bias
        with self.assertRaises(ValueError):
            self.network.with_parameters({'unknown': weight})

    def test_rejects_incompatible_word_layout(self):
        # Check rejects incompatible word layout.
        bits = self.network.parameter_bits
        flips = ns.BitMasks('flips', like=bits)
        wrong = ParameterBits({'weight': WordBits(ns.Tensor('bad', shape=(2, 3, 16), dtype='bool'), 'int16'),
                               'bias': flips.words['bias']})
        with self.assertRaises(ValueError):
            bits ^ wrong
        with self.assertRaises(ValueError):
            self.network.with_parameter_bits(wrong)
        with self.assertRaises(ValueError):
            bits ^ ParameterBits({'bias': flips.words['bias']})
        with self.assertRaises(TypeError):
            bool(flips)


if __name__ == '__main__':
    unittest.main()
