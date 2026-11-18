from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.compiler.domains.memo import CompilationMemo, IdentityMemo
from neuralsat.compiler.domains.views import predicate
from neuralsat.compiler.domains.checks import combine, intersect
from neuralsat.language.numerics.enclosure_cache import EnclosureCache
from neuralsat.language.numerics.precision import enclose
from neuralsat.language.core.expression import Expression, constant


class CompilationMemoTests(unittest.TestCase):
    # Verify scoped reuse without changing exact boundaries, broadcast indices, or cache limits.
    def test_cached_predicate_none_and_eviction(self):
        # Cache successful and unsupported expressions while keeping evicted identities independent.
        memo = CompilationMemo(replace(DEFAULTS, compiler_predicate_cache_entries=1))
        x = ns.Tensor('x', shape=(2,))
        expression = x >= 0
        first = predicate(expression, memo)
        self.assertIs(predicate(expression, memo), first)
        unsupported = x+1 >= 0
        self.assertIsNone(predicate(unsupported, memo))
        with patch('neuralsat.compiler.domains.views.__predicate', side_effect=AssertionError('Repeated recognition')):
            self.assertIsNone(predicate(unsupported, memo))
        self.assertIsNone(memo.predicates.get((expression,)))
        self.assertIsNot(predicate(expression, memo), first)
        disabled = IdentityMemo(0)
        disabled.put((expression,), first)
        self.assertFalse(disabled.entries)

    def test_broadcast_reversed_and_group_identity(self):
        # Reuse grouped checks while preserving equality, reverse comparisons, and broadcast coordinates.
        x = ns.Tensor('x', shape=(2, 3))
        value = constant(torch.tensor([1., 2., 3.], dtype=torch.float64))
        memo = CompilationMemo(DEFAULTS)
        for relation, reverse in (('<', '>'), ('<=', '>='), ('>', '<'), ('>=', '<='), ('=', '=')):
            expression = Expression(relation, (value, x), sort='Bool', shape=(2, 3))
            check = predicate(expression, memo)
            self.assertEqual(check.relation, reverse)
            self.assertEqual(check.values, (Fraction(1), Fraction(2), Fraction(3))*2)
            self.assertEqual(check.indices.flatten().tolist(), list(range(6)))
            grouped = combine((check,), memo)
            self.assertIs(combine((check,), memo), grouped)
            self.assertEqual(grouped[0].values, check.values)
        check = predicate(x[0] >= 0, memo)
        grouped = combine((check,), memo)
        check.indices.add_(3)
        self.assertIsNot(combine((check,), memo), grouped)

    def test_shared_endpoints_preserve_strict_exact_checks(self):
        # Compute each exact scalar enclosure once and reuse the same device data for inference and checks.
        memo = CompilationMemo(DEFAULTS)
        x = ns.Tensor('x', shape=(2,))
        limit = Fraction('0.100000000000000000000000000000000000001')
        check = combine((predicate(x < limit, memo),), memo)[0]
        intervals = {'x': [torch.full((2,), -1.), torch.full((2,), 1.)]}
        with patch('neuralsat.language.numerics.enclosure_cache.enclose', wraps=enclose) as convert:
            intersect(check, intervals, replace(DEFAULTS, device='cpu', dtype='float32'))
            ceiling = intervals['x'][1][None]
            self.assertFalse(bool(check.possible({'x': Bounds(ceiling, ceiling)}).any()))
            check.working(ceiling)
            self.assertEqual(convert.call_count, 1)
            check.working(ceiling.double())
            self.assertEqual(convert.call_count, 2)
        self.assertFalse(check.check({'x': ceiling[0]}))
        self.assertIs(check.working(ceiling), check.working(ceiling.clone()))

    def test_working_indices_refresh_after_mutation(self):
        # Replace stale index data without adding cache entries or rounding the unchanged limits again.
        x = ns.Tensor('x', shape=(2,))
        check = predicate(x[0] >= 1)
        values = torch.tensor([[0., 2.]])
        inputs = {'x': Bounds(values, values)}
        before = check.working(values)
        self.assertFalse(bool(check.possible(inputs).item()))
        check.indices.fill_(1)
        after = check.working(values)
        self.assertIsNot(before, after)
        self.assertIs(before[1], after[1])
        self.assertEqual(len(check.limits), 1)
        self.assertTrue(bool(check.possible(inputs).item()))

    def test_enclosure_cache_exactness_and_capacity(self):
        # Preserve arbitrary rational rounding and evict oldest entries under the configured scalar limit.
        cache = EnclosureCache(2)
        values = (Fraction('0.12345678901234567890123456789'), Fraction(-1, 3), Fraction(2)**2000)
        for dtype in ('float32', 'float64'):
            for value in values:
                result = cache.enclose(value, dtype=dtype)
                self.assertEqual(result, enclose(value, dtype=dtype))
                self.assertIs(cache.enclose(value, dtype=dtype), result)
                self.assertLessEqual(len(cache.entries), 2)
        with self.assertRaises(ValueError):
            cache.enclose(Fraction(0), dtype='float16')
        self.assertEqual(len(cache.entries), 2)
        with self.assertRaises(ValueError):
            replace(DEFAULTS, compiler_group_cache_entries=-1)
