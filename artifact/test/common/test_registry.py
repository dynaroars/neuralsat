import unittest
from neuralsat.common.registry import Registry


class RegistryTests(unittest.TestCase):
    # Group regression checks for registry behavior.
    def test_duplicate_registration_is_atomic(self):
        # Check duplicate registration is atomic.
        registry = Registry('test')
        registry.register('a')(int)
        with self.assertRaises(ValueError):
            registry.register('b', 'a')(str)
        self.assertEqual(dict(registry.entries), {'a': int})
        with self.assertRaises(TypeError):
            registry.entries['a'] = str

    def test_unknown_support_is_explicit(self):
        # Check unknown support is explicit.
        with self.assertRaisesRegex(NotImplementedError, 'missing'):
            Registry('test').resolve('missing')
