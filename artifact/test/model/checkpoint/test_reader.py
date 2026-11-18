from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch

import neuralsat as ns
from neuralsat.model.checkpoint import load_checkpoint
from artifact.support.quantized_models import BranchedQuantized, BufferedAffine, IntegerAffine


class CheckpointTests(unittest.TestCase):
    # Group regression checks for checkpoint behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'classifier.pt'

    def test_branched_multi_input_output_model_and_mixed_storage(self):
        # Check branched multi input output model and mixed storage.
        saved = BranchedQuantized().cuda().eval()
        saved.right.weight.data.neg_()
        saved.right.scale.mul_(2)
        torch.save(saved.state_dict(), self.path)
        definition = BranchedQuantized().cuda().train()
        before = definition.right.weight.clone()
        net = ns.Network.from_quantized(self.path, model=definition,
                                        inputs={'x': (4, 3), 'z': (4, 3)},
                                        outputs={'sum': (4, 2), 'difference': (4, 2)})
        self.assertTrue(definition.training)
        self.assertFalse(net.source.model.training)
        torch.testing.assert_close(definition.right.weight, before)
        x, z = torch.randn(4, 3, device='cuda'), torch.randn(4, 3, device='cuda')
        torch.testing.assert_close(net.source.model(x, z), saved(x, z), rtol=0, atol=0)
        self.assertEqual(net.parameters['left.weight'].dtype, 'int8')
        self.assertEqual(net.parameters['left.bias'].dtype, 'int32')
        self.assertEqual(net.parameter_bits.words['left.weight'].bits.shape, (2, 3, 8))
        self.assertEqual(net.parameter_bits.words['left.bias'].bits.shape, (2, 32))
        mask = ns.BitMasks('flips', like=net.parameter_bits)
        symbolic_x, symbolic_z = ns.Tensor('x', shape=(4, 3)), ns.Tensor('z', shape=(4, 3))
        outputs = net.with_parameter_bits(net.parameter_bits ^ mask)(symbolic_x, symbolic_z)
        self.assertIs(dict(outputs[0].attributes)['call'], dict(outputs[1].attributes)['call'])
        self.assertEqual(len(dict(outputs[0].attributes)['parameter_names']), 4)

    def test_storage_dtype_mismatch_fails_without_mutating_definition(self):
        # Check storage dtype mismatch fails without mutating definition.
        model = IntegerAffine().cuda()
        state = model.state_dict()
        state['weight'] = state['weight'].float()
        torch.save(state, self.path)
        before = model.weight.clone()
        with self.assertRaisesRegex(TypeError, 'implicit conversion'):
            load_checkpoint(self.path, model=model)
        torch.testing.assert_close(model.weight, before)

    def test_strict_keys_shapes_and_state_dictionary_format(self):
        # Check strict keys shapes and state dictionary format.
        model = IntegerAffine().cuda()
        state = model.state_dict()
        invalid = [dict(state, unexpected=torch.tensor(0)), {'state_dict': state},
                   dict(state, weight=state['weight'][:, :1]), [1, 2]]
        for value in invalid:
            with self.subTest(value=type(value).__name__):
                torch.save(value, self.path)
                with self.assertRaises((ValueError, TypeError)):
                    load_checkpoint(self.path, model=model)

    def test_registered_buffer_storage_adapter(self):
        # Check registered buffer storage adapter.
        model = BufferedAffine().cuda()
        torch.save(model.state_dict(), self.path)
        net = ns.Network.from_quantized(self.path, model=model, inputs={'x': (2, 2)}, outputs={'y': (2, 2)})
        self.assertEqual(tuple(net.parameters), ('codes',))
        self.assertEqual(net.parameter_bits.words['codes'].dtype, 'int16')
        torch.testing.assert_close(net.source.model.scale, model.scale)
        x = torch.randn(2, 2, device='cuda')
        torch.testing.assert_close(net.source.model(x), model(x), rtol=0, atol=0)

    def test_shared_storage_has_one_mask_and_conflicts_are_rejected(self):
        # Check shared storage has one mask and conflicts are rejected.
        layer = IntegerAffine().cuda()
        model = torch.nn.ModuleDict({'first': layer, 'second': layer})
        state = model.state_dict()
        torch.save(state, self.path)
        loaded = load_checkpoint(self.path, model=model)
        self.assertEqual(set(loaded.parameters), {'first.weight', 'first.bias'})
        self.assertEqual(loaded.aliases['second.weight'], 'first.weight')
        self.assertIs(loaded.model.first, loaded.model.second)
        state['second.weight'] = state['second.weight'].clone() + 1
        torch.save(state, self.path)
        with self.assertRaisesRegex(ValueError, 'shared model storage'):
            load_checkpoint(self.path, model=model)

    def test_tied_parameters_across_distinct_modules(self):
        # Check tied parameters across distinct modules.
        model = torch.nn.ModuleDict({'first': IntegerAffine(), 'second': IntegerAffine()}).cuda()
        model.second.weight = model.first.weight
        torch.save(model.state_dict(), self.path)
        loaded = load_checkpoint(self.path, model=model)
        self.assertEqual(len(loaded.parameters), 3)
        self.assertEqual(loaded.aliases['second.weight'], 'first.weight')
        self.assertIs(loaded.model.first.weight, loaded.model.second.weight)

    def test_native_per_channel_metadata_and_bias_width(self):
        # Native packed tensors are read on CPU; decoded arithmetic is checked on CUDA.
        module = torch.ao.nn.quantized.Linear(3, 2)
        weights = torch.tensor([[1., -2., 3.], [-4., 5., -6.]])
        scale = torch.tensor([0.25, 0.125], dtype=torch.float64)
        zero = torch.tensor([2, -3], dtype=torch.int64)
        module.set_weight_bias(torch.quantize_per_channel(weights, scale, zero, 0, torch.qint8), torch.tensor([0.5, -1.]))
        module.scale, module.zero_point = 0.125, 4
        torch.save(module.state_dict(), self.path)
        net = ns.Network.from_quantized(self.path, model=torch.ao.nn.quantized.Linear(3, 2),
                                        inputs={'x': (1, 3)}, outputs={'y': (1, 2)})
        stored = net.source.parameters['weight']
        self.assertEqual(stored.quantization.axis, 0)
        self.assertEqual(stored.quantization.dtype, torch.qint8)
        torch.testing.assert_close(stored.quantization.scale.cuda(), scale.cuda(), rtol=0, atol=0)
        torch.testing.assert_close(stored.quantization.zero_point.cuda(), zero.cuda(), rtol=0, atol=0)
        decoded = (stored.storage.cuda().double() - zero.cuda()[:, None]) * scale.cuda()[:, None]
        torch.testing.assert_close(decoded, weights.cuda().double(), rtol=0, atol=0)
        self.assertEqual(net.parameter_bits.words['weight'].bits.shape, (2, 3, 8))
        self.assertEqual(net.parameter_bits.words['bias'].bits.shape, (2, 32))
        self.assertEqual(net.source.model.scale, module.scale)
        self.assertEqual(net.source.model.zero_point, module.zero_point)

    def test_native_per_tensor_metadata(self):
        # Check native per tensor metadata.
        module = torch.ao.nn.quantized.Linear(2, 2, bias_=False)
        weights = torch.tensor([[1., -2.], [3., -4.]])
        module.set_weight_bias(torch.quantize_per_tensor(weights, 0.125, -2, torch.qint8), None)
        torch.save(module.state_dict(), self.path)
        loaded = load_checkpoint(self.path, model=torch.ao.nn.quantized.Linear(2, 2, bias_=False))
        stored = loaded.parameters['weight']
        self.assertEqual(tuple(loaded.parameters), ('weight',))
        self.assertIsNone(stored.quantization.axis)
        decoded = (stored.storage.cuda().double() - stored.quantization.zero_point.cuda()) * stored.quantization.scale.cuda()
        torch.testing.assert_close(decoded, weights.cuda().double(), rtol=0, atol=0)

    def test_packed_dtype_is_not_inferred_from_unpacked_values(self):
        # Check packed dtype is not inferred from unpacked values.
        model = torch.ao.nn.quantized.dynamic.Linear(2, 2, dtype=torch.float16)
        torch.save(model.state_dict(), self.path)
        with self.assertRaisesRegex(NotImplementedError, 'storage adapter'):
            load_checkpoint(self.path, model=model)


if __name__ == '__main__':
    unittest.main()
