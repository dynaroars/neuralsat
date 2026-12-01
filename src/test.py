
import warnings
warnings.filterwarnings(action='ignore')
import os
import tempfile
import unittest
import logging
import torch

from attacker.pgd_attack.util import check_adv_multi, serialize_specs
from helper.misc.check import check_solution
from helper.network.read_onnx import parse_onnx
from helper.spec.objective import parse_vnnlib
from helper.spec.read_vnnlib import read_vnnlib
from helper.misc.result import ReturnStatus
from verifier.verifier import Verifier 
from helper.misc.logger import logger
from setting import Settings



def extract_instance(net_path, vnnlib_path):
    model, input_shape, output_shape = parse_onnx(net_path)
    objectives = parse_vnnlib(vnnlib_path, input_shape)
    return model, input_shape, objectives

def reset_settings():
    Settings.__init__()
    Settings.setup(args=None)


class TestVerifier(unittest.TestCase):

    def test_mnist_sat(self):
        reset_settings()
        net_path = 'example/onnx/mnist-net_256x2.onnx'
        vnnlib_path = 'example/vnnlib/prop_1_0.05.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_mnist_sat" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.SAT)
        print(f'[PASSED] status: {status}')
        
        
    def test_mnist_gdvb_unsat(self):
        reset_settings()
        net_path = 'example/onnx/mnistfc-medium-net-151.onnx'
        vnnlib_path = 'example/vnnlib/prop_2_0.03.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_mnist_gdvb_unsat" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
        
    def test_mnist_unsat_wo_mip(self):
        reset_settings()
        Settings.use_mip_verify = False
        
        net_path = 'example/onnx/mnist-net_256x2.onnx'
        vnnlib_path = 'example/vnnlib/prop_1_0.03.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_mnist_unsat_wo_mip" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
        
    def test_mnist_unsat(self):
        reset_settings()
        net_path = 'example/onnx/mnist-net_256x2.onnx'
        vnnlib_path = 'example/vnnlib/prop_1_0.03.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_mnist_unsat" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
        
    def test_mnist_unsat_w_restart(self):
        reset_settings()
        Settings.use_mip_verify = False
        Settings.use_mip_tightening = False
        Settings.use_restart = True
        Settings.restart_visited_hidden_branches = 100
        
        net_path = 'example/onnx/mnist-net_256x2.onnx'
        vnnlib_path = 'example/vnnlib/prop_1_0.03.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_mnist_unsat_w_restart" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
        
    def test_mnist_unsat_w_stablize(self):
        reset_settings()
        Settings.use_mip_verify = False
        Settings.use_mip_tightening = True
        Settings.use_restart = False
        Settings.mip_tightening_timeout_per_neuron = 2.0
        
        net_path = 'example/onnx/mnist-net_256x2.onnx'
        vnnlib_path = 'example/vnnlib/prop_1_0.03.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_mnist_unsat_w_stablize" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
    def test_mnist_unsat_w_stablize_and_restart(self):
        reset_settings()
        Settings.use_mip_verify = False
        Settings.use_mip_tightening = True
        Settings.use_restart = True
        Settings.mip_tightening_timeout_per_neuron = 2.0
        Settings.restart_visited_hidden_branches = 100
        
        net_path = 'example/onnx/mnist-net_256x2.onnx'
        vnnlib_path = 'example/vnnlib/prop_1_0.03.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_mnist_unsat_w_stablize_and_restart" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
    def test_acas_unsat(self):
        reset_settings()
        net_path = 'example/onnx/ACASXU_run2a_1_1_batch_2000.onnx'
        vnnlib_path = 'example/vnnlib/prop_6.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_acas_unsat" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
    def test_acas_sat(self):
        reset_settings()
        net_path = 'example/onnx/ACASXU_run2a_1_9_batch_2000.onnx'
        vnnlib_path = 'example/vnnlib/prop_7.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_acas_sat" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.SAT)
        print(f'[PASSED] status: {status}')
        
        
    def test_nn4sys_unsat_1(self):
        reset_settings()
        net_path = 'example/onnx/mscn_128d.onnx'
        vnnlib_path = 'example/vnnlib/cardinality_0_100_128.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_nn4sys_unsat_1" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
        
        
    def test_nn4sys_unsat_2(self):
        reset_settings()
        net_path = 'example/onnx/pensieve_big_parallel.onnx'
        vnnlib_path = 'example/vnnlib/pensieve_parallel_55.vnnlib'
        device = 'cuda'

        print('\n\nRunning "test_nn4sys_unsat_2" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
    
    def test_cifar_unsat_1(self):
        reset_settings()
        net_path = 'example/onnx/cifar10_2_255_simplified.onnx'
        vnnlib_path = 'example/vnnlib/cifar10_spec_idx_4_eps_0.00784_n1.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_cifar_unsat_1" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=200,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)

    
    
    def test_cifar_unsat_2(self):
        reset_settings()
        net_path = 'example/onnx/convBigRELU__PGD.onnx'
        vnnlib_path = 'example/vnnlib/cifar10_spec_idx_95_eps_0.00784.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_cifar_unsat_2" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=200,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
    def test_cgan_unsat(self):
        reset_settings()
        net_path = 'example/onnx/cGAN_imgSz32_nCh_1.onnx'
        vnnlib_path = 'example/vnnlib/cGAN_imgSz32_nCh_1_prop_2_input_eps_0.020_output_eps_0.025.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_cgan_unsat" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=10,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
        
    def test_dist_shift_unsat(self):
        reset_settings()
        net_path = 'example/onnx/mnist_concat.onnx'
        vnnlib_path = 'example/vnnlib/index188_delta0.13.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_dist_shift_unsat" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
        
    def test_tllverifybench_unsat(self):
        reset_settings()
        net_path = 'example/onnx/tllBench_n=2_N=M=16_m=1_instance_1_1.onnx'
        vnnlib_path = 'example/vnnlib/property_N=16_1.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_tllverifybench_unsat" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')
        
        
    def test_vit_unsat(self):
        reset_settings()
        net_path = 'example/onnx/pgd_2_3_16.onnx'
        vnnlib_path = 'example/vnnlib/pgd_2_3_16_4021.vnnlib'
        device = 'cuda'

        print(f'\n\nRunning "test_vit_unsat" with', net_path, vnnlib_path)
        
        model, input_shape, objectives = extract_instance(net_path, vnnlib_path)
        model.to(device)
        
        verifier = Verifier(
            net=model, 
            input_shape=input_shape, 
            batch=1000,
            device=device,
        )
        
        status = verifier.verify(objectives)
        
        self.assertEqual(status, ReturnStatus.UNSAT)
        print(f'[PASSED] status: {status}')


class TestVnnlibTautology(unittest.TestCase):

    @staticmethod
    def _write_vnnlib(path, num_inputs, num_outputs, output_assertions, bounds=None):
        lines = [f'(declare-const X_{i} Real)' for i in range(num_inputs)]
        lines += [f'(declare-const Y_{i} Real)' for i in range(num_outputs)]
        for i in range(num_inputs):
            lo, hi = bounds[i] if bounds is not None else (-0.1, 0.1)
            lines.append(f'(assert (>= X_{i} {lo}))')
            lines.append(f'(assert (<= X_{i} {hi}))')
        lines.extend(output_assertions)
        with open(path, 'w') as fp:
            fp.write('\n'.join(lines) + '\n')

    @staticmethod
    def _acas_bounds():
        return [
            (0.6, 0.679857769),
            (-0.5, 0.5),
            (-0.5, 0.5),
            (0.45, 0.5),
            (-0.5, -0.45),
        ]

    @staticmethod
    def _assert_valid_cex(test_case, model, input_shape, adv, objectives, device):
        test_case.assertIsNotNone(adv)
        matched = False
        for idx in range(len(objectives.lower_bounds)):
            lb = objectives.lower_bounds[idx].view(input_shape).to(device)
            ub = objectives.upper_bounds[idx].view(input_shape).to(device)
            cs = objectives.cs[idx].to(device)
            rhs = objectives.rhs[idx].to(device)
            if bool(check_solution(model, adv, cs, rhs, lb, ub)):
                matched = True
                break
        test_case.assertTrue(matched)

    def test_read_vnnlib_tautology_rows(self):
        cases = [
            ('(assert (>= Y_0 Y_0))', [[0.0, 0.0, 0.0, 0.0, 0.0]], [0.0]),
            ('(assert (<= Y_0 Y_0))', [[0.0, 0.0, 0.0, 0.0, 0.0]], [0.0]),
            ('(assert (>= Y_0 Y_1))', [[-1.0, 1.0, 0.0, 0.0, 0.0]], [0.0]),
            ('(assert (<= Y_0 Y_1))', [[1.0, -1.0, 0.0, 0.0, 0.0]], [0.0]),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, (assertion, expected_mat, expected_rhs) in enumerate(cases):
                spec_path = os.path.join(tmpdir, f'case_{idx}.vnnlib')
                self._write_vnnlib(spec_path, 5, 5, [assertion], bounds=self._acas_bounds())
                parsed = read_vnnlib(spec_path)
                self.assertEqual(len(parsed), 1)
                _, spec_list = parsed[0]
                self.assertEqual(len(spec_list), 1)
                mat, rhs = spec_list[0]
                self.assertEqual(mat.tolist(), expected_mat)
                self.assertEqual(rhs.tolist(), expected_rhs)

    def test_acas_tautology_sat(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        net_path = 'example/onnx/ACASXU_run2a_1_1_batch_2000.onnx'
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, assertion in enumerate(['(assert (>= Y_0 Y_0))', '(assert (<= Y_0 Y_0))']):
                spec_path = os.path.join(tmpdir, f'acas_taut_{idx}.vnnlib')
                self._write_vnnlib(spec_path, 5, 5, [assertion], bounds=self._acas_bounds())
                for disable_fast_paths in (False, True):
                    reset_settings()
                    if disable_fast_paths:
                        Settings.use_attack = False
                        Settings.use_mip_verify = False
                    model, input_shape, objectives = extract_instance(net_path, spec_path)
                    orig_objectives = parse_vnnlib(spec_path, input_shape)
                    model.to(device)
                    verifier = Verifier(net=model, input_shape=input_shape, batch=1000, device=device)
                    status = verifier.verify(objectives)
                    self.assertEqual(status, ReturnStatus.SAT)
                    self._assert_valid_cex(self, model, input_shape, verifier.adv, orig_objectives, device)

    def test_mnist_tautology_sat_pgd_and_no_attack(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        net_path = 'example/onnx/mnist-net_256x2.onnx'
        # Verify check_adv_multi accepts equality (0 * y <= 0) directly
        x = torch.zeros(1, 1, 1, 784, device=device)
        output = torch.zeros(1, 1, 1, 10, device=device)
        data_min = torch.full((1, 1, 1, 784), -0.1, device=device)
        data_max = torch.full((1, 1, 1, 784), 0.1, device=device)
        cs = torch.zeros(1, 1, 10, device=device)
        rhs = torch.zeros(1, 1, device=device)
        serialized = serialize_specs(x.view(1, -1), cs, rhs)
        self.assertTrue(bool(check_adv_multi(x, output, serialized, data_max, data_min)))

        with tempfile.TemporaryDirectory() as tmpdir:
            spec_path = os.path.join(tmpdir, 'mnist_taut.vnnlib')
            self._write_vnnlib(spec_path, 784, 10, ['(assert (>= Y_0 Y_0))'])
            for disable_fast_paths in (False, True):
                reset_settings()
                if disable_fast_paths:
                    Settings.use_attack = False
                    Settings.use_mip_verify = False
                model, input_shape, objectives = extract_instance(net_path, spec_path)
                orig_objectives = parse_vnnlib(spec_path, input_shape)
                model.to(device)
                verifier = Verifier(net=model, input_shape=input_shape, batch=1000, device=device)
                status = verifier.verify(objectives)
                self.assertEqual(status, ReturnStatus.SAT)
                self._assert_valid_cex(self, model, input_shape, verifier.adv, orig_objectives, device)

    def test_disjunction_with_tautology_sat(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        net_path = 'example/onnx/ACASXU_run2a_1_1_batch_2000.onnx'
        assertion = '(assert (or (and (<= Y_0 -1000.0)) (and (>= Y_0 Y_0))))'
        with tempfile.TemporaryDirectory() as tmpdir:
            spec_path = os.path.join(tmpdir, 'disj_taut.vnnlib')
            self._write_vnnlib(spec_path, 5, 5, [assertion], bounds=self._acas_bounds())
            for disable_fast_paths in (False, True):
                reset_settings()
                if disable_fast_paths:
                    Settings.use_attack = False
                    Settings.use_mip_verify = False
                model, input_shape, objectives = extract_instance(net_path, spec_path)
                orig_objectives = parse_vnnlib(spec_path, input_shape)
                model.to(device)
                verifier = Verifier(net=model, input_shape=input_shape, batch=1000, device=device)
                status = verifier.verify(objectives)
                self.assertEqual(status, ReturnStatus.SAT)
                self._assert_valid_cex(self, model, input_shape, verifier.adv, orig_objectives, device)

    def test_conjunction_tautology_and_unsat(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        net_path = 'example/onnx/ACASXU_run2a_1_1_batch_2000.onnx'
        assertions = ['(assert (>= Y_0 Y_0))', '(assert (<= Y_0 -1000.0))']
        with tempfile.TemporaryDirectory() as tmpdir:
            spec_path = os.path.join(tmpdir, 'conj_unsat.vnnlib')
            self._write_vnnlib(spec_path, 5, 5, assertions, bounds=self._acas_bounds())
            for disable_fast_paths, force_split in [
                (False, None),
                (True, 'input'),
                (True, 'hidden'),
            ]:
                reset_settings()
                if disable_fast_paths:
                    Settings.use_attack = False
                    Settings.use_mip_verify = False
                model, input_shape, objectives = extract_instance(net_path, spec_path)
                model.to(device)
                verifier = Verifier(net=model, input_shape=input_shape, batch=1000, device=device)
                status = verifier.verify(objectives, force_split=force_split)
                self.assertEqual(status, ReturnStatus.UNSAT)

    def test_conjunction_tautology_and_sat(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        net_path = 'example/onnx/ACASXU_run2a_1_1_batch_2000.onnx'
        assertions = ['(assert (>= Y_0 Y_0))', '(assert (<= Y_0 1000.0))']
        with tempfile.TemporaryDirectory() as tmpdir:
            spec_path = os.path.join(tmpdir, 'conj_sat.vnnlib')
            self._write_vnnlib(spec_path, 5, 5, assertions, bounds=self._acas_bounds())
            reset_settings()
            model, input_shape, objectives = extract_instance(net_path, spec_path)
            orig_objectives = parse_vnnlib(spec_path, input_shape)
            model.to(device)
            verifier = Verifier(net=model, input_shape=input_shape, batch=1000, device=device)
            status = verifier.verify(objectives)
            self.assertEqual(status, ReturnStatus.SAT)
            self._assert_valid_cex(self, model, input_shape, verifier.adv, orig_objectives, device)
    
        
if __name__ == '__main__':
    # logger.setLevel(logging.INFO)
    logger.setLevel(logging.NOTSET)
    unittest.main()
    