from unittest.mock import patch
import unittest
import torch
import neuralsat as ns
from neuralsat.common.precision import scope


class FailingExecution:
    # Observe precision inside public solver execution before raising a controlled failure.
    def __init__(self):
        # Retain the backend flags seen by the solver driver.
        self.observed = None

    def __call__(self, *args, **kwargs):
        # Record effective arithmetic flags and exercise exception cleanup.
        self.observed = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        raise RuntimeError('Controlled execution failure')


class PrecisionTests(unittest.TestCase):
    # Verify that public solving and nested abstraction calls restore caller precision after failure.
    def test_public_execution_restores_precision_after_failure(self):
        # Keep both check and optimize under strict float32 arithmetic without leaking backend changes.
        initial = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        with scope(True):
            for operation, driver in (('check', 'verification'), ('optimize', 'optimize')):
                recorder = FailingExecution()
                solver = ns.Solver()
                arguments = () if operation == 'check' else (ns.Tensor('x', shape=()),)
                with patch('neuralsat.solver.'+driver+'.run', recorder):
                    with self.assertRaisesRegex(RuntimeError, 'Controlled execution failure'):
                        getattr(solver, operation)(*arguments)
                self.assertEqual(recorder.observed, (False, False))
                self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
                self.assertTrue(torch.backends.cudnn.allow_tf32)
        self.assertEqual((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32), initial)
