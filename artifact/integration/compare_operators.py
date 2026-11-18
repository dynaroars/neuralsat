import argparse
from pathlib import Path
import torch
from artifact.support.clad_functions import load_functions
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.operators.activation.softmax import Softmax
from neuralsat.abstraction.operators.normalization.layernorm import LayerNorm


def compare(root):
    # Compare the selected operator outputs with their reference calculations.
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required.')
    torch.manual_seed(DEFAULTS.test_seed)
    options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
    lower = torch.randn(3, 4, 16, **options)
    upper = lower+torch.rand_like(lower)*2
    wedge = torch.randn(3, 5, 4, 16, **options)
    references = {
        'softmax': load_functions(root/'softmax.py', ('_softmax_interval_bounds','_lse_factors','softmax_linear_relaxation')),
        'layernorm': load_functions(root/'layernorm.py', ('_pair_block','_pairwise_var_lo','_layernorm_intervals','_tie_weight','layernorm_linear_relaxation')),
    }
    softmax = Softmax()
    module = torch.nn.LayerNorm(16).to(**options)
    layernorm = LayerNorm(module)
    planes = references['softmax']['softmax_linear_relaxation'](lower, upper)
    check('softmax', softmax, Bounds(lower, upper), wedge, planes)
    planes = references['layernorm']['layernorm_linear_relaxation'](lower, upper, module.eps)
    check('layernorm', layernorm, Bounds(lower, upper), wedge, planes)


def check(name, operator, bounds, wedge, planes):
    # Check the numerical difference between a candidate calculation and its reference result.
    lk, lb, uk, ub = planes
    positive, negative = wedge.clamp(min=0), wedge.clamp(max=0)
    reference = torch.matmul(positive.unsqueeze(-2), lk[:, None]).squeeze(-2)+torch.matmul(negative.unsqueeze(-2), uk[:, None]).squeeze(-2)
    bias = (positive*lb[:, None]+negative*ub[:, None]).flatten(2).sum(-1)
    actual, actual_bias = operator.backward(wedge, (bounds,), None)
    torch.testing.assert_close(actual[0], reference, atol=DEFAULTS.test_tolerance, rtol=DEFAULTS.test_tolerance)
    torch.testing.assert_close(actual_bias, bias, atol=DEFAULTS.test_tolerance, rtol=DEFAULTS.test_tolerance)
    print(f'{name}: CLAD backward planes matched', flush=True)


def main():
    # Run shared-operator comparisons against selected unchanged CLAD functions.
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, required=True)
    compare(parser.parse_args().reference)


if __name__ == '__main__':
    main()
