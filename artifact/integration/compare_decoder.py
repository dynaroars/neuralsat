import ast
from dataclasses import replace
import importlib.util
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

from neuralsat.abstraction.operators.geometry import DecoderBranches
from neuralsat.abstraction.bounding.problems.exponential.relaxation import Relaxation
from neuralsat.settings import DEFAULTS


def reference_sources(root):
    # Load unchanged OD reference sources for artifact-only comparison.
    path = root/'code/abstraction/node/detection/polynomial.py'
    spec = importlib.util.spec_from_file_location('od_reference_polynomial', path)
    polynomial = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = polynomial
    spec.loader.exec_module(polynomial)
    namespace = {'np': np, 'torch': torch, 'product': product, 'ExpPoly': polynomial.ExpPoly,
                 'square_coefficients': polynomial.square_coefficients}
    for filename, names in (('decoder_branches.py', ('_decoder_branches',)),
                            ('branches.py', ('_linear', '_square_factor', 'planes'))):
        source = path.parent/filename
        tree = ast.parse(source.read_text())
        functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
        if {node.name for node in functions} != set(names):
            raise ValueError('Reference decoder function inventory changed.')
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    return polynomial, namespace


def reference_relaxation(operator, ranges, anchor, reference, threshold, polynomial, functions):
    # Construct the OD reference relaxation for the supplied decoder case.
    box = ranges.cpu().numpy()
    mid, radius = box.mean(1), np.maximum((box[:, 1]-box[:, 0])/2, DEFAULTS.fused_radius_floor)
    basis = operator.basis.cpu().numpy()
    center, transform = basis.T@mid, basis.T*radius
    expressions = functions['_decoder_branches'](anchor.cpu().numpy(), reference.cpu().numpy(), float(threshold))
    envelopes = [polynomial.hermite_enclosure(expression, center, transform, polynomial.HERMITE5) for expression in expressions]
    scale = float((reference[2:]-reference[:2]).prod())
    signed = [lo/scale for lo, _ in envelopes]+[-hi/scale for _, hi in envelopes]
    enclosures = [polynomial.bernstein(value) for value in signed]
    r = SimpleNamespace()
    r.reduction = torch.eye(4, dtype=torch.float64, device='cuda')
    r.center = torch.tensor(center, dtype=torch.float64, device='cuda')
    r.inverse = torch.tensor(basis/radius[:, None], dtype=torch.float64, device='cuda')
    r.mask = torch.tensor(radius > DEFAULTS.fused_active_radius, dtype=torch.float64, device='cuda')
    r.scale, r.degree = scale, signed[0].shape[0]-1
    r.coefficients = torch.tensor(np.array([entry[0] for entry in enclosures]), dtype=torch.float64, device='cuda')
    r.errors = torch.tensor([entry[2] for entry in enclosures], dtype=torch.float64, device='cuda')
    r.nodes = torch.tensor(enclosures[0][1], dtype=torch.float64, device='cuda')
    r.row = torch.arange(len(signed), device='cuda')
    r.slopes = (torch.tensor(np.array([functions['_linear'](value) for value in signed]), device='cuda')*r.mask).requires_grad_()
    r.factors = torch.tensor(np.array([functions['_square_factor'](value) for value in signed]), device='cuda').requires_grad_()
    r.shifts = torch.zeros_like(r.slopes, requires_grad=True)
    return r


def support(planes, lower, upper):
    # Evaluate the affine support bound used by the decoder comparison.
    low, bias, high, high_bias = planes
    rows, offsets = torch.cat((low, -high), -2), torch.cat((bias, -high_bias), -1)
    return (rows.clamp(min=0)*lower+rows.clamp(max=0)*upper).sum(-1)+offsets


def packed_parameters(reference):
    # Pack relaxation parameters into the layout expected by the reference implementation.
    return torch.cat((reference.slopes, reference.factors.flatten(-2), reference.shifts), -1)[None, None]


def reference_at(functions, reference, parameters):
    # Evaluate the reference decoder calculation at the selected input and parameters.
    state = SimpleNamespace(**vars(reference))
    values = parameters[0, 0]
    state.slopes, state.factors, state.shifts = values[:, :4], values[:, 4:20].reshape(-1, 4, 4), values[:, 20:]
    return functions['planes'](SimpleNamespace(relaxations={0: state}), 0)


def compare(root):
    # Compare fused decoder bounds and parameter layouts with the unchanged OD reference.
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required.')
    polynomial, functions = reference_sources(root)
    settings = replace(DEFAULTS, slope_dtype='float64')
    options = {'device': 'cuda', 'dtype': torch.float64}
    anchors = torch.tensor([[1., 1., 2., 2.], [2., -1., .7, 1.3]], **options)
    reference, threshold = torch.tensor([0., 0., 2., 2.], **options), torch.tensor(.5, **options)
    operator = DecoderBranches(anchors, reference, threshold, (2,), settings)
    centers = torch.tensor([[0., 0., 0., 0.], [.2, -.3, .1, -.2], [-.1, .3, -.4, .2]], **options)
    radii = torch.tensor([[.05, .1, .2, .15], [.4, .3, .5, .4], [0., 0., 0., 0.]], **options)
    maximum = 0.
    for index in range(len(centers)):
        selected = torch.tensor([index % len(anchors)], device='cuda')
        middle = centers[index:index+1]@operator.basis.T
        radius = radii[index:index+1]@operator.basis.abs().T
        lower, upper = middle-radius, middle+radius
        raw_lower, raw_upper = centers[index]-radii[index], centers[index]+radii[index]
        ours = Relaxation.build(operator.expression.select(selected), lower, upper, operator.basis,
                               operator.scale[selected], settings)
        old = reference_relaxation(operator, torch.stack((lower[0], upper[0]), -1), anchors[selected[0]], reference,
                                   threshold, polynomial, functions)
        torch.testing.assert_close(ours.coefficients[0], old.coefficients, rtol=0, atol=DEFAULTS.test_tolerance)
        torch.testing.assert_close(ours.errors[0], old.errors, rtol=0, atol=DEFAULTS.test_tolerance)
        parameters = packed_parameters(old).detach().requires_grad_()
        current_optimizer = torch.optim.Adam([parameters], lr=DEFAULTS.slope_learning_rate)
        old_optimizer = torch.optim.Adam([old.slopes, old.factors, old.shifts], lr=DEFAULTS.slope_learning_rate)
        best_current, best_reference = None, None
        for step in range(6):
            current_optimizer.zero_grad(set_to_none=True)
            old_optimizer.zero_grad(set_to_none=True)
            planes = ours.planes(parameters)
            a, b, c, d = planes
            planes = a@operator.basis, b, c@operator.basis, d
            reference_planes = functions['planes'](SimpleNamespace(relaxations={0: old}), 0)
            left = support(planes, raw_lower, raw_upper).flatten()
            right = support(reference_planes, raw_lower, raw_upper)
            matched = support(reference_at(functions, old, parameters), raw_lower, raw_upper)
            gap = (left-matched).abs().max().item()
            maximum = max(maximum, gap)
            torch.testing.assert_close(left, matched, rtol=0, atol=DEFAULTS.test_tolerance)
            a, b, c, d = ours.planes(packed_parameters(old))
            reverse = support((a@operator.basis, b, c@operator.basis, d), raw_lower, raw_upper).flatten()
            torch.testing.assert_close(reverse, right, rtol=0, atol=DEFAULTS.test_tolerance)
            best_current = left.detach() if best_current is None else torch.maximum(best_current, left.detach())
            best_reference = right.detach() if best_reference is None else torch.maximum(best_reference, right.detach())
            (-left.sum()).backward()
            (-right.sum()).backward()
            current_optimizer.step()
            old_optimizer.step()
        print(f'case {index}: all 17 branches and both directions agree at matched parameters along both optimization paths')
        print(f'independent optimizer best-bound difference: {(best_current-best_reference).min().item():.6g} to {(best_current-best_reference).max().item():.6g}')
    print(f'maximum bound difference: {maximum:.6g}')


if __name__ == '__main__':
    compare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/home/roars/paper-verify-object-detection'))
