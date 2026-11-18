import argparse
from pathlib import Path
import sys
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.model import load_onnx
from neuralsat.abstraction import Bounds, BoundState, backward, optimize, refine


def compare(reference, model_path, spec_path):
    # Compare a trained model's intermediate and optimized bounds with the reference verifier.
    sys.path[:0] = [str(reference/'src'), str(reference/'src'/'abstractor')]
    from helper.spec.read_vnnlib import _read_vnnlib
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU fallback prohibited.')
    dtype = getattr(torch, DEFAULTS.dtype)
    torch.set_default_dtype(dtype)
    loaded = load_onnx(model_path)
    if len(loaded.inputs) != 1 or len(loaded.outputs) != 1:
        raise NotImplementedError('This comparison adapter expects one input/output.')
    name, shape = next(iter(loaded.inputs.items()))
    if shape[0] != 1:
        raise ValueError('This legacy single-image comparison requires model batch one.')
    specifications = _read_vnnlib(str(spec_path))
    for case, (box, disjunction) in enumerate(specifications):
        interval = torch.as_tensor(box, device=DEFAULTS.device, dtype=dtype)
        lower, upper = interval[:, 0].reshape(1, *shape), interval[:, 1].reshape(1, *shape)
        reference_objective = torch.cat([torch.as_tensor(matrix, device=DEFAULTS.device, dtype=dtype) for matrix, _ in disjunction])[None]
        bounds = refine(loaded.graph, {name: Bounds(lower, upper)})
        objective = reference_objective.reshape(1, reference_objective.shape[1], *bounds[loaded.outputs[0]].lower.shape[1:])
        plain = backward(loaded.graph, bounds, {loaded.outputs[0]: objective}, BoundState()).lower
        optimized = optimize(loaded.graph, bounds, {loaded.outputs[0]: objective},
                             joint_inputs={name: Bounds(lower, upper)})
        baseline = BoundedModule(loaded.model.eval(), torch.zeros_like(lower[0]), bound_opts={'conv_mode': 'matrix', 'sparse_features_alpha': False, 'sparse_spec_alpha': False}, device=DEFAULTS.device)
        data = BoundedTensor(lower[0], PerturbationLpNorm(x_L=lower[0], x_U=upper[0]))
        base, _ = baseline.compute_bounds(x=(data,), C=reference_objective, method='CROWN', bound_upper=False)
        print(f'{model_path.name} case={case} plain minimum improvement={(plain-base).min().item():.12g}', flush=True)
        baseline.set_bound_opts({'optimize_bound_args': {'iteration': DEFAULTS.slope_iterations,
            'lr_alpha': DEFAULTS.slope_learning_rate, 'lr_decay': DEFAULTS.learning_rate_decay,
            'fix_interm_bounds': True, 'use_shared_alpha': False, 'enable_alpha_crown': True}})
        alpha, _ = baseline.compute_bounds(x=(data,), C=reference_objective, method='CROWN-Optimized', bound_upper=False)
        reference_relus = [node for node in baseline.nodes() if type(node).__name__ == 'BoundRelu']
        own_relus = [node for node in loaded.graph.nodes if type(node.operator).__name__ == 'ReLU']
        reference_state = BoundState()
        for original, own in zip(reference_relus, own_relus, strict=True):
            target = bounds[own.parents[0]]
            difference = min((target.lower[0]-original.inputs[0].lower).min().item(), (original.inputs[0].upper-target.upper[0]).min().item())
            print(f'optimized intermediate {own.name}: minimum improvement={difference:.12g}', flush=True)
            slopes = original.alpha[baseline.final_name][0]
            reference_state.slope[own.name] = slopes.transpose(0, 1).unsqueeze(2).detach()
        replay = backward(loaded.graph, bounds, {loaded.outputs[0]: objective}, reference_state).lower
        print(f'reference-alpha replay minimum improvement={(replay-alpha).min().item():.12g}', flush=True)
        improvement = (optimized.result.lower-alpha).min().item()
        print(f'{model_path.name} case={case} optimized minimum improvement={improvement:.12g}', flush=True)
        fixed = dict(bounds)
        fixed_reference = {}
        for original, own in zip(reference_relus, own_relus, strict=True):
            value = original.inputs[0]
            fixed[own.parents[0]] = Bounds(value.lower.detach().unsqueeze(0), value.upper.detach().unsqueeze(0))
            fixed_reference[value.name] = (value.lower.detach(), value.upper.detach())
        baseline.init_alpha(x=(data,), c=reference_objective, bound_lower=True, bound_upper=False, interm_bounds=fixed_reference)
        baseline.set_bound_opts({'optimize_bound_args': {'init_alpha': False}})
        fixed_alpha, _ = baseline.compute_bounds(x=(data,), C=reference_objective, method='CROWN-Optimized', bound_upper=False, interm_bounds=fixed_reference)
        ours_fixed = optimize(loaded.graph, fixed, {loaded.outputs[0]: objective}).result.lower
        print(f'matched-fixed-interval optimizer minimum improvement={(ours_fixed-fixed_alpha).min().item():.12g}', flush=True)
        if (plain < base-DEFAULTS.test_tolerance).any() or improvement < -DEFAULTS.test_tolerance:
            raise AssertionError('Bound parity failed; the integration is incomplete.')


def main():
    # Compare intermediate and optimized bounds on existing trained model files.
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    args = parser.parse_args()
    compare(args.reference, args.model, args.spec)


if __name__ == '__main__':
    main()
