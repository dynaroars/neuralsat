import argparse
from dataclasses import replace
from pathlib import Path
import sys
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.model import load_onnx
from neuralsat.common.budget import Budget
from neuralsat.search.policies.fsb import FSB
from neuralsat.search.domains.storage import DomainStorage
from artifact.support.reference_bounds import compare_root, compare_optimized


def compare(args):
    # Compare production specification batching and two FSB generations against unchanged reference APIs.
    import neuralsat as ns
    from neuralsat.common.discovery import discover
    from neuralsat.compiler.verification.clauses import groups
    from neuralsat.compiler.verification.packing import pack
    from neuralsat.solver.tasks.verification import VerificationTask
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback.')
    sys.path[:0] = [str(args.reference/'src')]
    from abstractor.auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    from helper.spec.read_vnnlib import _read_vnnlib
    from helper.network.read_onnx import parse_onnx
    torch.backends.cuda.matmul.allow_tf32 = DEFAULTS.allow_tf32
    torch.backends.cudnn.allow_tf32 = DEFAULTS.allow_tf32
    torch.set_num_threads(4)
    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.manual_seed(17)
    settings = replace(DEFAULTS, dtype=args.dtype, test_tolerance=1e-5 if args.dtype == 'float32' else DEFAULTS.test_tolerance, intermediate_iterations=0, slope_iterations=100, branch_iterations=args.branch_iterations,
                       branch_candidates=args.candidates, search_splits=2, intermediate_chunk_size=args.chunk,
                       joint_share_identical=DEFAULTS.joint_share_identical and not args.independent_intermediates)
    reference_settings = replace(settings, branch_iterations=args.reference_branch_iterations)
    print(f'protocol dtype={settings.dtype} tf32={settings.allow_tf32} native_root_iterations={settings.slope_iterations} '
          f'reference_root_iterations={reference_settings.slope_iterations} '
          f'native_child_iterations={settings.branch_iterations} '
          f'reference_child_iterations={reference_settings.branch_iterations} '
          f'unpruned_comparison_tree=True independent_reference_root={args.fsb_output is None} matched_history_children=True', flush=True)
    loaded = load_onnx(args.model, settings=settings)
    shapes = {name: (1, *shape[1:]) for name, shape in loaded.inputs.items()}
    samples = tuple(torch.zeros(shape, device='cuda') for shape in shapes.values())
    with torch.no_grad():
        output = loaded.model(*samples)
    network = ns.Network('classifier', inputs=shapes, outputs={loaded.outputs[0]: tuple(output.shape)}, source=loaded)
    specification = ns.Specification.from_vnnlib(args.spec, network=network)
    solver = ns.Solver(settings=settings)
    solver.add(specification)
    specification = solver.specification
    discover('neuralsat.compiler.lowering.handlers')
    budget, policy = Budget(args.seconds), FSB()
    clauses = next(groups(specification, settings, budget))
    problem, inputs, cache = pack(clauses, settings)
    task = VerificationTask(problem, inputs, settings, budget, policy, cache)
    _, disjunction = _read_vnnlib(str(args.spec))[0]
    matrices = torch.cat([torch.as_tensor(matrix, device='cuda', dtype=getattr(torch, settings.dtype)) for matrix, _ in disjunction])
    rhs = torch.cat([torch.as_tensor(rhs, device='cuda', dtype=getattr(torch, settings.dtype)).flatten() for _, rhs in disjunction])
    if len(clauses) != matrices.shape[0] or any(len(case.rows) != 1 for case in clauses):
        raise ValueError('This comparison requires a disjunction of individual linear output inequalities.')
    reference_model, reference_shape, _ = parse_onnx(str(args.model))
    reference_model = reference_model.to(device='cuda', dtype=getattr(torch, settings.dtype)).eval()
    if tuple(reference_shape) != tuple(samples[0].shape):
        raise ValueError('Original and native importers disagree on model input shape.')
    with torch.no_grad():
        torch.testing.assert_close(reference_model(samples[0]), loaded.model(samples[0]), atol=settings.test_tolerance, rtol=settings.test_tolerance)
    reference = BoundedModule(reference_model, samples[0],
                             bound_opts={'conv_mode': 'matrix', 'sparse_features_alpha': False, 'sparse_spec_alpha': False}, device='cuda')
    reference_nodes = [node.inputs[0] for node in reference.nodes() if type(node).__name__ == 'BoundRelu']
    own_names = [parent for node in problem.graph.nodes for parent in node.operator.branch_inputs(node.parents)]
    if len(reference_nodes) != len(own_names):
        raise AssertionError('Reference and imported activation graphs disagree.')
    pending, reference_warm = task.root, None
    for generation in range(3):
        if not len(pending):
            raise RuntimeError('The specification closed before two comparison generations were available.')
        values = pending.cache.tensors
        lower, upper = next(iter(pending.inputs.values())).lower, next(iter(pending.inputs.values())).upper
        data = BoundedTensor(lower.flatten(0, 1), PerturbationLpNorm(x_L=lower.flatten(0, 1), x_U=upper.flatten(0, 1)))
        identities = values['case_id',]
        objective, offsets = matrices.index_select(0, identities)[:, None], rhs.index_select(0, identities)
        intervals = {node.name: (values['lower', own].flatten(0, 1), values['upper', own].flatten(0, 1))
                     for node, own in zip(reference_nodes, own_names, strict=True)}
        if generation == 0 and args.fsb_output is None:
            compare_root(reference_model, samples[0], data, objective, offsets, pending, settings)
        reference.set_bound_opts({'optimize_bound_args': {'enable_beta_crown': False}})
        baseline, _ = reference.compute_bounds(x=(data,), C=objective, method='CROWN', bound_upper=False, interm_bounds=intervals)
        improvement = (pending.tensors['bound',] - baseline[:, 0]+offsets).min().item()
        state_bytes = sum(value.numel()*value.element_size() for value in pending.tensors.values())
        print(f'{args.model.name} generation={generation} domains={len(pending)} minimum_lower_improvement={improvement:.12g} retained_bytes={state_bytes}', flush=True)
        if improvement < -settings.test_tolerance:
            raise AssertionError('A retained child bound is weaker than reference CROWN on matching intermediates.')
        reference_warm = compare_optimized(reference, reference_nodes, own_names, problem, pending, data, objective, intervals, reference_settings, generation, offsets, reference_warm, check_strength=args.fsb_output is None)
        if args.fsb_output is not None:
            from artifact.support.compare_fsb import compare_predictions
            compare_predictions(reference, reference_nodes, own_names, task, pending, data, objective,
                                offsets, reference_warm, generation, args.fsb_output)
        if generation == 2:
            break
        storage = DomainStorage(pending, settings)
        restored = storage.select(torch.arange(len(storage)))
        restored.tensors['reference_parent',] = torch.arange(len(restored), device=objective.device)
        branch = policy.split(restored, task)
        if not branch.evaluated:
            task.evaluate(branch.children)
        indices = branch.children.tensors['reference_parent',]
        reference_warm = reference_warm.select(indices)
        pending = branch.children
        if budget.expired:
            raise RuntimeError('Comparison did not complete both branch generations.')


def main():
    # Run a reproducible root-and-child comparison using existing model and specification files.
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    parser.add_argument('--candidates', type=int, default=10)
    parser.add_argument('--fsb-output', type=Path)
    parser.add_argument('--seconds', type=float, default=600.)
    parser.add_argument('--chunk', type=int, default=DEFAULTS.intermediate_chunk_size)
    parser.add_argument('--independent-intermediates', action='store_true')
    parser.add_argument('--branch-iterations', type=int, default=20)
    parser.add_argument('--reference-branch-iterations', type=int, default=20)
    compare(parser.parse_args())


if __name__ == '__main__':
    main()
