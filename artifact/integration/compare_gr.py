import argparse
import csv
import hashlib
import sys
from pathlib import Path
from dataclasses import replace
import torch
import neuralsat as ns
from neuralsat.model import load_onnx
from neuralsat.settings import DEFAULTS
from neuralsat.compiler.domains.inference import infer
from neuralsat.compiler import lower_relaxation
from neuralsat.common.budget import Budget
from neuralsat.common.discovery import discover
from neuralsat.compiler.relaxation.quadratic import QuadraticCertificate


def main():
    # Compare trained-model GR bounds with recorded reference results under matching specifications.
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--benchmark', required=True)
    parser.add_argument('--seconds', type=float, default=100.)
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--quadratic-ablation', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required; no CPU fallback.')
    torch.set_num_threads(4)
    root = args.reference / 'code/exp'
    reference = list(csv.DictReader((root / 'csv/ours_quad_root_only_official/ours.csv').open()))
    cases = [row for row in reference if row['benchmark'] == args.benchmark and row['upper']]
    if args.limit > 0:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError('No recorded reference cases match this benchmark.')
    sys.path[:0] = [str(args.reference/'code'), str(args.reference/'code/abstraction')]
    from exp.models import load_benchmark
    model, lower, upper, metadata = load_benchmark(args.benchmark, device=DEFAULTS.device, dtype=getattr(torch, DEFAULTS.dtype))
    path = root / 'benchmark/global_robustness' / metadata['checkpoint']
    instances = {row['id']: row for row in csv.DictReader((root/'csv/ours_quad_root_only_official/instances.csv').open())}
    for case in cases:
        instance = instances[case['instance_id']]
        if instance['norm'] != 'linf' or instance['objective'] != 'targeted_failure_confidence':
            raise ValueError('This comparison requires the directed Linf GR objective.')
        if any(instance[key] != case[key] for key in ('benchmark', 'source', 'target', 'eps')):
            raise ValueError('Recorded result and instance specification disagree.')
        if instance['input_shape'] != 'x'.join(str(size) for size in lower.shape):
            raise ValueError('Model input shape differs from the recorded GR instance.')
        if hashlib.sha256(path.read_bytes()).hexdigest() != instance['checkpoint_sha256']:
            raise ValueError('Checkpoint does not match the recorded GR instance.')
        if float(lower.min()) != float(instance['input_lower']) or float(upper.max()) != float(instance['input_upper']):
            raise ValueError('Input domain differs from the recorded GR instance.')
    shape = (1, *lower.shape)
    output_shape = tuple(model(lower[None]).shape)
    source = model
    if path.suffix == '.onnx':
        source = load_onnx(path)
    net = ns.Network(args.benchmark, inputs={'input': tuple(shape)}, outputs={'output': output_shape}, source=source)
    for case in cases:
        x, y = ns.Tensor('x', shape=tuple(shape)), ns.Tensor('y', shape=tuple(shape))
        quantity = ns.GlobalRobustness(net(x), net(y), source=int(case['source']), destination=int(case['target']))
        solver = ns.Solver(timeout=args.seconds, settings=replace(DEFAULTS, intermediate_iterations=0))
        solver.add(ns.In(x, ns.Box(lower, upper)), ns.In(y, ns.Box(lower, upper)))
        solver.add(ns.All(ns.Abs(x-y) <= ns.Literal(case['eps'])))
        if args.quadratic_ablation:
            discover('neuralsat.compiler.lowering.handlers')
            specification = solver.specification
            inputs = infer(specification, solver.settings)
            problem = lower_relaxation(quantity, specification, inputs, settings=solver.settings)
            before = problem.certificates[0].optimize(Budget(args.seconds/2), solver.settings, None)
            quadratic = next(candidate for candidate in problem.certificates if isinstance(candidate, QuadraticCertificate))
            after = quadratic.optimize(Budget(args.seconds/2), solver.settings, None, warm_state=before.state)
            standard = sum(float(value.detach().abs().sum()) for value in after.state.equality)
            difference = sum(float(value.detach().abs().sum()) for value in after.state.difference)
            old, new = float(before.upper.max()), float(after.upper.max())
            print(f"{case['instance_id']} {args.benchmark} before={old:.12g} quadratic={new:.12g} retained={min(old,new):.12g} equality_multipliers={standard:.8g} difference_multipliers={difference:.8g}", flush=True)
            continue
        result = solver.optimize(quantity)
        ours = float(result.upperbound.max())
        baseline = float(case['upper'])
        print(f"{case['instance_id']} {case['source']}->{case['target']} eps={case['eps']} ours={ours:.12g} reference={baseline:.12g} gap={ours-baseline:.12g} reason={result.reason} seconds={result.elapsed:.3f}", flush=True)


if __name__ == '__main__':
    main()
