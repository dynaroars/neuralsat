import argparse
from dataclasses import fields, replace
from hashlib import sha256
from pathlib import Path
import random
from time import monotonic
import torch
import neuralsat as ns
from neuralsat.model import load_onnx
from neuralsat.settings import DEFAULTS
from artifact.support.iteration_trace import Trace
from artifact.support.native_trace import NativeTrace


def main():
    # Trace a complete public solver run with a deadline that includes model and specification loading.
    parser = argparse.ArgumentParser()
    parser.add_argument('--net', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=600.)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--child-iterations', type=int, choices=(20, 30), required=True)
    parser.add_argument('--domain-order', choices=('priority', 'lifo'), default=DEFAULTS.domain_order)
    parser.add_argument('--joint-checkpoint', action=argparse.BooleanOptionalAction, default=DEFAULTS.joint_checkpoint)
    parser.add_argument('--intermediate-chunk', type=int, default=DEFAULTS.intermediate_chunk_size)
    parser.add_argument('--intermediate-slope-feature-policy', '--intermediate-alpha-feature-policy', dest='intermediate_slope_feature_policy', default=DEFAULTS.intermediate_slope_feature_policy)
    parser.add_argument('--affine-mix', default=DEFAULTS.affine_mix_implementation)
    parser.add_argument('--child-interval-policy', default=DEFAULTS.child_interval_policy)
    parser.add_argument('--probe-interval-policy', default=DEFAULTS.probe_interval_policy)
    parser.add_argument('--optimization-start', default=DEFAULTS.optimization_start)
    parser.add_argument('--slope-cache-dtype', '--alpha-cache-dtype', dest='slope_cache_dtype', choices=('preserve', 'float16', 'float32'), default=DEFAULTS.slope_cache_dtype)
    parser.add_argument('--allow-tf32', action=argparse.BooleanOptionalAction, default=DEFAULTS.allow_tf32)
    parser.add_argument('--intermediate-slope-policy', '--intermediate-alpha-policy', dest='intermediate_slope_policy', default=DEFAULTS.intermediate_slope_policy)
    parser.add_argument('--spatial-representation', default=DEFAULTS.spatial_intermediate_representation)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU fallback prohibited.')
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.manual_seed(DEFAULTS.test_seed)
    random.seed(DEFAULTS.test_seed)
    writer = Trace(args.output)
    writer.metadata(profile=f'native{args.child_iterations}', model=str(args.net), spec=str(args.spec),
                    seed=DEFAULTS.test_seed, cpu_threads=torch.get_num_threads(), dtype='float32',
                    batch=args.batch, root_iterations=100, child_iterations=args.child_iterations,
                    optimizer_schedule='final_evaluation_only', root_max_updates=99,
                    child_max_updates=args.child_iterations-1,
                    queue_policy=args.domain_order, requested_timeout=args.timeout, torch_version=torch.__version__,
                    joint_checkpoint=args.joint_checkpoint, intermediate_chunk=args.intermediate_chunk,
                    matmul_tf32=args.allow_tf32, cudnn_tf32=args.allow_tf32,
                    cuda_version=torch.version.cuda, device=torch.cuda.get_device_name(),
                    attack=False, restart=False, stabilize=False, early_mip=False,
                    generated_children_scope='chosen_children_excluding_probes_including_interrupted',
                    cumulative_splits_scope='committed_parent_replacements', cover_scope='current_compiled_group')
    started = monotonic()
    try:
        settings = replace(DEFAULTS, affine_mix_implementation=args.affine_mix, intermediate_slope_feature_policy=args.intermediate_slope_feature_policy, dtype='float32', search_batch_size=args.batch,
                           branch_iterations=args.child_iterations, slope_iterations=100, domain_order=args.domain_order,
                           joint_checkpoint=args.joint_checkpoint, intermediate_chunk_size=args.intermediate_chunk,
                           slope_cache_dtype=args.slope_cache_dtype, allow_tf32=args.allow_tf32,
                           child_interval_policy=args.child_interval_policy, probe_interval_policy=args.probe_interval_policy,
                           optimization_start=args.optimization_start,
                           intermediate_slope_policy=args.intermediate_slope_policy,
                           spatial_intermediate_representation=args.spatial_representation)
        writer.metadata(**{'setting_'+field.name: getattr(settings, field.name) for field in fields(settings)})
        digest = sha256()
        for source in sorted(Path(ns.__file__).parent.rglob('*.py')):
            digest.update(str(source.relative_to(Path(ns.__file__).parent)).encode())
            digest.update(source.read_bytes())
        writer.metadata(implementation_sha256=digest.hexdigest())
        loaded = load_onnx(args.net, settings=settings)
        shapes = {name: (1, *shape[1:]) for name, shape in loaded.inputs.items()}
        inputs = tuple(torch.zeros(shape, device='cuda') for shape in shapes.values())
        with torch.no_grad():
            values = loaded.model(*inputs)
        values = (values,) if isinstance(values, torch.Tensor) else tuple(values)
        outputs = {name: tuple(value.shape) for name, value in zip(loaded.outputs, values, strict=True)}
        network = ns.Network('classifier', inputs=shapes, outputs=outputs, source=loaded)
        specification = ns.Specification.from_vnnlib(args.spec, network=network)
        solver = ns.Solver(settings=settings)
        solver.add(specification)
        torch.cuda.synchronize()
        allowance = args.timeout-(monotonic()-started)
        writer.metadata(load_seconds=monotonic()-started, effective_solver_budget_s=allowance)
        if allowance <= 0:
            writer.record(event='final', status='unknown', elapsed_s=0., total_elapsed_s=monotonic()-started)
            writer.metadata(status='unknown', reason='loading_timeout', total_seconds=monotonic()-started)
            return
        solver.timeout = allowance
        solver.settings = replace(solver.settings, timeout=allowance)
        with NativeTrace(writer, started) as observer:
            status = solver.check()
            reason = solver.reason_unknown() if status == 'unknown' else status
            observer.finish(status, reason, float(solver.lowerbound))
            print(f'{args.net.name} native{args.child_iterations} {status} lower={float(solver.lowerbound):.12g}', flush=True)
    except BaseException as error:
        writer.metadata(status='error', error=repr(error), total_seconds=monotonic()-started)
        raise
    finally:
        writer.close()


if __name__ == '__main__':
    main()
