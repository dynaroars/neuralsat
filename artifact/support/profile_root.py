import argparse
import csv
import cProfile
import pstats
from contextlib import ExitStack, nullcontext
from dataclasses import fields, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import torch
import neuralsat as ns
from neuralsat.model import load_onnx
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.providers.joint import JointBounds
from neuralsat.abstraction.bounding.providers.objective import IntermediateObjective
from neuralsat.abstraction.representation.wedges.sparse import SparseWedge
from neuralsat.abstraction.representation.wedges.geometry import GeometryCache
from .observed_method import ObservedMethod
from .torch_profile import OperatorProfile
from neuralsat.abstraction.representation.wedges.patch import topology as patch_topology


class Timings:
    # Count selected root operations and their inclusive host time without recording a large GPU event trace.
    def __init__(self):
        # Retain one count and inclusive wall duration per instrumented method.
        self.rows = {}
        self.slope_rows = []
        self.maximum_map_bytes = self.maximum_cache_bytes = 0
        self.stack = ExitStack()

    def __enter__(self):
        # Instrument interval validation, intermediate propagation, and sparse convolution representation costs.
        for owner, name in ((Bounds, '__post_init__'), (JointBounds, '__init__'), (JointBounds, 'evaluate'),
                            (IntermediateObjective, 'compute'), (SparseWedge, '__init__'),
                            (SparseWedge, 'convolution'), (GeometryCache, 'get'), (GeometryCache, 'put')):
            self.stack.enter_context(patch.object(owner, name, ObservedMethod(getattr(owner, name), self.measure)))
        return self

    def measure(self, original, instance, *args, **kwargs):
        # Time the original implementation without synchronizing CUDA beyond its existing behavior.
        started = perf_counter()
        result, completed = None, False
        try:
            result = original(instance, *args, **kwargs)
            completed = True
            return result
        finally:
            key = type(instance).__name__+'.'+original.__name__
            if isinstance(instance, GeometryCache) and original.__name__ == 'get':
                key += '.miss' if result is None else '.hit'
            if isinstance(instance, GeometryCache) and original.__name__ == 'put':
                key += '.admitted' if args[0] in instance.entries else '.oversize'
                self.maximum_map_bytes = max(self.maximum_map_bytes, args[1].bytes)
                self.maximum_cache_bytes = max(self.maximum_cache_bytes, instance.bytes)
            count, elapsed = self.rows.get(key, (0, 0.))
            self.rows[key] = count+1, elapsed+perf_counter()-started
            if completed and isinstance(instance, JointBounds) and original.__name__ == '__init__':
                self.__layouts(instance)

    def __layouts(self, provider):
        # Record actual per-target source-activation sharing rather than infer it from a policy name.
        for target, chunks in provider.objectives.items():
            names = sorted({name for chunk in chunks for name in chunk.state.slope})
            for name in names:
                parameters = {id(chunk.state.slope[name]): chunk.state.slope[name] for chunk in chunks if name in chunk.state.slope}
                self.slope_rows.append((target, name, len(chunks), sum(name in chunk.layout.indices for chunk in chunks),
                                        sum(chunk.positions.numel() for chunk in chunks), len(parameters),
                                        sum(value.numel() for value in parameters.values()),
                                        str(sorted({tuple(value.shape) for value in parameters.values()})),
                                        sum(name in chunk.layout.features for chunk in chunks),
                                        str(sorted({chunk.layout.features[name].mapping.indices.numel() for chunk in chunks if name in chunk.layout.features})),
                                        str(sorted({tuple(chunk.layout.features[name].mapping.shape) for chunk in chunks if name in chunk.layout.features}))))

    def __exit__(self, *error):
        # Restore production methods after profiling even when root computation fails.
        return self.stack.__exit__(*error)


def __fingerprints():
    # Capture source identities before computation so later edits cannot change a running profile's provenance.
    root = Path(ns.__file__).parent
    combined = sha256()
    result = {}
    for source in sorted(root.rglob('*.py')):
        name, content = str(source.relative_to(root)), source.read_bytes()
        combined.update(name.encode())
        combined.update(content)
        result[name+'_sha256'] = sha256(content).hexdigest()
    result['implementation_sha256'] = combined.hexdigest()
    return result


def main():
    # Measure a real model's complete optimized root without entering branch-and-bound iterations.
    parser = argparse.ArgumentParser()
    parser.add_argument('--net', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument('--cprofile', type=Path)
    profiles.add_argument('--torch-profile', type=Path)
    parser.add_argument('--checkpoint', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--chunk', type=int, default=128)
    parser.add_argument('--geometry-cache-bytes', type=int, default=DEFAULTS.sparse_geometry_cache_bytes)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--slope-policy', '--alpha-policy', dest='slope_policy', default=DEFAULTS.intermediate_slope_policy)
    parser.add_argument('--slope-feature-policy', '--alpha-feature-policy', dest='slope_feature_policy', default=DEFAULTS.intermediate_slope_feature_policy)
    parser.add_argument('--affine-mix', default=DEFAULTS.affine_mix_implementation)
    parser.add_argument('--spatial-representation', default=DEFAULTS.spatial_intermediate_representation)
    parser.add_argument('--patch-position-cache', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU fallback prohibited.')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(DEFAULTS.test_seed)
    settings = replace(DEFAULTS, dtype='float32', slope_iterations=args.iterations, search_batch_size=128,
                       search_splits=0, timeout=600., joint_checkpoint=args.checkpoint, intermediate_chunk_size=args.chunk,
                       affine_mix_implementation=args.affine_mix, sparse_geometry_cache_bytes=args.geometry_cache_bytes, spatial_intermediate_representation=args.spatial_representation, intermediate_slope_policy=args.slope_policy, intermediate_slope_feature_policy=args.slope_feature_policy)
    source_hashes = __fingerprints()
    loaded = load_onnx(args.net, settings=settings)
    shapes = {name: (1, *shape[1:]) for name, shape in loaded.inputs.items()}
    with torch.no_grad():
        values = loaded.model(*(torch.zeros(shape, device='cuda') for shape in shapes.values()))
    values = (values,) if isinstance(values, torch.Tensor) else tuple(values)
    outputs = {name: tuple(value.shape) for name, value in zip(loaded.outputs, values, strict=True)}
    network = ns.Network('classifier', inputs=shapes, outputs=outputs, source=loaded)
    specification = ns.Specification.from_vnnlib(args.spec, network=network)
    solver = ns.Solver(settings=settings)
    solver.add(specification)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings = Timings()
    profiler = cProfile.Profile() if args.cprofile is not None else nullcontext()
    operator_profile = nullcontext() if args.torch_profile is None else OperatorProfile(args.torch_profile)
    observer = nullcontext() if args.cprofile is not None or args.torch_profile is not None else timings
    started = perf_counter()
    patch_cache = nullcontext() if args.patch_position_cache else patch.object(patch_topology, 'current', return_value=None)
    with observer, profiler, operator_profile, patch_cache:
        status = solver.check()
        torch.cuda.synchronize()
    elapsed = perf_counter()-started
    if args.cprofile is not None:
        args.cprofile.parent.mkdir(parents=True, exist_ok=True)
        with args.cprofile.open('w') as stream:
            stream.write('Whole synchronized solver root; Python profiler overhead included.\n')
            stream.write('No model or solver work was moved outside the existing root timer.\n\n')
            stats = pstats.Stats(profiler, stream=stream)
            stats.sort_stats('cumulative').print_stats(100)
            stats.sort_stats('tottime').print_stats(100)
            stats.sort_stats('cumulative').print_stats('dynamo|importlib|optim/adam|compiler|beartype')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('method', 'calls', 'inclusive_host_seconds'))
        writer.writerows((name, count, seconds) for name, (count, seconds) in sorted(timings.rows.items()))
    with args.output.with_suffix('.alpha.tsv').open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('target', 'source_activation', 'chunks', 'shared_chunks', 'selected_positions',
                         'unique_parameter_banks', 'parameter_elements', 'parameter_shapes',
                         'compressed_chunks', 'stored_source_features', 'logical_source_shapes'))
        writer.writerows(timings.slope_rows)
    with args.output.with_suffix('.meta.tsv').open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerows((('variant', args.variant), ('model', str(args.net)), ('status', status),
                          ('root_seconds', elapsed), ('lowerbound', float(solver.lowerbound)),
                          ('torch_operator_profile', args.torch_profile is not None),
                          ('patch_position_cache', args.patch_position_cache),
                          ('python_call_profile', args.cprofile is not None),
                          ('peak_allocated_bytes', torch.cuda.max_memory_allocated()),
                          ('checkpoint', args.checkpoint), ('spatial_representation', args.spatial_representation), ('intermediate_chunk_size', args.chunk),
                          ('geometry_cache_bytes', settings.sparse_geometry_cache_bytes),
                          ('slope_iterations', args.iterations), ('intermediate_slope_policy', settings.intermediate_slope_policy),
                          ('intermediate_slope_feature_policy', settings.intermediate_slope_feature_policy),
                          ('matmul_tf32', torch.backends.cuda.matmul.allow_tf32),
                          ('cudnn_tf32', torch.backends.cudnn.allow_tf32),
                          ('float32_matmul_precision', torch.get_float32_matmul_precision()),
                          ('maximum_map_bytes', timings.maximum_map_bytes),
                          ('maximum_cache_bytes', timings.maximum_cache_bytes),
                          ('timing_scope', 'synchronized whole root; method times inclusive host, overlapping, not GPU kernel timings')))
        writer.writerows(('setting_'+field.name, getattr(settings, field.name)) for field in fields(settings))
        writer.writerows(source_hashes.items())
    print(args.variant, args.net.name, status, elapsed, float(solver.lowerbound), flush=True)


if __name__ == '__main__':
    main()
