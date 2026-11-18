import csv
from dataclasses import replace
from pathlib import Path
import torch


def compare(replay, objective, result, output):
    # Compare per-disjunct root certificates using the original working boxes and affine output predicates exactly.
    desired = objective.cs.flatten(1)
    output_name = next(iter(replay.problem.names.values()))
    coefficient = replay.template.cache.tensors['coefficient', output_name].flatten(1)
    offsets = replay.template.cache.tensors['row_bias',].flatten()
    matches = (coefficient[None] == desired[:, None]).all(2) & ((offsets[None]+objective.rhs.flatten()[:, None]).abs() <= replay.settings.test_tolerance)
    if not matches.any(1).all():
        raise ValueError('A reference root predicate has no compiled scalar-case match.')
    identities = matches.to(torch.int64).argmax(1)
    batch = replay.template.select(identities)
    name = next(iter(batch.inputs))
    shape = batch.tensors['input_lower', name].shape
    device = desired.device
    batch.tensors['input_lower', name] = objective.lower_bounds.to(device).reshape(shape).clone()
    batch.tensors['input_upper', name] = objective.upper_bounds.to(device).reshape(shape).clone()
    target = batch.tensors['cache', 'coefficient', output_name]
    batch.tensors['cache', 'coefficient', output_name] = objective.cs.reshape(target.shape).clone()
    batch.tensors['cache', 'coefficient_error', output_name] = torch.zeros_like(target)
    batch.tensors['cache', 'row_bias'] = -objective.rhs.reshape(batch.tensors['cache', 'row_bias'].shape).clone()
    settings = replace(replay.settings, joint_checkpoint=False, intermediate_chunk_size=512,
                       intermediate_slope_policy='spatial', intermediate_slope_feature_policy='dense')
    cache = batch.cache
    _, _, possible, initial = replay.problem.bound(batch.inputs, replace(settings, slope_iterations=0, optimize_intermediate=False), replay.budget, cache)
    batch.retain(cache)
    selected = possible.nonzero().flatten()
    lower = initial.clone()
    if selected.numel():
        pending = batch.select(selected)
        retained = ('slope', 'slope_present', 'beta', 'optimized', 'wedge')
        pending.tensors = {key: value for key, value in pending.tensors.items() if not (key[0] == 'cache' and key[1] in retained)}
        _, _, _, optimized = replay.problem.bound(pending.inputs, settings, replay.budget, pending.cache)
        lower[selected] = torch.maximum(lower[selected], optimized)
    reference = (result.output_lbs.to(lower)-objective.rhs.to(lower)).flatten()
    identifiers = getattr(objective, 'ids', None)
    path = Path(output)
    with path.with_name(path.stem+'.root.tsv').open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('row', 'reference_id', 'compiled_case', 'coefficient', 'rhs', 'native_initial', 'native_optimized', 'reference_optimized', 'difference', 'working_input_equal', 'native_root_iterations', 'reference_root_iterations'))
        for row in range(len(batch)):
            writer.writerow((row, '' if identifiers is None else int(identifiers[row]), int(identities[row]),
                tuple(float(value) for value in desired[row]), float(objective.rhs.flatten()[row]),
                float(initial[row]), float(lower[row]), float(reference[row]), float(lower[row]-reference[row]), True, settings.slope_iterations, 100))
