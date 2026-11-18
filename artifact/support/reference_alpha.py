import csv
from pathlib import Path
from time import perf_counter


FIELDS = ('root_group', 'source', 'target', 'alpha_shape', 'alpha_numel', 'patch_path', 'patch_shape',
          'lookup_shape', 'source_sparse_features', 'source_sparse_shape', 'source_feature_shape', 'target_feature_shape')


def capture(abstractor, group):
    # Record actual root alpha layouts using tensor metadata without transferring parameter values from the GPU.
    rows = []
    for source in abstractor.net.perturbed_optimizable_activations:
        indices = getattr(source, 'alpha_indices', None)
        sparse_shape = () if indices is None else tuple(index.numel() for index in indices)
        source_shape = tuple(source.inputs[0].lower.shape[1:])
        lookups = getattr(source, 'alpha_lookup_idx', None)
        patches = getattr(source, 'patch_size', {})
        for target, value in source.alpha.items():
            lookup = None if lookups is None else lookups.get(target)
            patch = patches.get(target)
            target_node = abstractor.net[target]
            rows.append(dict(zip(FIELDS, (group, source.name, target, tuple(value.shape), value.numel(),
                target in patches, '' if patch is None else tuple(patch),
                '' if lookup is None else tuple(lookup.shape), indices is not None, sparse_shape,
                source_shape, tuple(target_node.output_shape[1:])), strict=True)))
    return rows


def write(path, rows, append):
    # Save root layout evidence after the root compute timer and return the separate host writing duration.
    started = perf_counter()
    path = Path(path).with_suffix('.alpha.tsv')
    with path.open('a' if append else 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter='\t')
        if not append:
            writer.writeheader()
        writer.writerows(rows)
    return perf_counter()-started
