from .formatting import table


FIELDS = ('dtype', 'batch', 'threads', 'seed', 'root_iterations', 'child_iterations',
          'optimizer_schedule', 'root_max_updates', 'child_max_updates', 'queue_policy',
          'matmul_tf32', 'cudnn_tf32', 'slope_cache_dtype', 'intermediate_slope_policy',
          'intermediate_slope_feature_policy', 'intermediate_slope_feature_sparsity',
          'spatial_intermediate_representation', 'probe_interval_policy', 'joint_checkpoint',
          'intermediate_chunk_size', 'implementation_sha256')
ALIASES = {'threads': ('cpu_threads', 'actual_threads'), 'intermediate_chunk_size': ('intermediate_chunk',)}
SETTINGS = {'root_iterations': 'slope_iterations', 'child_iterations': 'branch_iterations', 'queue_policy': 'domain_order'}


def configuration(run):
    # Resolve only recorded metadata and leave absent historical configuration explicitly unknown.
    result = {'model': run.model, 'profile': run.profile}
    conflicts = []
    for field in FIELDS:
        setting = 'setting_'+SETTINGS.get(field, field)
        effective = next((run.metadata[key] for key in (setting, setting.replace('slope', 'alpha')) if key in run.metadata), None)
        recorded = next((run.metadata[key] for key in (field, field.replace('slope', 'alpha')) if key in run.metadata), None)
        if effective is not None and recorded is not None and effective != recorded:
            conflicts.append(field)
        keys = (setting, setting.replace('slope', 'alpha'), field, field.replace('slope', 'alpha'), *ALIASES.get(field, ()))
        result[field] = next((run.metadata[key] for key in keys if run.metadata.get(key, '') != ''), 'unknown')
    result['configuration_conflicts'] = ', '.join(conflicts)
    return result


def protocol(runs, tolerance):
    # Describe each recorded optimizer and arithmetic policy without inferring behavior from profile names.
    rows = [configuration(run) for run in runs]
    text = ('## Protocol and interpretation\n\n'
            'Configuration below comes from each run’s metadata. Missing historical fields remain `unknown`; '
            'profile names alone do not establish optimizer update counts, queue policy, or precision. Effective setting metadata takes precedence over conflicting runner labels, with conflicts listed in `configuration.tsv`. '
            'Configured iteration limits and maximum Adam updates are distinct; early stopping may reduce actual work.\n\n')
    text += table(('Model', 'Profile', 'Root / child iterations', 'Root / child max updates', 'Optimizer schedule', 'Queue'),
                  ((row['model'], row['profile'], row['root_iterations']+' / '+row['child_iterations'],
                    row['root_max_updates']+' / '+row['child_max_updates'], row['optimizer_schedule'], row['queue_policy']) for row in rows))
    text += table(('Model', 'Profile', 'Dtype', 'Matmul / cuDNN TF32', 'Cached slope', 'Intermediate slope', 'Spatial coefficients', 'Probe intervals'),
                  ((row['model'], row['profile'], row['dtype'], row['matmul_tf32']+' / '+row['cudnn_tf32'],
                    row['slope_cache_dtype'], row['intermediate_slope_policy'], row['spatial_intermediate_representation'],
                    row['probe_interval_policy']) for row in rows))
    text += table(('Model', 'Profile', 'Intermediate source features', 'Sparse feature cutoff'),
                  ((row['model'], row['profile'], row['intermediate_slope_feature_policy'],
                    row['intermediate_slope_feature_sparsity']) for row in rows))
    text += ('- Complete recorded settings, including batch, seed, threads, checkpointing, and implementation fingerprints, appear in `configuration.tsv` and the raw metadata files.\n'
             '- Both solvers read the same source model/specification files, but original binary64-to-float32 parsing and native exact literals with outward-enclosed working bounds need not produce bit-identical input boxes.\n'
             '- Equal iteration or split counters do not imply equal branches, depth, or optimization effort. Different recorded optimizer, queue, precision, or slope policies must be considered before interpreting ratios.\n'
             '- Original `timeout` and native `unknown` with timeout reason normalize to `unknown/timeout`; raw labels remain available.\n'
             f'- Queue-strength tolerance is `{tolerance:.12g}`. Only finite bounds from nonempty queues are compared; empty-queue sentinels and closed-bound fallbacks are excluded.\n'
             '- Outer iteration joins retain every observed counter with absent counterparts empty. Work/time joins use the latest observed state and stop at the common observed horizon.\n'
             '- Snapshot counts describe independent search progress, not matched-layer regressions or time-weighted statistical conclusions.\n\n')
    return text
