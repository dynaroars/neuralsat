import argparse
import csv
from pathlib import Path
import random
import runpy
import sys
import numpy as np
import torch
from artifact.support.reference_trace_hooks import install, restore


def main():
    # Run the unchanged original CLI with observational TSV instrumentation and explicit benchmark settings.
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--net', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--disable-tf32', action='store_true')
    parser.add_argument('--fsb-replay-output', type=Path)
    parser.add_argument('--fsb-child-replay', action='store_true')
    parser.add_argument('--fsb-root-replay', action='store_true')
    parser.add_argument('--fsb-gradients', action='store_true')
    parser.add_argument('--timeout', type=float, default=600.)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.fsb_gradients and not args.fsb_child_replay:
        raise ValueError('Gradient replay requires --fsb-child-replay.')
    if (args.fsb_child_replay or args.fsb_root_replay) and args.fsb_replay_output is None:
        raise ValueError('Child replay requires --fsb-replay-output.')
    if args.fsb_replay_output is not None and not args.disable_tf32:
        raise ValueError('Matched FSB replay requires --disable-tf32 for both implementations.')
    if not torch.cuda.is_available():
        raise RuntimeError('Reference tracing requires CUDA; CPU fallback is prohibited.')
    torch.cuda.get_device_name()
    torch.cuda.synchronize()
    if args.disable_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    source = args.reference.resolve()/'src'
    sys.path.insert(0, str(source))
    from setting import Settings
    Settings.use_mip_verify = False
    Settings.use_mip_attack = False
    Settings.use_gpu_tightening = False
    install(args.output, vars(args))
    if args.fsb_replay_output is not None:
        from artifact.support import fsb_trajectory_hooks
        fsb_trajectory_hooks.install(args.net, args.spec, args.fsb_replay_output, args.fsb_child_replay, args.fsb_root_replay, args.fsb_gradients)
    sys.argv = [str(source/'main.py'), '--net', str(args.net.resolve()), '--spec', str(args.spec.resolve()),
                '--timeout', str(args.timeout), '--batch', str(args.batch), '--device', 'cuda',
                '--disable_attack', '--disable_restart', '--disable_stabilize', '--force_split', 'hidden']
    print(f'trace_protocol seed={args.seed} threads={args.threads} dtype=float32 '
          f'batch={args.batch} root_iterations=100 child_iterations=20 attack=False restart=False '
          f'stabilize=False optional_mip=False leaf_lp=True deterministic_algorithms={torch.are_deterministic_algorithms_enabled()}', flush=True)
    try:
        result = runpy.run_path(str(source/'main.py'), run_name='__main__')
        with args.output.with_suffix('.meta.tsv').open('a', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerows((('original_main_runtime_s', result['runtime']), ('original_main_status', result['status'])))
            writer.writerow(('fsb_replay_timing_diagnostic', args.fsb_replay_output is not None))
            writer.writerows((('optimizer_schedule', 'final_evaluation_only'), ('root_max_updates', 99), ('child_max_updates', 19)))
    finally:
        if args.fsb_replay_output is not None:
            fsb_trajectory_hooks.restore()
        restore()


if __name__ == '__main__':
    main()
