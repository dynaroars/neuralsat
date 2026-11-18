import argparse
import importlib
from pathlib import Path
import runpy
import sys
from time import perf_counter


def main():
    # Inspect cold import costs without loading a model, creating a CUDA context, or running inference.
    parser = argparse.ArgumentParser()
    parser.add_argument('implementation', choices=('native', 'reference'))
    parser.add_argument('--reference', type=Path, default=Path('ref/neuralsat'))
    args = parser.parse_args()
    started = perf_counter()
    if args.implementation == 'native':
        importlib.import_module('artifact.integration.run_native_trace')
    else:
        source = args.reference.resolve()/'src'
        sys.path.insert(0, str(source))
        runpy.run_path(str(source/'main.py'), run_name='inspect_reference_imports')
    print('implementation', args.implementation)
    print('import_seconds', perf_counter()-started)
    print('torch_dynamo_loaded', 'torch._dynamo' in sys.modules)
    print('torch_dynamo_modules', sum(name.startswith('torch._dynamo') for name in sys.modules))
    import torch
    print('cuda_initialized', torch.cuda.is_initialized())


if __name__ == '__main__':
    main()
