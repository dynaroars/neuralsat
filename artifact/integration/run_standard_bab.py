import argparse
from dataclasses import replace
from pathlib import Path
from time import monotonic
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from neuralsat.model import load_onnx


def main():
    # Run an existing ONNX/VNNLIB verification case through the public solver on CUDA.
    parser = argparse.ArgumentParser()
    parser.add_argument('--net', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=600.)
    parser.add_argument('--batch', type=int, default=DEFAULTS.search_batch_size)
    parser.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU fallback prohibited.')
    torch.set_num_threads(4)
    settings = replace(DEFAULTS, search_batch_size=args.batch, dtype=args.dtype)
    loaded = load_onnx(args.net, settings=settings)
    shapes = {name: (1, *shape[1:]) for name, shape in loaded.inputs.items()}
    inputs = tuple(torch.zeros(shape, device=settings.device, dtype=getattr(torch, settings.dtype)) for shape in shapes.values())
    with torch.no_grad():
        values = loaded.model(*inputs)
    values = (values,) if isinstance(values, torch.Tensor) else tuple(values)
    outputs = {name: tuple(value.shape) for name, value in zip(loaded.outputs, values, strict=True)}
    network = ns.Network('classifier', inputs=shapes, outputs=outputs, source=loaded)
    specification = ns.Specification.from_vnnlib(args.spec, network=network)
    solver = ns.Solver(timeout=args.timeout, settings=settings)
    solver.add(specification)
    started = monotonic()
    status = solver.check()
    print(f'{args.net.name} {args.spec.name} status={status} lower={solver.lowerbound.item():.12g} seconds={monotonic()-started:.6f}', flush=True)
    if status == 'unknown':
        print(f'reason={solver.reason_unknown()}', flush=True)


if __name__ == '__main__':
    main()
