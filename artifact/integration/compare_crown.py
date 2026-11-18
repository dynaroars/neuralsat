import argparse
from pathlib import Path
import sys
import torch

from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, BoundState, backward, from_sequential, refine


def compare(reference: Path) -> None:
    # Compare CROWN intervals and final objectives with the unchanged reference implementation.
    sys.path.insert(0, str(reference / 'src' / 'abstractor'))
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the reference comparison.')
    torch.manual_seed(DEFAULTS.test_seed)
    dtype = getattr(torch, DEFAULTS.dtype)
    torch.set_default_dtype(dtype)
    models = {
        'fc': (torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, 5),
                                   torch.nn.ReLU(), torch.nn.Linear(5, 3)), (2, 4)),
        'cnn': (torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1), torch.nn.ReLU(),
                                    torch.nn.Conv2d(2, 2, 3, stride=2, padding=1), torch.nn.ReLU(),
                                    torch.nn.Flatten(), torch.nn.Linear(18, 3)), (2, 1, 5, 5)),
    }
    for name, (model, shape) in models.items():
        model = model.to(device=DEFAULTS.device, dtype=dtype).eval()
        lower = torch.rand(shape, device=DEFAULTS.device, dtype=dtype) - 1
        upper = lower + 1
        graph = from_sequential(model)
        values = refine(graph, {'input': Bounds(lower, upper)})
        objective = torch.eye(3, device=DEFAULTS.device, dtype=dtype)[None].expand(shape[0], -1, -1)
        ours = backward(graph, values, {graph.nodes[-1].name: objective}, BoundState()).lower
        baseline = BoundedModule(model, torch.zeros_like(lower), bound_opts={'conv_mode': 'matrix'}, device=DEFAULTS.device)
        data = BoundedTensor(lower, PerturbationLpNorm(x_L=lower, x_U=upper))
        reference_lower, _ = baseline.compute_bounds(x=(data,), C=objective, method='CROWN')
        reference_inputs = [node.inputs[0] for node in baseline.nodes() if type(node).__name__ == 'BoundRelu']
        ours_inputs = [values[node.parents[0]] for node in graph.nodes if type(node.operator).__name__ == 'ReLU']
        for index, (original, updated) in enumerate(zip(reference_inputs, ours_inputs, strict=True)):
            improvement = min((updated.lower - original.lower).min().item(),
                              (original.upper - updated.upper).min().item())
            print(f'{name}: preactivation {index}, minimum improvement {improvement:.12g}', flush=True)
            if improvement < -DEFAULTS.test_tolerance:
                raise AssertionError('Intermediate bound is weaker than the reference.')
        error = (ours - reference_lower).abs().max().item()
        print(f'{name}: maximum CROWN difference {error:.12g}; improvement range {(ours-reference_lower).min().item():.12g} to {(ours-reference_lower).max().item():.12g}', flush=True)
        if (ours < reference_lower - DEFAULTS.test_tolerance).any():
            raise AssertionError('New bound is weaker than the reference.')


def main() -> None:
    # Run generated CROWN comparison cases against the unchanged reference implementation.
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    compare(args.reference)


if __name__ == '__main__':
    main()
