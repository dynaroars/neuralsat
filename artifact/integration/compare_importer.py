import argparse
from pathlib import Path
import sys
import onnx
import torch
from neuralsat.abstraction import Bounds, BoundState, backward, propagate
from neuralsat.model import load_onnx
from neuralsat.model.graph import output_values
from neuralsat.settings import DEFAULTS


def compare(reference: Path, paths: list[Path]) -> None:
    # Compare model outputs and point bounds through the registered importer.
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; CPU fallback is prohibited.')
    sys.path.insert(0, str(reference/'src'))
    from helper.network.onnx2pytorch import ConvertModel
    torch.manual_seed(DEFAULTS.test_seed)
    options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
    for path in paths:
        loaded = load_onnx(path)
        original = ConvertModel(onnx.load(path), experimental=True).to(**options).eval()
        points = {name: torch.rand(2, *shape, **options) for name, shape in loaded.inputs.items()}
        concrete = {name: [] for name in loaded.outputs}
        for index in range(2):
            arguments = tuple(value[index] for value in points.values())
            actual, expected = output_values(loaded.model(*arguments)), output_values(original(*arguments))
            for name, value, reference_value in zip(loaded.outputs, actual, expected, strict=True):
                torch.testing.assert_close(value, reference_value, atol=DEFAULTS.test_tolerance, rtol=DEFAULTS.test_tolerance)
                concrete[name].append(reference_value.detach())
        values = propagate(loaded.graph, {name: Bounds(value, value) for name, value in points.items()})
        concrete = {name: torch.stack(items) for name, items in concrete.items()}
        for name, value in concrete.items():
            torch.testing.assert_close(values[name].lower, value, atol=DEFAULTS.test_tolerance, rtol=DEFAULTS.test_tolerance)
            torch.testing.assert_close(values[name].upper, value, atol=DEFAULTS.test_tolerance, rtol=DEFAULTS.test_tolerance)
        objectives = {name: torch.randn(value.lower.shape[0], 3, *value.lower.shape[1:], **options)
                      for name, value in values.items() if name in loaded.outputs}
        result = backward(loaded.graph, values, objectives, BoundState())
        expected = sum((value[:, None]*objectives[name]).flatten(2).sum(-1) for name, value in concrete.items())
        torch.testing.assert_close(result.lower, expected, atol=DEFAULTS.test_tolerance, rtol=DEFAULTS.test_tolerance)
        print(f'{path.name}: reference CUDA forward and point IBP/CROWN matched; nodes={len(loaded.graph.nodes)}', flush=True)


def main() -> None:
    # Compare imported graph execution and point bounds with existing model references.
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--model', required=True, action='append', type=Path)
    arguments = parser.parse_args()
    compare(arguments.reference, arguments.model)


if __name__ == '__main__':
    main()
