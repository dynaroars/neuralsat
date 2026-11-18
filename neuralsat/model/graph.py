from beartype import beartype
from dataclasses import dataclass
from functools import singledispatch
from collections.abc import Mapping
import torch
from ..abstraction.representation.graph.structure import Graph


@beartype
@dataclass(frozen=True)
class Stage:
    # Describe a concrete model operation and its named inputs and outputs.
    outputs: tuple[str, ...]
    inputs: tuple[str, ...]
    module: torch.nn.Module


@singledispatch
def output_values(value) -> tuple[torch.Tensor, ...]:
    # Normalize model outputs through the registered output-container adapter.
    raise TypeError(f'Graph stage returned unsupported value {type(value).__name__}.')


@output_values.register(torch.Tensor)
@beartype
def __tensor_output(value: torch.Tensor) -> tuple[torch.Tensor, ...]:
    # Normalize a single tensor model output to the shared output sequence.
    return (value,)


@output_values.register(tuple)
@output_values.register(list)
@beartype
def __sequence_output(value: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    # Normalize a sequence of model outputs while validating its tensor entries.
    return tuple(value)


@beartype
class ModelGraph(torch.nn.Module):
    # Execute imported model stages in dependency order.
    def __init__(self, inputs: tuple[str, ...], outputs: tuple[str, ...], stages: tuple[Stage, ...]):
        # Bind named inputs, outputs, and concrete stages for graph execution.
        super().__init__()
        self.inputs, self.outputs = inputs, outputs
        self.layers = torch.nn.ModuleList(stage.module for stage in stages)
        self.stages = tuple((stage.outputs, stage.inputs) for stage in stages)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        # Execute each concrete stage after resolving its named graph inputs.
        values = dict(zip(self.inputs, inputs, strict=True))
        for (names, parents), layer in zip(self.stages, self.layers, strict=True):
            produced = output_values(layer(*(values[parent] for parent in parents)))
            values.update(zip(names, produced, strict=True))
        outputs = tuple(values[name] for name in self.outputs)
        return outputs[0] if len(outputs) == 1 else outputs


@beartype
@dataclass
class LoadedModel:
    # Bundle a concrete model with its abstract graph and port metadata.
    graph: Graph
    model: torch.nn.Module
    inputs: Mapping[str, tuple[int | str | None, ...]]
    outputs: tuple[str, ...]
