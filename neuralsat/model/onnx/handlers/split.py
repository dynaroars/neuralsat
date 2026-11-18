from beartype import beartype
import torch
from ....abstraction.operators import Affine
from ....abstraction.operators.batch import Samplewise
from ..context import Context
from ..registry import register


@beartype
class Split(torch.nn.Module):
    # Partition a tensor according to the imported split sizes and axis.
    def __init__(self, axis: int, sections: tuple[int, ...] | None, count: int, uneven: bool):
        # Store the split axis, section sizes, output count, and uneven-split policy.
        super().__init__()
        self.axis, self.sections, self.count, self.uneven = axis, sections, count, uneven

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Partition the concrete tensor according to the imported split convention.
        sections = self.sections
        if sections is None:
            width = value.shape[self.axis]
            if not self.uneven and width % self.count:
                raise ValueError('Equal Split requires a divisible axis length.')
            chunk = (width+self.count-1)//self.count
            sections = (*((chunk,)*(self.count-1)), width-chunk*(self.count-1))
        if min(sections) < 0 or len(sections) != self.count:
            raise ValueError('Split sections must be nonnegative and match output count.')
        return value.split(sections, self.axis)


@beartype
class Output(torch.nn.Module):
    # Select one result from a concrete operation with multiple outputs.
    def __init__(self, module: torch.nn.Module, index: int):
        # Bind a concrete multi-output module and the output index to select.
        super().__init__()
        self.module, self.index = module, index

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Select the configured output from the concrete module's returned values.
        return self.module(value)[self.index]


@register('Split', (2, 11))
@beartype
def split_attribute(context: Context) -> None:
    # Import split sizes from the attributes used by older ONNX opsets.
    context.attributes_only('axis', 'split')
    sections = context.attributes.get('split')
    __emit(context, None if sections is None else tuple(sections), False)


@register('Split', (13, 18))
@beartype
def split_input(context: Context) -> None:
    # Import split sizes from the tensor input used by newer ONNX opsets.
    context.attributes_only('axis', 'num_outputs')
    count = context.attributes.get('num_outputs')
    sections = None
    if len(context.node.input)>1 and context.node.input[1]:
        sizes = context.constant(1)
        if sizes.dtype != torch.int64 or sizes.ndim != 1 or count is not None:
            raise ValueError('Split requires int64 sections or num_outputs, not both.')
        sections = tuple(sizes.tolist())
    if count is not None and count != len(context.node.output):
        raise ValueError('Split num_outputs disagrees with declared output names.')
    __emit(context, sections, count is not None)


@beartype
def __emit(context: Context, sections: tuple[int, ...] | None, uneven: bool) -> None:
    # Emit a shared concrete split and separate abstract selections for each output.
    module = Split(context.attributes.get('axis', 0), sections, len(context.node.output), uneven)
    operators = tuple(Affine(Samplewise(Output(module, index))) for index in range(len(context.node.output)))
    context.builder.emit(tuple(context.node.output), (context.input(0),), module, operators)
