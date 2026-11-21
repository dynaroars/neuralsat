from collections.abc import Mapping
from pathlib import Path
from beartype import beartype
import onnx
from .tensors import shape
from .topology import ordered_nodes


@beartype
def infer(path: str | Path, inputs: Mapping[str, tuple[tuple[int, ...], str]]):
    # Infer ordered output names, shapes and types using the supplied concrete input dimensions.
    model = onnx.load(path)
    initializers = {value.name for value in model.graph.initializer}
    ports = tuple(value for value in model.graph.input if value.name not in initializers)
    if len(ports) != len(inputs):
        raise ValueError('Declared inputs must match the number of ONNX model inputs.')
    names = tuple(port.name for port in ports)
    if len(names) != len(set(names)) or any(not name for name in names):
        raise ValueError('ONNX inputs must have distinct nonempty names.')
    if set(names).intersection(inputs) and set(names) != set(inputs):
        raise ValueError('Use either all ONNX input names or positional aliases, not a mixture.')
    bindings = names if set(names) == set(inputs) else tuple(inputs)
    symbols = {}
    for port, name in zip(ports, bindings, strict=True):
        concrete, dtype = inputs[name]
        __bind(port, concrete, dtype, symbols)
    for port in (*model.graph.value_info, *model.graph.output):
        for dimension in port.type.tensor_type.shape.dim:
            if dimension.dim_param in symbols:
                dimension.dim_value = symbols[dimension.dim_param]
    nodes = ordered_nodes(model.graph)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    names = tuple(port.name for port in inferred.graph.output)
    if len(names) != len(set(names)) or any(not name for name in names):
        raise ValueError('ONNX outputs must have distinct nonempty names.')
    outputs = {port.name: __output(port) for port in inferred.graph.output}
    return bindings, outputs


@beartype
def __bind(port: onnx.ValueInfoProto, concrete: tuple[int, ...], dtype: str, symbols: dict) -> None:
    # Specialize unknown input dimensions while enforcing declared static dimensions and shared symbols.
    declared = shape(port)
    tensor = port.type.tensor_type
    element = onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type)
    floating = element.kind == 'f' or element.name == 'bfloat16'
    if dtype != element.name and not (dtype == 'real' and floating):
        raise TypeError(f'Input {port.name!r} requires dtype {element.name!r}, received {dtype!r}.')
    if tensor.HasField('shape') and len(declared) != len(concrete):
        raise ValueError(f'Input {port.name!r} rank disagrees with the ONNX model.')
    for expected, actual in zip(declared, concrete):
        if isinstance(expected, int) and expected != actual:
            raise ValueError(f'Input {port.name!r} shape disagrees with the ONNX model.')
        if isinstance(expected, str) and expected:
            if expected in symbols and symbols[expected] != actual:
                raise ValueError(f'ONNX dimension {expected!r} has inconsistent input sizes.')
            symbols[expected] = actual
    tensor.shape.Clear()
    tensor.shape.SetInParent()
    for size in concrete:
        tensor.shape.dim.add().dim_value = size


@beartype
def __output(port: onnx.ValueInfoProto):
    # Require a fixed tensor output signature without guessing dimensions from one execution.
    dimensions = shape(port)
    tensor = port.type.tensor_type
    if not tensor.HasField('shape') or any(type(size) is not int for size in dimensions):
        raise ValueError(f'Cannot infer a fixed shape for ONNX output {port.name!r}; supply an explicit output declaration.')
    dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type).name
    return dimensions, dtype
