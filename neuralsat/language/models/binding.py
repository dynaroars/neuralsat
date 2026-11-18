from dataclasses import replace
from itertools import product
from math import prod
from beartype import beartype
from .network import Network
from ..tensor.symbol import Tensor


@beartype
def bind(specification, network: Network):
    # Replace imported scalar ports with indexed tensors from one explicitly bound symbolic network.
    declaration, = specification.declarations
    if len(declaration.inputs) != len(network.inputs) or len(declaration.outputs) != len(network.outputs):
        raise ValueError('Imported declarations and bound network must have matching port counts.')
    input_ports = __ports(declaration.inputs, network.inputs)
    output_ports = __ports(declaration.outputs, network.outputs)
    arguments = tuple(Tensor(f'{declaration.name}.{port.name}', shape=actual.shape)
                      for port, actual in zip(input_ports, network.inputs.values(), strict=True))
    outputs = network(*arguments)
    outputs = (outputs,) if len(network.outputs) == 1 else outputs
    replacements = {}
    for port, value in zip((*input_ports, *output_ports), (*arguments, *outputs), strict=True):
        if specification.version == '2.0' and port.shape != value.shape:
            raise ValueError('VNNLIB 2.0 tensor shapes must match the bound network exactly.')
        if prod(port.shape) != prod(value.shape):
            raise ValueError('Imported port size disagrees with the bound network.')
        flattened = value.reshape(prod(value.shape))
        for coordinate, indices in enumerate(product(*(range(size) for size in port.shape))):
            name = f'{declaration.name}.{port.name}[{",".join(map(str, indices))}]'
            if name in specification.symbols:
                replacements[id(specification.symbols[name])] = flattened[coordinate]
    pending = [(value, False) for value in specification.assertions]
    while pending:
        value, ready = pending.pop()
        if id(value) in replacements:
            continue
        if not ready:
            pending.append((value, True))
            pending.extend((operand, False) for operand in value.operands)
            continue
        replacements[id(value)] = replace(value, operands=tuple(replacements[id(operand)] for operand in value.operands))
    return tuple(replacements[id(value)] for value in specification.assertions)


@beartype
def __ports(declarations, ports):
    # Match declared model ports by explicit ONNX names or unambiguous declared identities.
    if any(value.dtype != 'Real' for value in declarations):
        raise NotImplementedError('Typed VNNLIB network execution requires explicit typed semantics.')
    by_name = {value.onnx_name or value.name: value for value in declarations}
    if len(by_name) != len(declarations):
        raise ValueError('Imported ports must have distinct model bindings.')
    if set(by_name) == set(ports):
        return tuple(by_name[name] for name in ports)
    if len(ports) == 1 and declarations[0].onnx_name is None:
        return declarations
    raise ValueError('Bind each imported port using its declared or explicit ONNX name.')
