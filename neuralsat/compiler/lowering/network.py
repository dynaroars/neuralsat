from beartype import beartype
from functools import singledispatch
from pathlib import Path
import torch
from ...abstraction.representation.graph.sequential import from_sequential
from ...abstraction.representation.graph.structure import Node
from ...abstraction.operators.batch import BatchLift
from ...model.graph import LoadedModel
from ...model.onnx import load_onnx
from ...language.core.expression import Expression
from ...language.models.network import Network
from ...settings import Settings
from .engine import Lowerer
from ...model.torch import load_module


@singledispatch
@beartype
def source_graph(source: object, network: Network, settings: Settings) -> LoadedModel:
    # Resolve a network source through its registered model-loading adapter.
    raise NotImplementedError(f'Model source {type(source).__name__} is not integrated.')


@source_graph.register(Path)
@beartype
def from_path(source: Path, network: Network, settings: Settings) -> LoadedModel:
    # Load a network path through the approved ONNX reader.
    return load_onnx(source, settings=settings)


@source_graph.register(torch.nn.Sequential)
@beartype
def from_torch(source: torch.nn.Sequential, network: Network, settings: Settings) -> LoadedModel:
    # Lift a sequential model graph with a separate verification batch axis.
    graph = from_sequential(source)
    shapes = {graph.inputs[0]: next(iter(network.inputs.values())).shape}
    # Add a verification batch around the model batch without changing the model graph.
    graph = type(graph)(graph.inputs, tuple(Node(node.name, BatchLift(node.operator), node.parents) for node in graph.nodes))
    output = graph.nodes[-1].name if graph.nodes else graph.inputs[0]
    return LoadedModel(graph, source, shapes, (output,))


@source_graph.register(torch.nn.Module)
@beartype
def from_module(source: torch.nn.Module, network: Network, settings: Settings) -> LoadedModel:
    # Import a PyTorch module graph through the registered FX reader.
    return load_module(source, tuple(port.shape for port in network.inputs.values()))


@source_graph.register(LoadedModel)
@beartype
def from_loaded(source: LoadedModel, network: Network, settings: Settings) -> LoadedModel:
    # Reuse an already imported model graph without reparsing it.
    return source


@beartype
def network_call(builder: Lowerer, expression: Expression) -> str:
    # Lower one symbolic network execution while sharing its parsed model and output bindings.
    attributes = dict(expression.attributes)
    network, call = attributes['network'], attributes['call']
    if attributes['parameter_names']:
        raise NotImplementedError('Symbolic parameter substitution is not integrated yet.')
    if id(call) not in builder.calls:
        source = builder.networks.get(network.name, network.source)
        # Reuse one parsed model definition across all calls to the same network.
        if id(network) not in builder.models:
            builder.models[id(network)] = source_graph(source, network, builder.settings)
        model = builder.models[id(network)]
        if len(model.inputs) != len(network.inputs) or len(model.outputs) != len(network.outputs):
            raise ValueError('Declared network ports do not match the model.')
        # Bind model input ports to this call's already-lowered symbolic arguments.
        names = {}
        for (name, shape), port, argument in zip(model.inputs.items(), network.inputs.values(), expression.operands, strict=True):
            if len(port.shape) != len(shape) or any(type(size) is int and size != actual for size, actual in zip(shape, port.shape)):
                raise ValueError('Network port shape disagrees with model input metadata.')
            names[name] = builder.numeric(argument)
        # Give each execution distinct node names while preserving shared model operators.
        for node in model.graph.nodes:
            names[node.name] = builder.append(None, node.operator, tuple(names[parent] for parent in node.parents))
        outputs = {}
        for name, source_name in zip(network.outputs, model.outputs, strict=True):
            outputs[name] = names[source_name]
        # Cache all outputs together so selecting another port does not duplicate the call.
        builder.calls[id(call)] = outputs
        builder.executions.setdefault(id(network), []).append(names)
    result = builder.calls[id(call)][attributes['output']]
    builder.expressions[id(expression)] = result
    return result
