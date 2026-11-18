from beartype import beartype
from dataclasses import dataclass
import re

from ..models.declaration import NetworkDeclaration, TensorDeclaration
from ..core.expression import Expression
from .expression import adapt_expression
from .legacy import upgrade


@beartype
@dataclass(frozen=True, slots=True)
class VnnlibDocument:
    # Retain imported declarations, assertions, and source-level metadata from the official parser.
    symbols: dict[str, Expression]
    assertions: tuple[Expression, ...]
    declarations: tuple[NetworkDeclaration, ...]
    version: str = '2.0'


@beartype
def read_vnnlib(text: str) -> VnnlibDocument:
    # Read declarations and assertions while retaining exact literal text and parser metadata.
    text, version = upgrade(text)
    try:
        import vnnlib
    except ImportError as error:
        raise ImportError('VNNLIB import requires the approved vnnlib package; install requirements.txt.') from error
    try:
        query = vnnlib.parse_query_string(text)
    except (vnnlib.VNNLibException, RuntimeError) as error:
        raise ValueError(f'Official VNNLIB parser rejected the file: {error}') from error
    header = re.match(r'(?:\s|;[^\n]*(?:\n|$))*\(vnnlib-version\s+<(\d+)\.(\d+)>\s*\)', text)
    if header is None or header.groups() != ('2', '0'):
        raise NotImplementedError('This adapter supports VNN-LIB 2.0 only.')
    declarations = tuple(__network(network) for network in query.networks)
    tensors = {(tensor.network, tensor.name): tensor for network in declarations
               for tensor in (*network.inputs, *network.outputs)}
    symbols: dict[str, Expression] = {}
    assertions = tuple(adapt_expression(assertion.expr, symbols, tensors) for assertion in query.assertions)
    return VnnlibDocument(symbols, assertions, declarations, version)


@beartype
def __network(network: object) -> NetworkDeclaration:
    # Adapt an official network declaration into the internal declaration record.
    if network.hidden:
        raise NotImplementedError('Hidden constraints are not supported yet.')
    if network.equal_to or network.isometric_to:
        raise NotImplementedError('Network equality/isomorphism declarations are not supported yet.')
    return NetworkDeclaration(network.name, tuple(__tensor(value) for value in network.inputs),
                              tuple(__tensor(value) for value in network.outputs))


@beartype
def __tensor(tensor: object) -> TensorDeclaration:
    # Adapt an official tensor declaration while retaining its declared type and shape.
    dtype = tensor.dtype.name
    if dtype not in ('Real', 'F16', 'BF16', 'F32', 'F64'):
        raise NotImplementedError(f'Unsupported network tensor type: {dtype}')
    shape = tuple(tensor.shape)
    if any(dimension < 0 for dimension in shape):
        raise NotImplementedError('Dynamic tensor shapes are not supported yet.')
    return TensorDeclaration(tensor.name, dtype, shape, tensor.kind.name,
                             tensor.network_name, tensor.onnx_name)
