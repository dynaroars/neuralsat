from dataclasses import dataclass
import re

from .declaration import NetworkDeclaration, TensorDeclaration
from .expression import Expression
from .vnnlib_expression import adapt_expression


@dataclass(frozen=True, slots=True)
class VnnlibDocument:
    symbols: dict[str, Expression]
    assertions: tuple[Expression, ...]
    declarations: tuple[NetworkDeclaration, ...]
    version: str = '2.0'


def read_vnnlib(text: str) -> VnnlibDocument:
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
    return VnnlibDocument(symbols, assertions, declarations)


def __network(network: object) -> NetworkDeclaration:
    if network.hidden:
        raise NotImplementedError('Hidden constraints are not supported yet.')
    if network.equal_to or network.isometric_to:
        raise NotImplementedError('Network equality/isomorphism declarations are not supported yet.')
    return NetworkDeclaration(network.name, tuple(__tensor(value) for value in network.inputs),
                              tuple(__tensor(value) for value in network.outputs))


def __tensor(tensor: object) -> TensorDeclaration:
    dtype = tensor.dtype.name
    if dtype not in ('Real', 'F16', 'BF16', 'F32', 'F64'):
        raise NotImplementedError(f'Unsupported network tensor type: {dtype}')
    shape = tuple(tensor.shape)
    if any(dimension < 0 for dimension in shape):
        raise NotImplementedError('Dynamic tensor shapes are not supported yet.')
    return TensorDeclaration(tensor.name, dtype, shape, tensor.kind.name,
                             tensor.network_name, tensor.onnx_name)
