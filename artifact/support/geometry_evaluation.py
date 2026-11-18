from functools import reduce
import operator
import torch

from .mask_evaluation import evaluate as evaluate_graph
from neuralsat.language.tensor.data import constant_elements


def evaluate(expression, values):
    # Evaluate supported symbolic test expressions through independent concrete tensor handlers.
    return evaluate_graph(expression, values, OPERATIONS)


def __constant(node, operands, values):
    # Decode a scalar constant for independent expression evaluation.
    return torch.tensor(float(node.value), dtype=torch.float64, device='cuda')


def __tensor(node, operands, values):
    # Decode a stored tensor constant for independent expression evaluation.
    return torch.tensor([float(item.value) for item in constant_elements(node)], dtype=torch.float64,
                        device='cuda').reshape(node.shape)


def __index(node, operands, values):
    # Apply concrete tensor indices corresponding to a symbolic selection.
    constructors = {'integer': int, 'slice': slice, 'newaxis': __newaxis}
    indices = tuple(constructors[kind](*args) for kind, *args in dict(node.attributes)['indices'])
    return operands[0][indices]


def __newaxis():
    # Represent a newly inserted axis in the concrete index tuple.
    return None


def __reduce(node, operands, values):
    # Evaluate the selected axis reduction on the concrete operand tensor.
    return reduce(FUNCTIONS[node.operator], operands)


def __where(node, operands, values):
    # Select concrete tensor values according to the evaluated Boolean condition.
    return torch.where(*operands)


def __stack(node, operands, values):
    # Stack evaluated tensor operands along the specified axis.
    return torch.stack(operands, dim=dict(node.attributes)['axis'])


FUNCTIONS = {'min': torch.minimum, 'max': torch.maximum, '+': operator.add, '-': operator.sub,
             '*': operator.mul, '/': operator.truediv, '<': operator.lt, '>': operator.gt,
             '>=': operator.ge, 'and': torch.logical_and}
OPERATIONS = dict.fromkeys(FUNCTIONS, __reduce) | {
    'constant': __constant, 'tensor_constant': __tensor, 'index': __index, 'where': __where, 'stack': __stack}
