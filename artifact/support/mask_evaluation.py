import torch

from neuralsat.language.tensor.data import constant_elements


def evaluate(expression, values, operations=None):
    # Evaluate supported symbolic test expressions through independent concrete tensor handlers.
    handlers = OPERATIONS | (operations or {})
    pending, results = [(expression, False)], {}
    while pending:
        node, ready = pending.pop()
        if id(node) in results:
            continue
        if not ready:
            pending.append((node, True))
            pending.extend((operand, False) for operand in node.operands)
            continue
        operands = [results[id(operand)] for operand in node.operands]
        results[id(node)] = handlers[node.operator](node, operands, values)
    return results[id(expression)]


def __symbol(node, operands, values):
    # Resolve a symbolic mask input from the concrete test assignment.
    return values[node.value]


def __constant(node, operands, values):
    # Decode a scalar constant for independent expression evaluation.
    return torch.tensor(int(node.value), device='cuda')


def __tensor(node, operands, values):
    # Decode a stored tensor constant for independent expression evaluation.
    dtype = dict(node.attributes)['source_dtype']
    return torch.tensor([int(item.value) for item in constant_elements(node)], dtype=getattr(torch, dtype),
                        device='cuda').reshape(node.shape)


def __reshape(node, operands, values):
    # Reshape an evaluated mask tensor to its declared symbolic shape.
    return operands[0].reshape(node.shape)


def __concat(node, operands, values):
    # Concatenate evaluated mask operands along the declared axis.
    return torch.cat(operands, dim=dict(node.attributes)['axis'])


def __any(node, operands, values):
    # Reduce evaluated Boolean entries by logical disjunction.
    return operands[0].any(dim=dict(node.attributes)['axis'])


def __all(node, operands, values):
    # Reduce evaluated Boolean entries by logical conjunction.
    return operands[0].all(dim=dict(node.attributes)['axis'])


def __count(node, operands, values):
    # Count true entries in the evaluated mask along the requested axes.
    return operands[0].sum(dim=dict(node.attributes)['axis'])


def __not(node, operands, values):
    # Negate the evaluated Boolean mask.
    return operands[0].logical_not()


def __le(node, operands, values):
    # Compare evaluated operands elementwise with a nonstrict upper limit.
    return operands[0] <= operands[1]


def __xor(node, operands, values):
    # Apply bitwise XOR to the evaluated parameter mask and word values.
    return operands[0].logical_xor(operands[1])


OPERATIONS = {'symbol': __symbol, 'constant': __constant, 'tensor_constant': __tensor,
              'reshape': __reshape, 'concat': __concat, 'any': __any, 'all': __all, 'count': __count,
              'not': __not, '<=': __le, 'bitxor': __xor}
