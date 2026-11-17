from .declaration import TensorDeclaration
from .expression import Expression, Not, constant, operation
from .literal import Literal


OPERATORS = {
    'Plus': '+', 'Minus': '-', 'Negate': '-', 'Multiply': '*',
    'And': 'and', 'Or': 'or', 'Equal': '=', 'NotEqual': '!=',
    'GreaterEqual': '>=', 'GreaterThan': '>', 'LessEqual': '<=', 'LessThan': '<',
}


def adapt_expression(root: object, symbols: dict[str, Expression],
                     declarations: dict[tuple[str, str], TensorDeclaration]) -> Expression:
    pending = [(root, False, ())]
    results = []
    while pending:
        node, ready, children = pending.pop()
        kind = type(node).__name__
        if kind in ('Float', 'Int'):
            results.append(constant(Literal(node.lexeme, source_type=node.dtype.name)))
        elif kind == 'Var':
            results.append(__variable(node, symbols, declarations))
        elif ready:
            operands = tuple(results[-len(children):]) if children else ()
            if children:
                del results[-len(children):]
            results.append(__operation(kind, operands))
        else:
            if kind not in OPERATORS:
                raise NotImplementedError(f'Unsupported official VNNLIB expression: {kind}')
            children = node.children()
            pending.append((node, True, children))
            pending.extend((child, False, ()) for child in reversed(children))
    if len(results) != 1:
        raise ValueError('Malformed official expression tree.')
    return results[0]


def __variable(node: object, symbols: dict[str, Expression],
               declarations: dict[tuple[str, str], TensorDeclaration]) -> Expression:
    declaration = declarations[(node.network_name, node.name)]
    indices = tuple(node.indices)
    if len(indices) != len(declaration.shape) or any(
        index < 0 or index >= dimension for index, dimension in zip(indices, declaration.shape)
    ):
        raise ValueError(f'Invalid index for {node.network_name}.{node.name}: {indices}')
    name = f'{node.network_name}.{node.name}[{",".join(map(str, indices))}]'
    if name not in symbols:
        symbols[name] = Expression('symbol', value=name)
    return symbols[name]


def __operation(kind: str, operands: tuple[Expression, ...]) -> Expression:
    if kind == 'NotEqual':
        return Not(operation('=', *operands))
    if kind == 'Minus' and len(operands) > 2:
        result = operands[0]
        for operand in operands[1:]:
            result = operation('-', result, operand)
        return result
    return operation(OPERATORS[kind], *operands)
