from dataclasses import dataclass
from beartype import beartype
from ...core.expression import Not, operation
from .registry import adapters, Adapter


@beartype
def children(node):
    # Retrieve parser operands and adapt them through the shared expression translator.
    return node.children()


@beartype
@dataclass(frozen=True)
class Build:
    # Construct a symbolic operation from adapted VNNLIB child expressions.
    operator: str

    def __call__(self, node, operands, symbols, declarations):
        # Construct the registered symbolic operation from adapted parser operands.
        return operation(self.operator, *operands)


@beartype
def unequal(node, operands, symbols, declarations):
    # Translate disequality as the negation of symbolic equality.
    return Not(operation('=', *operands))


@beartype
def subtract(node, operands, symbols, declarations):
    # Preserve unary negation and ordered n-ary subtraction when translating parser nodes.
    if len(operands) <= 2:
        return operation('-', *operands)
    result = operands[0]
    for operand in operands[1:]:
        result = operation('-', result, operand)
    return result


adapters.register('Plus')(Adapter(children, Build('+')))
adapters.register('Minus')(Adapter(children, subtract))
adapters.register('Negate')(Adapter(children, Build('-')))
adapters.register('Multiply')(Adapter(children, Build('*')))
adapters.register('And')(Adapter(children, Build('and')))
adapters.register('Or')(Adapter(children, Build('or')))
adapters.register('Equal')(Adapter(children, Build('=')))
adapters.register('NotEqual')(Adapter(children, unequal))
adapters.register('GreaterEqual')(Adapter(children, Build('>=')))
adapters.register('GreaterThan')(Adapter(children, Build('>')))
adapters.register('LessEqual')(Adapter(children, Build('<=')))
adapters.register('LessThan')(Adapter(children, Build('<')))
