from beartype import beartype
from ...models.declaration import TensorDeclaration
from ...core.expression import Expression, constant
from ...numerics.literal import Literal
from .registry import adapters, Adapter


def no_children(node):
    # Reject operands on a parser node that must be a leaf.
    return ()


def literal(node, operands, symbols, declarations):
    # Preserve the parser literal's exact source text and declared scalar type.
    return constant(Literal(node.lexeme, source_type=node.dtype.name))


def declared_variable(node, operands, symbols, declarations):
    # Adapt a declared parser variable while preserving its type and shape metadata.
    return variable(node, symbols, declarations)


@beartype
def variable(node: object, symbols: dict[str, Expression],
               declarations: dict[tuple[str, str], TensorDeclaration]) -> Expression:
    # Resolve a parser variable to its validated declaration and symbolic expression.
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


adapters.register('Float', 'Int')(Adapter(no_children, literal))
adapters.register('Var')(Adapter(no_children, declared_variable))
