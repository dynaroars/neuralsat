from beartype import beartype
from ...common.discovery import discover
from ..models.declaration import TensorDeclaration
from ..core.expression import Expression
from .handlers.registry import adapters


@beartype
def adapt_expression(root: object, symbols: dict[str, Expression],
                     declarations: dict[tuple[str, str], TensorDeclaration]) -> Expression:
    # Translate an official parser expression through its registered node adapter.
    discover(__package__+'.handlers')
    pending = [(root, False, ())]
    results = []
    while pending:
        node, ready, children = pending.pop()
        adapter = adapters.resolve(type(node).__name__)
        if not ready:
            children = tuple(adapter.children(node))
            pending.append((node, True, children))
            pending.extend((child, False, ()) for child in reversed(children))
            continue
        operands = tuple(results[-len(children):]) if children else ()
        if children:
            del results[-len(children):]
        results.append(adapter.build(node, operands, symbols, declarations))
    if len(results) != 1:
        raise ValueError('Malformed official expression tree.')
    return results[0]
