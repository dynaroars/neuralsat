from hashlib import sha256


def digest(label: object, children: tuple[str, ...] = ()) -> str:
    # Hash canonical structural records for comparison without serializing result files.
    return sha256(repr((label, children)).encode()).hexdigest()


def official_fingerprint(root: object) -> str:
    # Fingerprint the official parser tree while retaining declarations and literal metadata.
    operators = {'Plus': '+', 'Multiply': '*', 'Minus': '-', 'Negate': '-',
                 'LessThan': '<', 'LessEqual': '<=', 'GreaterThan': '>', 'GreaterEqual': '>=',
                 'Equal': '=', 'And': 'and', 'Or': 'or', 'NotEqual': '!='}
    pending, results = [(root, False, ())], []
    while pending:
        node, ready, children = pending.pop()
        kind = type(node).__name__
        if kind in ('Float', 'Int'):
            results.append(digest(('literal', node.lexeme, node.dtype.name)))
        elif kind == 'Var':
            name = f'{node.network_name}.{node.name}[{",".join(map(str, node.indices))}]'
            results.append(digest(('symbol', name)))
        elif ready:
            arguments = tuple(results[-len(children):])
            del results[-len(children):]
            operator = operators[kind]
            if operator == '!=':
                result = digest('not', (digest('=', arguments),))
            elif kind == 'Minus' and len(arguments) > 2:
                result = arguments[0]
                for argument in arguments[1:]:
                    result = digest('-', (result, argument))
            else:
                result = digest(operator, arguments)
            results.append(result)
        else:
            children = node.children()
            pending.append((node, True, children))
            pending.extend((child, False, ()) for child in reversed(children))
    return results[0]


def neuralsat_fingerprint(root: object) -> str:
    # Fingerprint the adapted expression tree using the same structural conventions.
    pending, results = [(root, False)], {}
    while pending:
        node, ready = pending.pop()
        key = id(node)
        if key in results:
            continue
        if node.operator == 'constant':
            if node.literal is None or node.value != node.literal.value:
                raise ValueError('Imported numeric constant lost its exact source literal.')
            results[key] = digest(('literal', node.literal.text, node.literal.source_type))
        elif node.operator == 'symbol':
            results[key] = digest(('symbol', node.value))
        elif ready:
            results[key] = digest(node.operator, tuple(results[id(arg)] for arg in node.operands))
        else:
            pending.append((node, True))
            pending.extend((arg, False) for arg in reversed(node.operands))
    return results[id(root)]
