import re
from beartype import beartype


@beartype
def upgrade(text: str) -> tuple[str, str]:
    # Translate legacy declarations and identifiers while leaving formulas and numerical tokens for the official parser.
    tokens = list(re.finditer(r';[^\n]*|"(?:[^"\\]|\\.)*"|\|[^|]*\||[()]|[^\s();]+|\s+', text))
    significant = [index for index, token in enumerate(tokens) if not token[0].isspace() and not token[0].startswith(';')]
    declarations, removed = {}, set()
    position, depth = 0, 0
    while position < len(significant):
        indices = significant[position:position+7]
        values = [tokens[index][0] for index in indices]
        length = {('(', 'declare-const'): 5, ('(', 'declare-fun'): 7}.get(tuple(values[:2])) if depth == 0 else None
        if length is None:
            depth += {'(': 1, ')': -1}.get(values[0], 0)
            position += 1
            continue
        if len(values) < length:
            raise ValueError('Official VNNLIB parser bridge found a truncated declaration.')
        values, indices = values[:length], indices[:length]
        expected = ['(', values[1], values[2], 'Real', ')']
        if length == 7:
            expected = ['(', values[1], values[2], '(', ')', 'Real', ')']
        match = re.fullmatch(r'([XY])_(\d+)', values[2])
        if values != expected or match is None or values[2] in declarations:
            raise ValueError('Official VNNLIB parser bridge requires unique X_i/Y_i real declarations.')
        declarations[values[2]] = (match[1], int(match[2]))
        removed.update(range(indices[0], indices[-1]+1))
        position += length
    if not declarations:
        return text, '2.0'
    counts = {}
    for prefix in ('X', 'Y'):
        indices = sorted(index for name, index in declarations.values() if name == prefix)
        if not indices or indices != list(range(len(indices))):
            raise ValueError('Official VNNLIB parser bridge requires contiguous input and output indices.')
        counts[prefix] = len(indices)
    output = []
    for index, token in enumerate(tokens):
        value = token[0]
        if index in removed:
            continue
        if value in declarations:
            prefix, coordinate = declarations[value]
            value = f'{prefix}[{coordinate}]'
        if re.fullmatch(r'[+-]?\d+', value):
            value += '.0'
        output.append('==' if value == '=' else value)
    header = f'(vnnlib-version <2.0>)\n(declare-network N (declare-input X real [{counts["X"]}]) (declare-output Y real [{counts["Y"]}]))\n'
    return header+''.join(output), '1.0'
