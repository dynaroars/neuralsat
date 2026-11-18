from math import isfinite


def number(value, precision=3):
    # Format measured values compactly while keeping missing entries distinct from zero.
    if value is None or value == '':
        return '—'
    return f'{float(value):.{precision}f}' if isfinite(float(value)) else str(value)


def margin(value):
    # Preserve useful significant digits in queue-margin comparisons.
    return '—' if value is None else f'{float(value):.7g}'


def count(value):
    # Display exact work counters without a misleading fractional suffix.
    return '—' if value is None else f'{int(value):,}'


def link(label, path):
    # Link directly to a generated local artifact using its resolved filesystem path.
    return f'[{label}](<{path.resolve()}>)'


def table(headers, rows):
    # Render a Markdown table with escaped cell separators and one blank line after it.
    lines = ['| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |']
    lines.extend('| '+' | '.join(str(value).replace('|', '\\|') for value in row)+' |' for row in rows)
    return '\n'.join(lines)+'\n\n'


def outcome(row):
    # Show the normalized outcome and preserve differing original labels visibly.
    value = row['outcome']
    if value in ('unknown', 'error'):
        value += '/'+row['termination_reason']
    if row['raw_status'] and row['raw_status'] != row['outcome']:
        value += ' (raw '+row['raw_status']+')'
    return value
