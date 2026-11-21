from beartype import beartype
import torch


@beartype
def resolve(left, right):
    # Remove a phase literal when both complementary cases have whole-region certificates.
    first, second = set(left), set(right)
    only_left, only_right = first-second, second-first
    if len(only_left) != 1 or len(only_right) != 1:
        return None
    a, b = next(iter(only_left)), next(iter(only_right))
    if a[:2] != b[:2] or a[2] != -b[2]:
        return None
    return tuple(sorted(first & second))


@beartype
def strengthen(literals, certificate, entries):
    # Prefer shorter certified clauses without changing any existing pool slot.
    pending = [(literals, certificate)]
    known = {previous for previous, _ in entries}
    visited = {literals}
    for clause, bound in pending:
        for previous, previous_bound in entries:
            parent = resolve(clause, previous)
            if parent is not None and parent not in known and parent not in visited:
                visited.add(parent)
                pending.append((parent, torch.minimum(bound, previous_bound)))
    return sorted(pending, key=lambda item: len(item[0]))
