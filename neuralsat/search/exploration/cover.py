from dataclasses import dataclass
from beartype import beartype
import torch
from .restoration import scorers


@beartype
@dataclass
class Cover:
    # Describe a complete partition using unresolved archive rows and proven region bounds.
    rows: list
    closed: torch.Tensor
    priority: float
    visited: int = 1


@beartype
def restore(archive, node=0):
    # Select whole alternative pairs recursively while retaining each original parent as fallback.
    score = scorers.resolve(archive.storage.settings.exploration_restore)
    return __restore(archive, node, score)


@beartype
def __restore(archive, node, score):
    # Count every completed alternative subtree once while selecting one covering partition.
    row = archive.rows[node]
    closed = archive.closed[node]
    closed_priority = archive.closed_priority(node)
    priority = max(archive.bounds[node], closed_priority)
    best = Cover([] if archive.terminal[node] else [row], closed, priority)
    expanded, visited = None, 1
    for left, right in archive.pairs[node]:
        if not archive.ready[left] or not archive.ready[right]:
            continue
        first, second = __restore(archive, left, score), __restore(archive, right, score)
        descendants = first.visited+second.visited
        visited += descendants
        closed = archive.task.merge_closed(archive.closed[node], archive.task.merge_closed(first.closed, second.closed))
        candidate = Cover(first.rows+second.rows, closed, max(closed_priority, first.priority, second.priority), descendants)
        if expanded is None or score(candidate) > score(expanded):
            expanded = candidate
    selected = best if archive.terminal[node] or expanded is None else expanded
    selected.visited = visited
    return selected
