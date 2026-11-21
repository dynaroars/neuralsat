from beartype import beartype
import torch


@beartype
def layout(key):
    # Identify extensible history and multiplier axes without changing fixed domain feature shapes.
    history = {'history_coordinate': (1, -1), 'history_value': (1, 0), 'history_side': (1, False)}
    if key[0] in history:
        return history[key[0]]
    if key[:2] == ('cache', 'beta'):
        return -1, 0
    if key[:2] == ('cache', 'certified'):
        return None, -torch.inf
    if key[:2] == ('cache', 'mining'):
        field = key[3].split('/')[-1]
        axis = -1 if field in ('node', 'coordinate', 'coefficient') else None
        return axis, {'node': -1, 'certificate': torch.inf}.get(field, 0)
    if key[:2] == ('cache', 'split'):
        return 1, {'node': -1, 'coordinate': 0, 'point': 0, 'sign': 0, 'score': 0}[key[2]]
    return None, 0


@beartype
def extend(value, shape, fill):
    # Pad a selected tensor while preserving every existing coordinate and decision slot.
    result = value.new_full(shape, fill)
    result[tuple(slice(0, size) for size in value.shape)] = value
    return result


@beartype
def history_capacity(settings):
    # Reserve only the initial history capacity rather than the entire permitted search depth.
    return settings.split_history_capacity if settings.search_depth is None else min(settings.split_history_capacity, settings.search_depth)
