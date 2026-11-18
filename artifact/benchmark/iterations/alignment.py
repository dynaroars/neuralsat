from bisect import bisect_right
from math import isfinite


def by_iteration(reference, native):
    # Join actual root and iteration numbers without pretending their branch choices coincide.
    left = {point.number('iteration'): point for point in reference.points if point.event in ('root', 'iteration')}
    right = {point.number('iteration'): point for point in native.points if point.event in ('root', 'iteration')}
    for number in sorted(set(left) | set(right)):
        yield number, left.get(number), right.get(number)


def asof(reference, native, field):
    # Compare latest observed states at common work or time checkpoints without extrapolating past either run.
    left = [(point.number(field), point) for point in reference.points if point.number(field) is not None]
    right = [(point.number(field), point) for point in native.points if point.number(field) is not None]
    if not left or not right:
        return
    left_axis, right_axis = [value for value, _ in left], [value for value, _ in right]
    horizon = min(left_axis[-1], right_axis[-1])
    for checkpoint in sorted(set(left_axis) | set(right_axis)):
        if checkpoint > horizon:
            break
        a, b = bisect_right(left_axis, checkpoint)-1, bisect_right(right_axis, checkpoint)-1
        yield checkpoint, left[a][1] if a >= 0 else None, right[b][1] if b >= 0 else None


def row(reference, native, axis, checkpoint, left, right, tolerance):
    # Describe two independently evolved queue states and retain their exact alignment gaps.
    result = {'axis': axis, 'checkpoint': checkpoint, 'matched_branch_states': False}
    for prefix, point in (('reference', left), ('native', right)):
        result[prefix+'_event'] = '' if point is None else point.event
        for field in ('iteration', 'original_iteration', 'picked', 'splits', 'generated_children', 'pruned_children',
                      'cumulative_picked', 'cumulative_splits', 'cumulative_children',
                      'pending', 'queue_lower', 'iteration_s', 'elapsed_s', 'total_elapsed_s'):
            result[prefix+'_'+field] = None if point is None else point.number(field)
        observed = None if point is None else point.number(axis)
        result[prefix+'_axis_gap'] = None if observed is None else checkpoint-observed
    delta, relation = difference(reference, native, left, right, tolerance)
    result['queue_lower_delta'] = delta
    result['comparison'] = relation
    return result


def difference(reference, native, left, right, tolerance):
    # Compare finite pending margins only when both snapshots represent a single unresolved root cover.
    if left is None or right is None:
        return None, 'missing_snapshot'
    if len(reference.roots) > 1 or len(native.roots) > 1:
        return None, 'multiple_root_groups'
    if any(point.number('pending') is None for point in (left, right)):
        return None, 'missing_pending_count'
    if any(point.number('pending') == 0 for point in (left, right)):
        return None, 'empty_queue'
    a, b = left.number('queue_lower'), right.number('queue_lower')
    if a is None or b is None or not isfinite(a) or not isfinite(b):
        return None, 'missing_finite_bound'
    delta = b-a
    relation = 'tied'
    if delta < -tolerance:
        relation = 'native_weaker'
    elif delta > tolerance:
        relation = 'native_stronger'
    return delta, relation
