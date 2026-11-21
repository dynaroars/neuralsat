from itertools import product
from beartype import beartype
import torch


@beartype
def planes(boxes, left, right):
    # Construct affine minorants and majorants for a product, including square tangents.
    low_left, high_left = boxes[left]
    low_right, high_right = boxes[right]
    zero = torch.zeros_like(low_left)
    count = len(boxes)
    lower, upper = [], []
    for x, y in ((low_left, low_right), (high_left, high_right)):
        coefficient = zero.new_zeros((zero.shape[0], count))
        coefficient[:, left] += y
        coefficient[:, right] += x
        lower.append((coefficient, -x*y))
    for x, y in ((low_left, high_right), (high_left, low_right)):
        coefficient = zero.new_zeros((zero.shape[0], count))
        coefficient[:, left] += y
        coefficient[:, right] += x
        upper.append((coefficient, -x*y))
    if left == right:
        midpoint = (low_left+high_left)/2
        coefficient = zero.new_zeros((zero.shape[0], count))
        coefficient[:, left] = 2*midpoint
        lower.append((coefficient, -midpoint.square()))
    return lower, upper


@beartype
def consequences(boxes, products, lower, upper):
    # Convert certified polynomial ranges into affine hidden inequalities through envelope sums.
    envelopes = [planes(boxes, *pair) for pair in products]
    result = []
    for side, limit, sign in ((0, upper, 1), (1, lower, -1)):
        for selected in product(*(pair[side] for pair in envelopes)):
            coefficient = sum(item[0] for item in selected)
            intercept = sum(item[1] for item in selected)
            result.append((sign*coefficient, sign*(limit-intercept[:, None])))
    return result
