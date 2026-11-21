from beartype import beartype
import torch


@beartype
def plane(wedge, coefficient, lower, upper, slope):
    # Support the lower convex hull of a ReLU value plus its weighted phase indicator.
    crossing = (lower < 0) & (upper > 0)
    left = torch.where(crossing, lower, -torch.ones_like(lower))
    right = torch.where(crossing, upper, torch.ones_like(upper))
    middle = coefficient.clamp(max=0)
    left_slope = middle/(-left)
    right_slope = wedge+(coefficient-middle)/right
    convex = left_slope <= right_slope
    tangent = left_slope+slope*(right_slope-left_slope)
    chord = (wedge*right+coefficient)/(right-left)
    gradient = torch.where(convex, tangent, chord)
    bias = torch.where(convex, middle, -chord*left)
    return gradient, bias
