from beartype import beartype
import torch


@beartype
def constraints(geometry, index: int, equality: torch.Tensor, difference: torch.Tensor,
                linear: torch.Tensor):
    # Add both ReLU complementarity equalities and the paired monotonicity inequality to one quadratic form.
    middle, radius, distance = (values[index+1] for values in (geometry.middle, geometry.radius, geometry.distance))
    center = geometry.pre_middle[index]
    left, right = geometry.left[index], geometry.right[index]
    scale = torch.where(radius > 0, radius, 1.)
    delta_scale = torch.where(distance > 0, distance, 1.)
    a, b = (equality/scale.square()).unbind(1)
    tau = difference/delta_scale.square()
    total, contrast = a+b, a-b
    uu = torch.diag_embed(total*radius.square())
    uv = torch.diag_embed(contrast*radius*distance/2)
    vv = torch.diag_embed((total/4+tau)*distance.square())
    diagonal = torch.cat((torch.cat((uu, uv), -1), torch.cat((uv, vv), -1)), -2)
    mean = radius[None, :, None]*(a[..., None]*left+b[..., None]*right)
    delta = distance[None, :, None]*(a[..., None]*left-b[..., None]*right)/2
    delta = delta + tau[..., None]*distance[None, :, None]*(left-right)
    cross = -torch.cat((mean, delta), -2)/2
    current = torch.cat((radius*total*(center-2*middle), distance*contrast*(center-2*middle)/2), -1)
    previous = (a*middle) @ left + (b*middle) @ right
    constant = (total*middle*(center-middle)).sum(-1)
    # Add nonnegative multipliers for a >= 0, a-z >= 0, and the upper ReLU triangle.
    pre = geometry.graph.preactivation[index]
    lo, hi = pre.lower[0], pre.upper[0]
    crossing = (lo < 0) & (hi > 0)
    slope = torch.where(crossing, hi/torch.where(crossing, hi-lo, 1.), (lo >= 0).to(lo))
    intercept = torch.where(crossing, -lo*slope, 0.)
    nonnegative, above, upper = (linear/scale).unbind(1)
    activation = nonnegative+above-upper
    preactivation = -above+upper*slope
    ax, ay = activation.unbind(1)
    zx, zy = preactivation.unbind(1)
    current = current + torch.cat(((ax+ay)*radius, (ax-ay)*distance/2), -1)
    previous = previous + zx @ left + zy @ right
    constant = constant + ((ax+ay)*middle+(zx+zy)*center+upper.sum(1)*intercept).sum(-1)
    return diagonal, cross, current, previous, constant
