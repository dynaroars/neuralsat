from beartype import beartype
import torch
from ....settings import DEFAULTS


@beartype
def layernorm_intervals(lower, upper, epsilon):
    # Enclose the intermediate quantities used by LayerNorm propagation.
    width = lower.shape[-1]
    center, radius = (lower+upper)/2, (upper-lower)/2
    centered = center-center.mean(-1, keepdim=True)
    spread = ((1-2/width)*radius+radius.mean(-1, keepdim=True)).clamp(min=0)
    low, high = centered-spread, centered+spread
    square_lower = torch.where((low <= 0) & (high >= 0), 0., torch.minimum(low.square(), high.square()))
    square_upper = torch.maximum(low.square(), high.square())
    norm, reach = centered.norm(dim=-1, keepdim=True), radius.norm(dim=-1, keepdim=True)
    square_center = centered.square().mean(-1, keepdim=True)
    cross = (centered.abs()*radius).mean(-1, keepdim=True)
    projection = centered/torch.where(norm > 0, norm, 1.)
    projection_lower = (norm-(projection.abs()*radius).sum(-1, keepdim=True)).clamp(min=0).square()/width
    pair = torch.zeros_like(norm)
    rows = max(1, min(width, DEFAULTS.layernorm_pair_budget//max(lower.numel(), 1)))
    for start in range(0, width, rows):
        gaps = (lower[..., start:start+rows, None]-upper[..., None, :]).clamp(min=0)
        pair = pair+gaps.square().sum((-1, -2)).unsqueeze(-1)/(width*width)
    var_lower = torch.stack((square_lower.mean(-1, keepdim=True), (norm-reach).clamp(min=0).square()/width,
                             square_center-2*cross, projection_lower, pair)).amax(0)
    var_upper = torch.stack((square_upper.mean(-1, keepdim=True), (norm+reach).square()/width,
                             spread.square().mean(-1, keepdim=True)+square_center+2*cross)).amin(0)
    vlow, vhigh = var_lower+epsilon, torch.maximum(var_lower, var_upper)+epsilon
    rlow, rhigh = vhigh.rsqrt(), vlow.rsqrt()
    products = torch.stack((low*rlow, low*rhigh, high*rlow, high*rhigh))
    limit = (width-1)**0.5
    return centered, low, high, vlow, vhigh, rlow, rhigh, products.amin(0).clamp(min=-limit), products.amax(0).clamp(max=limit)
