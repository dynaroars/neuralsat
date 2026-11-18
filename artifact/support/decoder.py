import torch


def branches(offsets, anchors, reference, threshold):
    # Compute concrete decoder branch expressions for the independent test fixture.
    cx = anchors[..., 0]+anchors[..., 2]*offsets[..., 0]
    cy = anchors[..., 1]+anchors[..., 3]*offsets[..., 1]
    width = anchors[..., 2]*offsets[..., 2].exp()
    height = anchors[..., 3]*offsets[..., 3].exp()
    ones = torch.ones_like(width)
    xs = torch.stack((width, ones*(reference[2]-reference[0]), cx+width/2-reference[0], -cx+width/2+reference[2]), -1)
    ys = torch.stack((height, ones*(reference[3]-reference[1]), cy+height/2-reference[1], -cy+height/2+reference[3]), -1)
    negative = -threshold*(width*height+(reference[2]-reference[0])*(reference[3]-reference[1]))
    values = (1+threshold)*xs[..., :, None]*ys[..., None, :]+negative[..., None, None]
    return torch.cat((values.flatten(-2), negative[..., None]), -1)


def margin(offsets, anchors, reference, threshold):
    # Compute the decoder-margin value directly for comparison with bound planes.
    center = anchors[..., :2]+anchors[..., 2:]*offsets[..., :2]
    extent = anchors[..., 2:]*offsets[..., 2:].exp()
    left, right = center-extent/2, center+extent/2
    intersection = (torch.minimum(right, reference[2:])-torch.maximum(left, reference[:2])).clamp(min=0).prod(-1)
    union = extent.prod(-1)+(reference[2:]-reference[:2]).prod()-intersection
    return intersection-threshold*union
