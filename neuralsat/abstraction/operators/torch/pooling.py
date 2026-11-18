import torch
from ..affine import Affine
from ..pooling import MaxPool
from ..conversion import register

register(torch.nn.MaxPool2d)(MaxPool)
register(torch.nn.AvgPool2d, torch.nn.AdaptiveAvgPool2d)(Affine)
