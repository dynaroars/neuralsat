import torch
from ..normalization import BatchNorm, LayerNorm
from ..conversion import register

register(torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)(BatchNorm)
register(torch.nn.LayerNorm)(LayerNorm)
