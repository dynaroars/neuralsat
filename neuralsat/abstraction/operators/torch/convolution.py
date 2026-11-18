import torch
from ..convolution import Conv2d, ConvTranspose2d
from ..conversion import register

register(torch.nn.Conv2d)(Conv2d)
register(torch.nn.ConvTranspose2d)(ConvTranspose2d)
