import torch
from ..affine import Affine
from ..conversion import register

register(torch.nn.Identity, torch.nn.ZeroPad2d, torch.nn.ConstantPad2d,
         torch.nn.ReflectionPad2d, torch.nn.ReplicationPad2d, torch.nn.Upsample)(Affine)
