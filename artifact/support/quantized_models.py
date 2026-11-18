import torch
from neuralsat.model.checkpoint import parameter_tensors


class IntegerAffine(torch.nn.Module):
    # Provide an affine test layer with explicitly stored integer parameters.
    def __init__(self):
        # Store explicitly typed weights and bias for the affine checkpoint fixture.
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[1, -3, 7], [-2, 4, 6]], dtype=torch.int8), requires_grad=False)
        self.bias = torch.nn.Parameter(torch.tensor([17, -19], dtype=torch.int32), requires_grad=False)
        self.register_buffer('scale', torch.tensor([0.125, 0.0625]))
        self.register_buffer('zero_point', torch.tensor([1, -2], dtype=torch.int32))

    def forward(self, x):
        # Evaluate the concrete test model on its supplied input tensors.
        weight = (self.weight.float() - self.zero_point[:, None]) * self.scale[:, None]
        return x @ weight.T + self.bias.float() * self.scale


class BranchedQuantized(torch.nn.Module):
    # Provide a branched model with mixed parameter storage for checkpoint tests.
    def __init__(self):
        # Construct shared and branched layers with distinct parameter storage widths.
        super().__init__()
        self.left = IntegerAffine()
        self.right = IntegerAffine()

    def forward(self, x, z):
        # Evaluate the concrete test model on its supplied input tensors.
        left, right = self.left(x).relu(), self.right(z)
        return left + right, left - right


class BufferedAffine(torch.nn.Module):
    # Provide affine weights stored as buffers for testing parameter extraction.
    def __init__(self):
        # Register buffered affine parameters for testing custom extraction handlers.
        super().__init__()
        self.register_buffer('codes', torch.tensor([[1, -2], [3, -4]], dtype=torch.int16))
        self.register_buffer('scale', torch.tensor(0.125))

    def forward(self, x):
        # Evaluate the concrete test model on its supplied input tensors.
        return x @ (self.codes.float() * self.scale).T


@parameter_tensors.register(BufferedAffine)
def buffered_parameters(module):
    # Expose the example module's buffered weights through the parameter-extraction registry.
    return {'codes': module.codes}
