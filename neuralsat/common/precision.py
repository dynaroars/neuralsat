from contextlib import contextmanager
from beartype import beartype
import torch


@contextmanager
@beartype
def scope(allow_tf32: bool):
    # Apply explicit CUDA arithmetic precision and restore the caller's backend flags afterward.
    matmul = torch.backends.cuda.matmul.allow_tf32
    convolution = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = convolution
