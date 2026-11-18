from math import prod
from beartype import beartype
from ....settings import Settings
from ...bounding.optimization.policy import current


@beartype
def prefer_dense(wedge, operator, bounds, settings: Settings | None = None) -> bool:
    # Compare expanded COO storage and working buffers with dense input and output coefficients.
    settings = current() if settings is None else settings
    entries = wedge.tensor._nnz()*prod(operator.weight.shape[1:])
    value_bytes = wedge.tensor.values().element_size()
    index_bytes = wedge.tensor.indices().element_size()
    sparse_bytes = entries*(wedge.tensor.ndim*index_bytes+value_bytes)*settings.sparse_convolution_working_factor
    batch, rows = wedge.tensor.shape[:2]
    dense_bytes = batch*rows*(prod(wedge.feature_shape)+prod(bounds.lower.shape[1:]))*value_bytes
    return sparse_bytes > min(dense_bytes, settings.sparse_convolution_max_bytes)
