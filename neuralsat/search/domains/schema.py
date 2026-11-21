from beartype import beartype
from .column import Column
from .columns import layout


OPTIONAL = ('slope', 'slope_present', 'beta', 'wedge', 'optimized', 'mining', 'certified')


@beartype
def prepare(columns, batch, settings, size):
    # Validate the complete incoming schema before publishing any logical column growth.
    missing = set(columns)-set(batch.tensors)
    if any(key[0] != 'cache' or key[1] not in OPTIONAL for key in missing):
        raise ValueError('A domain batch is missing required state fields.')
    shapes = {}
    for key, value in batch.tensors.items():
        if value.shape[0] != len(batch):
            raise ValueError('Every domain field must share its verification batch size.')
        if key not in columns:
            if key[0] != 'cache' or key[1] not in OPTIONAL:
                raise ValueError(f'Unexpected domain schema change: {key}')
            shapes[key] = tuple(value.shape[1:])
            continue
        previous = columns[key]
        if value.dtype != previous.dtype or value.ndim != len(previous.features)+1:
            raise ValueError(f'Incompatible domain field: {key}')
        axis, _ = layout(key)
        changing = None if axis is None else axis % value.ndim-1
        if any(value.shape[index+1] != extent for index, extent in enumerate(previous.features) if index != changing):
            raise ValueError(f'Fixed domain feature dimensions changed: {key}')
        shape = list(previous.features)
        if changing is not None:
            shape[changing] = max(shape[changing], value.shape[changing+1])
        shapes[key] = tuple(shape)
    result = dict(columns)
    for key, shape in shapes.items():
        if key not in result:
            result[key] = Column(shape, batch.tensors[key].dtype, layout(key)[1], settings, size)
        else:
            result[key].features = shape
    return result
