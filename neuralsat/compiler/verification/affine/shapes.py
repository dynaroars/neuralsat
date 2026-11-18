import torch
from beartype import beartype
from ...domains.views import select_integer, select_slice, select_newaxis
from .form import Form
from .registry import rules, atom


@rules.register('reshape')
@beartype
def reshape(extractor, expression):
    # Change only the shape metadata of a row-major affine tensor.
    return Form(expression.shape, extractor(expression.operands[0]).cells)


@rules.register('index')
@beartype
def indexing(extractor, expression):
    # Select affine rows through static indices and preserve dynamic selections as graph terms.
    selectors = {'integer': select_integer, 'slice': select_slice, 'newaxis': select_newaxis}
    encoded = dict(expression.attributes)['indices']
    if any(kind not in selectors for kind, *_ in encoded):
        return atom(extractor, expression)
    parent = extractor(expression.operands[0])
    positions, axis = torch.arange(len(parent.cells)).reshape(parent.shape), 0
    for kind, *parameters in encoded:
        positions, axis = selectors[kind](positions, axis, parameters)
    return Form(expression.shape, tuple(parent.cells[index] for index in positions.flatten().tolist()))


@rules.register('concat')
@beartype
def concatenate(extractor, expression):
    # Concatenate affine row identities along the explicitly requested tensor axis.
    forms = tuple(extractor(value) for value in expression.operands)
    cells, positions = [], []
    for form in forms:
        positions.append(torch.arange(len(cells), len(cells)+len(form.cells)).reshape(form.shape))
        cells.extend(form.cells)
    indices = torch.cat(positions, dim=dict(expression.attributes)['axis']).flatten().tolist()
    return Form(expression.shape, tuple(cells[index] for index in indices))
