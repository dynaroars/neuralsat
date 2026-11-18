from fractions import Fraction
from functools import reduce
import torch
from beartype import beartype
from ....language.tensor.data import constant_elements
from .form import Cell, Form
from .registry import rules, atom


@beartype
def broadcast(form, shape):
    # Repeat exact scalar forms according to tensor broadcasting without converting their coefficients.
    positions = torch.arange(len(form.cells)).reshape(form.shape).expand(shape).flatten().tolist()
    return tuple(form.cells[index] for index in positions)


@rules.register('constant', 'tensor_constant')
@beartype
def constant(extractor, expression):
    # Preserve each literal as an exact affine offset.
    return Form(expression.shape, tuple(Cell(offset=value.value) for value in constant_elements(expression)))


@rules.register('+')
@beartype
def addition(extractor, expression):
    # Add broadcasted scalar forms with exact rational coefficients.
    return __addition(extractor, expression, Fraction(1))


@rules.register('-')
@beartype
def subtraction(extractor, expression):
    # Subtract the final operand after broadcasting its exact scalar forms.
    return __addition(extractor, expression, Fraction(-1))


@rules.register('*')
@beartype
def multiplication(extractor, expression):
    # Extract products with at most one symbolic factor per output coordinate.
    rows = __rows(extractor, expression)
    if any(sum(bool(cell.terms) for cell in row) > 1 for row in rows):
        return atom(extractor, expression)
    return Form(expression.shape, tuple(reduce(__product, row) for row in rows))


@rules.register('/')
@beartype
def division(extractor, expression):
    # Scale numerators by exact nonzero constant divisors and retain all other divisions as graph terms.
    rows = __rows(extractor, expression)
    if any(row[1].terms or row[1].offset == 0 for row in rows):
        return atom(extractor, expression)
    return Form(expression.shape, tuple(reduce(__quotient, row) for row in rows))


@beartype
def __rows(extractor, expression):
    # Align operand cells by broadcasted output coordinate before applying arithmetic.
    forms = tuple(broadcast(extractor(value), expression.shape) for value in expression.operands)
    return tuple(zip(*forms, strict=True))


@beartype
def __addition(extractor, expression, final_sign):
    # Sum aligned cells with an explicit sign for the final operand.
    rows = __rows(extractor, expression)
    cells = []
    for row in rows:
        signs = (Fraction(1),)*(len(row)-1)+(final_sign,)
        cells.append(reduce(Cell.plus, (value.scaled(sign) for value, sign in zip(row, signs, strict=True)), Cell()))
    return Form(expression.shape, tuple(cells))


@beartype
def __product(value, factor):
    # Scale the single symbolic factor by the other factor's exact constant offset.
    if factor.terms:
        return factor.scaled(value.offset)
    return value.scaled(factor.offset)


@beartype
def __quotient(value, divisor):
    # Divide every affine coefficient by an already validated exact constant.
    return value.scaled(1/divisor.offset)
