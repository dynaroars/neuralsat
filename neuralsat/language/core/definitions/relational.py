from beartype import beartype
from math import prod
from ..schema import Operation, operations
from ..validation import Arity, Extension


@beartype
def global_robustness(expression) -> None:
    # Validate matching score shapes and distinct source and destination class indices.
    Extension(Arity(2, 2))(expression)
    left, right = expression.operands
    if expression.sort != 'Real' or left.sort != 'Real' or right.sort != 'Real':
        raise TypeError('GlobalRobustness requires real score tensors.')
    if not left.shape or left.shape != right.shape or left.shape[-1] < 2 or prod(left.shape) == 0:
        raise ValueError('Paired scores must have identical nonempty shapes and at least two classes.')
    if expression.shape != left.shape[:-1]:
        raise ValueError('GlobalRobustness retains every axis except the class axis.')
    attributes = dict(expression.attributes)
    source, destination = attributes.get('source'), attributes.get('destination')
    if any(type(label) is not int or not 0 <= label < left.shape[-1] for label in (source, destination)):
        raise ValueError('Source and destination must be valid integer class indices.')
    if source == destination:
        raise ValueError('Source and destination must differ.')


operations.register('global_robustness')(Operation('Real', global_robustness, empty_value=0.))
