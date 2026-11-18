from math import prod
from collections import OrderedDict
from ...settings import DEFAULTS
from dataclasses import dataclass, field
from fractions import Fraction
import operator
from beartype import beartype
import torch
from ...common.registry import Registry
from ...language.tensor.data import constant_elements
from ...language.numerics.precision import enclose
from ...language.numerics.enclosure_cache import EnclosureCache


views = Registry('Input coordinate views')
__cache = OrderedDict()


@beartype
def view(expression):
    # Resolve static input views without interpreting arbitrary input computations as box constraints.
    key = id(expression)
    if key in __cache:
        __cache.move_to_end(key)
        return __cache[key][1]
    handler = views.entries.get(expression.operator)
    result = None if handler is None else handler(expression)
    __cache[key] = (expression, result)
    if len(__cache) > DEFAULTS.compiler_view_cache_entries:
        __cache.popitem(last=False)
    return result


@views.register('symbol')
def symbol(expression):
    # Associate each declared tensor element with its original flat input coordinate.
    return expression.value, torch.arange(prod(expression.shape)).reshape(expression.shape)


@views.register('reshape')
def reshape(expression):
    # Preserve input coordinate identities through a static reshape.
    parent = view(expression.operands[0])
    return None if parent is None else (parent[0], parent[1].reshape(expression.shape))


@views.register('index')
def index(expression):
    # Select static input coordinates using the same index encoding as the language.
    parent = view(expression.operands[0])
    if parent is None:
        return None
    selectors = {'integer': select_integer, 'slice': select_slice, 'newaxis': select_newaxis}
    encoded = dict(expression.attributes)['indices']
    if any(kind not in selectors for kind, *_ in encoded):
        return None
    value, axis = parent[1], 0
    for kind, *parameters in encoded:
        value, axis = selectors[kind](value, axis, parameters)
    return parent[0], value


def select_integer(value, axis, parameters):
    # Remove one coordinate axis while preserving original input element identities.
    return value.select(axis, parameters[0]), axis


def select_slice(value, axis, parameters):
    # Apply normalized forward or reversed slices without PyTorch's negative-step restriction.
    return value.index_select(axis, torch.tensor(tuple(range(*parameters)), dtype=torch.long)), axis+1


def select_newaxis(value, axis, parameters):
    # Insert a singleton coordinate axis into the static input view.
    return value.unsqueeze(axis), axis+1


@beartype
@dataclass(frozen=True)
class InputPredicate:
    # Preserve the exact boundary test for a box assertion absorbed into computational input bounds.
    name: str
    indices: torch.Tensor
    values: tuple[Fraction, ...]
    relation: str
    limits: dict = field(default_factory=dict, compare=False)

    enclosures: EnclosureCache | None = field(default=None, compare=False)

    def working(self, reference):
        # Reuse indexed outward endpoints for the requested execution dtype and device.
        key = (reference.dtype, reference.device)
        version = self.indices._version
        cached = self.limits.get(key)
        if cached is None:
            convert = enclose if self.enclosures is None else self.enclosures.enclose
            endpoints = tuple(convert(value, dtype=str(key[0]).removeprefix('torch.')) for value in self.values)
            floor = reference.new_tensor([value.lower for value in endpoints])
            ceiling = reference.new_tensor([value.upper for value in endpoints])
        else:
            _, floor, ceiling = cached[1]
        if cached is None or cached[0] != version:
            self.limits[key] = (version, (self.indices.flatten().to(reference.device), floor, ceiling))
        return self.limits[key][1]

    def possible(self, inputs):
        # Test whether the outer input box intersects this exact strict or non-strict boundary.
        interval = inputs[self.name]
        indices, floor, ceiling = self.working(interval.lower)
        lower = interval.lower.unsqueeze(-1).flatten(1)[:, indices]
        upper = interval.upper.unsqueeze(-1).flatten(1)[:, indices]
        tests = {'<': lower < ceiling, '<=': lower <= floor, '>': upper > floor,
                 '>=': upper >= ceiling, '=': (lower <= floor) & (upper >= ceiling)}
        return tests[self.relation].all(1)

    def check(self, assignment):
        # Validate the original exact comparison on the proposed floating-point witness.
        point = assignment[self.name].detach().cpu().flatten()[self.indices.flatten()]
        compare = {'<': operator.lt, '<=': operator.le, '>': operator.gt, '>=': operator.ge, '=': operator.eq}[self.relation]
        return all(compare(Fraction(float(value)), limit) for value, limit in zip(point, self.values, strict=True))


@beartype
def predicate(expression, memo=None):
    # Reuse exact predicate recognition across conjunctive cases of one specification.
    cached = None if memo is None else memo.predicates.get((expression,))
    if cached is not None:
        return cached[1]
    result = __predicate(expression)
    return result if memo is None else memo.predicates.put((expression,), result)


@beartype
def __predicate(expression):
    # Recognize only direct comparisons between a static input view and an exact constant tensor.
    if expression.operator not in ('<', '<=', '>', '>=', '='):
        return None
    left, right = expression.operands
    for variable, value, reverse in ((left, right, False), (right, left, True)):
        target = view(variable)
        if target is None or value.operator not in ('constant', 'tensor_constant'):
            continue
        shape = torch.broadcast_shapes(variable.shape, value.shape)
        indices = target[1].expand(shape)
        elements = tuple(item.value for item in constant_elements(value))
        positions = torch.arange(len(elements)).reshape(value.shape).expand(shape).flatten().tolist()
        values = tuple(elements[position] for position in positions)
        relation = expression.operator
        if reverse:
            relation = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '=': '='}[relation]
        return InputPredicate(target[0], indices, values, relation)
    return None
