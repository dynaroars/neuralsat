from dataclasses import dataclass, replace
from beartype import beartype
import torch
from ...operators.affine import Affine
from ...operators.shape.indexing import Slice
from ...operators.shape.reshape import Reshape
from ...operators.arithmetic.multiply import Multiply
from ...operators.arithmetic.add import Add
from ...representation.graph.structure import Graph, Node
from ...representation.wedges.state import dense


@beartype
@dataclass(frozen=True)
class Expression:
    # Describe a small polynomial in hidden coordinates for certified affine consequence mining.
    variables: tuple[tuple[str, int], ...]
    products: tuple[tuple[int, int], ...]


@beartype
def candidates(context, base):
    # Generate salient products, squares, and mixed quadratic expressions without changing the network.
    result = []
    for name, wedge in base.result.wedges.items():
        if name in context.objectives:
            continue
        value = context.bounds[name]
        width = (value.upper-value.lower).reshape(value.lower.shape[0], -1)
        scores = (dense(wedge).unsqueeze(-1).flatten(2).abs()*width[:, None]).sum((0, 1))
        count = min(3, scores.numel())
        selected, order = scores.topk(count)
        variables = tuple((name, index) for index in order.tolist())
        result.append((float(selected[0]), Expression(variables[:1], ((0, 0),))))
        if count > 1:
            result.append((float(selected[:2].sum()), Expression(variables[:2], ((0, 1),))))
        if count > 2:
            result.append((float(selected.sum()), Expression(variables, ((0, 1), (2, 2)))))
    return [item[1] for item in sorted(result, key=lambda item: -item[0])[:context.settings.mining_nonlinear_candidates]]


@beartype
def append(context, expression):
    # Append ordinary affine selections and product operators to certify a hidden polynomial.
    nodes, values = list(context.graph.nodes), dict(context.bounds)
    prefix = '__mining'
    while any(name.startswith(prefix) for name in values):
        prefix += '_'
    selected = []
    for index, (parent, coordinate) in enumerate(expression.variables):
        name = f'{prefix}/coordinate/{index}'
        selection = torch.nn.Sequential(Reshape((-1,)), Slice((coordinate,)))
        operator = Affine(selection, selection)
        nodes.append(Node(name, operator, (parent,)))
        values[name] = operator.interval(values[parent])
        selected.append(name)
    products = []
    for index, (left, right) in enumerate(expression.products):
        name = f'{prefix}/product/{index}'
        operator = Multiply()
        parents = (selected[left], selected[right])
        nodes.append(Node(name, operator, parents))
        values[name] = operator.interval(*(values[parent] for parent in parents))
        products.append(name)
    output = products[0]
    for index, name in enumerate(products[1:]):
        parents, output = (output, name), f'{prefix}/sum/{index}'
        operator = Add()
        nodes.append(Node(output, operator, parents))
        values[output] = operator.interval(*(values[parent] for parent in parents))
    return replace(context, graph=Graph(context.graph.inputs, tuple(nodes)), bounds=values), output
