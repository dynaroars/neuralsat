from beartype import beartype
from ..lowering.engine import Lowerer
from ..domains.views import predicate as input_predicate
from ..domains.checks import combine
from ..domains.inference import leaves, couplings
from ...abstraction.representation.graph.structure import Graph
from ...abstraction.bounding.intervals.propagation import propagate
from ...abstraction.constraints.affine.nodes import NodeConstraint
from ...abstraction.bounding.problems.feasibility import FeasibilityBound


@beartype
def lower_case(specification, inputs, settings) -> FeasibilityBound:
    # Compile a conjunctive specification into graph predicates and both directions of equality constraints.
    builder = Lowerer(specification, inputs, {}, settings)
    predicates, checks = [], []
    for expression in leaves(specification.assertions):
        absorbed = input_predicate(expression)
        if absorbed is not None:
            checks.append(absorbed)
            continue
        builder.predicate(expression)
        node, relation = builder.predicates[id(expression)]
        predicates.append((node, relation))
    graph = Graph(tuple(inputs), tuple(builder.nodes))
    values = propagate(graph, inputs)
    constraints = []
    for node, relation in predicates:
        for sign in {'=': (1, -1)}.get(relation, (1,)):
            constraints.append(NodeConstraint(f'condition_{len(constraints)}', node, values[node].lower, sign=sign))
    return FeasibilityBound(graph, tuple(predicates), tuple(constraints), couplings(specification, settings), combine(checks))
