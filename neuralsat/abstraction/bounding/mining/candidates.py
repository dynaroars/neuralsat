from dataclasses import dataclass
from functools import singledispatch
from beartype import beartype
import torch
from ...operators.activation.relu import ReLU
from ...operators.activation.prelu import PReLU
from ...operators.batch import BatchLift
from ...representation.wedges.state import dense


@singledispatch
def phase_parent(operator, parents):
    # Exclude operators without a registered binary phase interpretation from phase mining.
    return None


@phase_parent.register(ReLU)
@phase_parent.register(PReLU)
def __activation_parent(operator, parents):
    # Identify the preactivation whose sign selects the activation's linear piece.
    return parents[0]


@phase_parent.register(BatchLift)
def __lifted_parent(operator, parents):
    # Preserve the wrapped phase interpretation while retaining model samples as neuron coordinates.
    return phase_parent(operator.operator, parents)


@beartype
@dataclass(frozen=True)
class Candidates:
    # Retain batched phase candidates in descending objective-attribution order.
    nodes: tuple
    node: torch.Tensor
    coordinate: torch.Tensor
    score: torch.Tensor

    def literal(self, rank, sign):
        # Return one aligned phase choice for every domain in the batch.
        return self.node[:, rank], self.coordinate[:, rank], sign


@beartype
def candidates(context, result):
    # Rank unstable phases by objective wedge magnitude times preactivation width.
    nodes, scores, coordinates, identities = [], [], [], []
    for node in context.graph.nodes:
        parent = phase_parent(node.operator, node.parents)
        if parent is None or node.name not in result.result.wedges:
            continue
        value = context.bounds[parent]
        wedge = dense(result.result.wedges[node.name]).abs().unsqueeze(-1).flatten(2).amax(1)
        lower, upper = value.lower.reshape(value.lower.shape[0], -1), value.upper.reshape(value.upper.shape[0], -1)
        score = torch.where((lower < 0) & (upper > 0), wedge*(upper-lower), -torch.inf)
        nodes.append(node)
        scores.append(score)
        coordinates.append(torch.arange(score.shape[1], device=score.device).expand_as(score))
        identities.append(torch.full_like(score, len(nodes)-1, dtype=torch.long))
    if not scores:
        return None
    score = torch.cat(scores, 1)
    count = min(context.settings.mining_singles+context.settings.mining_refine_candidates, score.shape[1])
    selected, order = score.topk(count, dim=1)
    return Candidates(tuple(nodes), torch.cat(identities, 1).gather(1, order),
                      torch.cat(coordinates, 1).gather(1, order).long(), selected)
