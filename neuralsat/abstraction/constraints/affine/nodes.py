from beartype import beartype
import torch


@beartype
class NodeConstraint:
    # Represent an elementwise node inequality without allocating dense identity coefficients.
    def __init__(self, name: str, node: str, prototype: torch.Tensor, *, sign: int,
                 scope: torch.Tensor | None = None):
        # Store an oriented elementwise inequality and its optional per-objective scope.
        if sign not in (-1, 1):
            raise ValueError('A node inequality sign must be -1 or 1.')
        self.name, self.node, self.sign, self.scope = name, node, sign, scope
        self.shape = tuple(prototype.shape[1:])
        self.rhs = prototype.new_zeros(prototype.shape[0], prototype[0].numel())

    @property
    def nodes(self) -> tuple[str, ...]:
        # Return the graph node names referenced by this inequality.
        return (self.node,)

    def terms(self, multiplier: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        # Turn sign * node <= 0 into affine terms without constructing an identity matrix.
        weights = multiplier
        if self.scope is not None:
            if multiplier.shape[1:] != self.scope.shape:
                raise ValueError('Constraint scope must match objective and constraint rows.')
            # Restrict each objective to the constraint rows belonging to its scope.
            weights = weights * self.scope[None]
        terms = self.sign * weights.reshape(*weights.shape[:2], *self.shape)
        return {self.node: terms}, multiplier.new_zeros(multiplier.shape[:2])

    def repeat(self, batch: int):
        # Rebuild the node-inequality prototype for a new subproblem batch size.
        prototype = self.rhs.new_zeros(batch, *self.shape)
        return NodeConstraint(self.name, self.node, prototype, sign=self.sign, scope=self.scope)
