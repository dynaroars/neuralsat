from beartype import beartype
import torch
from .parameters import Parameters
from .relu import constraints
from .support import support
from .descent import step


@beartype
class QuadraticProblem:
    # Bound one shared graph using standard and difference quadratic constraints with affine class conditions.
    def __init__(self, geometry, objective, lower, upper, reference, seed, settings):
        # Bind both original input boxes and initialize independent multipliers for each output objective.
        self.geometry, self.objective = geometry, objective
        self.lower, self.upper = lower, upper
        self.reference = reference.clamp(min=settings.quadratic_reference_floor)
        self.settings = settings
        self.state = Parameters(geometry, objective, self.reference, seed, settings)

    def build(self):
        # Assemble k + q*t - t*Q*t from affine objectives, ReLU equalities, and nonnegative inequalities.
        geometry, state = self.geometry, self.state
        linear, constant = self.objective.terms(state.source, state.destination, geometry, self.reference)
        diagonal, cross = [None], [None]
        for index in range(len(geometry.graph.weights)):
            a, b, current, previous, offset = constraints(geometry, index, state.equality[index],
                                                        state.difference[index], state.linear[index])
            diagonal.append(a)
            cross.append(b)
            linear[index+1] = linear[index+1]+current
            widths = [value.shape[-1] for value in linear[:index+1]]
            for position, value in enumerate(previous.split(widths, -1)):
                linear[position] = linear[position]+value
            constant = constant+offset
        # Keep both original input boxes after introducing mean and difference coordinates.
        lx, ux, ly, uy = state.inputs.unbind(1)
        left, right = lx-ux, ly-uy
        middle, radius, distance = geometry.middle[0], geometry.radius[0], geometry.distance[0]
        linear[0] = linear[0]+torch.cat(((left+right)*radius, (left-right)*distance/2), -1)
        constant = constant+(lx*(middle-self.lower[0])+ux*(self.upper[0]-middle)
                             +ly*(middle-self.lower[1])+uy*(self.upper[1]-middle)).sum(-1)
        return diagonal, cross, linear, constant

    def certificate(self):
        # Add box-curvature multipliers and analytically maximize the resulting concave quadratic.
        floor = self.settings.quadratic_slack_floor
        slacks = floor+(1-2*floor)*self.state.slack.sigmoid()
        value, gamma = support(*self.build(), self.state.distributions(self.settings), self.state.extra,
                               slacks.unbind(-1), self.settings)
        return value*self.reference, gamma

    def optimize(self, budget, target=None):
        # Optimize all multiplier families together while retaining the best finite bound per objective.
        parameters = self.state.tensors()
        optimizer = torch.optim.Adam(parameters, lr=self.settings.quadratic_learning_rate)
        best = self.certificate()[0].detach()
        saved = [value.detach().clone() for value in parameters]
        for _ in range(self.settings.quadratic_iterations):
            if budget.expired or (target is not None and bool((best.clamp(min=0) < target).all())):
                break
            optimizer.zero_grad(set_to_none=True)
            value, _ = self.certificate()
            if not torch.isfinite(value).all():
                raise ArithmeticError('The quadratic bound became nonfinite.')
            improved = value.detach() < best
            for retained, current in zip(saved, parameters, strict=True):
                mask = improved.reshape(-1, *((1,)*(current.ndim-1)))
                retained.copy_(torch.where(mask, current.detach(), retained))
            best = torch.minimum(best, value.detach())
            (value/self.reference).sum().backward()
            step(self, parameters, optimizer, budget)
        with torch.no_grad():
            final = self.certificate()[0]
            improved = final < best
            for retained, current in zip(saved, parameters, strict=True):
                mask = improved.reshape(-1, *((1,)*(current.ndim-1)))
                current.copy_(torch.where(mask, current, retained))
        return self.certificate()[0].detach()
