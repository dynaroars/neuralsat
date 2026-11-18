from beartype import beartype
import torch


@beartype
def step(problem, parameters, optimizer, budget):
    # Backtrack each multiplier family independently and retain only improving updates per objective.
    original = [value.detach().clone() for value in parameters]
    optimizer.step()
    problem.state.project(problem.settings)
    proposed = [value.detach().clone() for value in parameters]
    with torch.no_grad():
        for value, initial in zip(parameters, original, strict=True):
            value.copy_(initial)
        current = problem.certificate()[0]
        positions = {id(value): index for index, value in enumerate(parameters)}
        state = problem.state
        groups = [[state.source, state.destination], state.equality, state.difference,
                  state.linear, [state.inputs], state.logits, state.extra, [state.slack]]
        for group in groups:
            pending = torch.ones_like(current, dtype=torch.bool)
            rate = torch.ones_like(current)
            for _ in range(problem.settings.quadratic_backtracks):
                if budget.expired or not bool(pending.any()):
                    break
                for value in group:
                    index = positions[id(value)]
                    shape = (-1, *((1,)*(value.ndim-1)))
                    trial = original[index]+rate.reshape(shape)*(proposed[index]-original[index])
                    value.copy_(torch.where(pending.reshape(shape), trial, value))
                candidate = problem.certificate()[0]
                accepted = pending & torch.isfinite(candidate) & (candidate < current)
                current = torch.where(accepted, candidate, current)
                pending &= ~accepted
                rate *= problem.settings.quadratic_backtrack_factor
            for value in group:
                shape = (-1, *((1,)*(value.ndim-1)))
                value.copy_(torch.where(pending.reshape(shape), original[positions[id(value)]], value))
