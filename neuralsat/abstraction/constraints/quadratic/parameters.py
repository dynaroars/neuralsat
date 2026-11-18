from beartype import beartype
import torch
from ...bounding.problems.simplex import project


@beartype
class Parameters:
    # Retain free equality multipliers and nonnegative inequality multipliers separately for each objective.
    def __init__(self, geometry, objective, reference, seed, settings):
        # Seed the full quadratic problem from the already computed difference-sector certificate.
        self.source = objective.source_start.detach().clone().requires_grad_()
        self.destination = objective.destination_start.detach().clone().requires_grad_()
        count = self.source.shape[0]
        widths = [value.numel() for value in geometry.radius]
        self.equality = [reference.new_zeros(count, 2, width, requires_grad=True) for width in widths[1:]]
        self.difference = [reference.new_zeros(count, width, requires_grad=True) for width in widths[1:]]
        self.linear = [reference.new_zeros(count, 3, 2, width, requires_grad=True) for width in widths[1:]]
        self.inputs = reference.new_zeros(count, 4, widths[0], requires_grad=True)
        self.logits = [reference.new_zeros(count, 2*width, requires_grad=True) for width in widths]
        self.extra = [reference.new_zeros(count, 2*width, requires_grad=True) for width in widths]
        self.slack = reference.new_zeros(count, len(widths), requires_grad=True)
        with torch.no_grad():
            self.slack[:, 0] = settings.quadratic_root_slack
            if seed is not None:
                denominator = seed.upper.clamp(min=settings.quadratic_reference_floor)*reference
                for parameter, multiplier, distance in zip(self.difference, seed.multipliers, geometry.distance[1:], strict=True):
                    parameter.copy_(multiplier*distance.square()/denominator[:, None])
                delta = seed.input_weights*seed.upper[:, None]/(2*reference[:, None])
                common = torch.full_like(delta, settings.quadratic_pivot_floor)
                self.logits[0].copy_(torch.cat((common, delta), -1).clamp(min=settings.sector_scale_floor).log())

    def tensors(self):
        # Expose trainable tensors in a stable order for optimization and per-objective retention.
        return [self.source, self.destination, *self.equality, *self.difference, *self.linear,
                self.inputs, *self.logits, *self.extra, self.slack]

    def project(self, settings):
        # Leave equality multipliers free while projecting every inequality multiplier to nonnegative values.
        with torch.no_grad():
            project(self.source)
            for value in [self.destination, *self.difference, *self.linear, self.inputs, *self.extra]:
                value.clamp_(min=0)
            for value in self.logits:
                value.clamp_(-settings.sector_logit_limit, settings.sector_logit_limit)
            self.slack.clamp_(-settings.sector_slack_limit, settings.sector_slack_limit)

    def distributions(self, settings):
        # Normalize box-multiplier weights while preserving a positive contribution for every coordinate.
        floor = settings.sector_simplex_floor
        return [value.softmax(-1)*(1-floor)+floor/value.shape[-1] for value in self.logits]
