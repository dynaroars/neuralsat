from beartype import beartype
import torch


@beartype
class PhaseRelation:
    # Encode an exact selected activation piece as two ordinary affine inequalities.
    def __init__(self, parent, output, identifier, tensors, negative):
        # Bind each equality row to the history slot that proves its selected affine phase.
        self.name = '__activation_phase/'+output
        self.nodes = (parent, output)
        self.shape = negative.shape[1:]
        sign, point = tensors['sign'], tensors['point']
        self.active = (tensors['node'] == identifier) & (((sign > 0) & (point <= 0)) | ((sign < 0) & (point >= 0)))
        self.coordinate = torch.where(self.active, tensors['coordinate'], 0)
        slope = negative.reshape(negative.shape[0], -1).gather(1, self.coordinate)
        self.slope = torch.where(sign < 0, torch.ones_like(slope), slope)
        slots = torch.arange(sign.shape[1], device=sign.device).expand_as(sign)
        slots = torch.where(self.active, slots, -1)
        self.history_slots = slots.repeat_interleave(2, dim=1)
        self.rhs = point.new_zeros(sign.shape[0], 2*sign.shape[1])

    def terms(self, multiplier):
        # Scatter signed equality multipliers onto preactivation and postactivation coordinates.
        weights = (multiplier[:, :, 0::2]-multiplier[:, :, 1::2])*self.active[:, None]
        coordinates = self.coordinate[:, None].expand(-1, multiplier.shape[1], -1)
        output = weights.new_zeros(*weights.shape[:2], self.shape.numel()).scatter_add_(2, coordinates, weights)
        parent = weights.new_zeros(*weights.shape[:2], self.shape.numel()).scatter_add_(2, coordinates, -weights*self.slope[:, None])
        return {self.nodes[0]: parent.reshape(*weights.shape[:2], *self.shape),
                self.nodes[1]: output.reshape(*weights.shape[:2], *self.shape)}, multiplier.new_zeros(multiplier.shape[:2])
