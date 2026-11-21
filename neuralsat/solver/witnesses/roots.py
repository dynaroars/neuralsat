from beartype import beartype
import torch


@beartype
class RootBoxes:
    # Match original input boxes by exact endpoint bits and original specification identity.
    def __init__(self, batch, capacity):
        # Bound immutable root snapshots by their endpoint and identity storage cost.
        if not len(batch):
            self.count, self.cases, self.inputs = 0, None, {}
            return
        inputs = batch.inputs
        case = batch.tensors.get(('cache', 'case_id'))
        row_bytes = 1+(0 if case is None else case[0].numel()*case.element_size())
        row_bytes += sum(2*value.lower[0].numel()*value.lower.element_size() for value in inputs.values())
        self.count = min(len(batch), capacity//row_bytes)
        self.cases = None if case is None else case[:self.count].detach().clone()
        self.inputs = {name: (value.lower.shape[1:], value.lower.dtype, value.lower.device,
                              self.__bits(value.lower[:self.count]).clone(), self.__bits(value.upper[:self.count]).clone())
                       for name, value in inputs.items()} if self.count else {}

    def match(self, inputs, identities, case=None):
        # Reject changed boxes or identities without converting endpoint tensors to host keys.
        valid = (identities >= 0) & (identities < self.count)
        if not self.count or set(inputs) != set(self.inputs):
            return torch.zeros_like(valid)
        selected = identities.clamp(0, self.count-1)
        if (case is None) != (self.cases is None):
            return torch.zeros_like(valid)
        if case is not None:
            if case.shape[1:] != self.cases.shape[1:] or case.dtype != self.cases.dtype or case.device != self.cases.device:
                return torch.zeros_like(valid)
            valid &= (case == self.cases[selected]).reshape(identities.numel(), -1).all(1)
        for name, value in inputs.items():
            shape, dtype, device, lower, upper = self.inputs[name]
            if value.lower.shape[1:] != shape or value.lower.dtype != dtype or value.lower.device != device:
                return torch.zeros_like(valid)
            valid &= (self.__bits(value.lower) == lower[selected]).all(1)
            valid &= (self.__bits(value.upper) == upper[selected]).all(1)
        return valid

    @staticmethod
    @beartype
    def __bits(value):
        # Preserve signed zero and every representable endpoint bit in a rowwise byte view.
        return value.detach().contiguous().view(torch.uint8).reshape(value.shape[0], -1)
