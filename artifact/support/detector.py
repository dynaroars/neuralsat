import torch


class TwoCandidateDetector(torch.nn.Module):
    # Expose raw offsets and scores with a safe winner and a potentially selected violating candidate.
    def __init__(self):
        # Set affine outputs so the violating candidate becomes a tied winner at input one half.
        super().__init__()
        self.output = torch.nn.Linear(1, 10)
        with torch.no_grad():
            self.output.weight.zero_()
            self.output.bias.zero_()
            self.output.weight[0, 0] = .1
            self.output.bias[4] = .75
            self.output.bias[8] = 1
            self.output.weight[8, 0] = -1
            self.output.weight[9, 0] = 1

    def forward(self, value):
        # Return the raw offset tensor and candidate scores through separate network ports.
        output = self.output(value)
        return output[:, :8].reshape(-1, 2, 4), output[:, 8:]
