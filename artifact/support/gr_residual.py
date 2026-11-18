import torch


class ResidualClassifier(torch.nn.Module):
    # Provide a small residual classifier that exercises graph branches and joins.
    def __init__(self):
        # Construct the residual branches and output layer used to test generic GR execution.
        super().__init__()
        self.first = torch.nn.Linear(2, 2, bias=False)
        self.second = torch.nn.Linear(2, 2, bias=False)
        self.relu1 = torch.nn.ReLU()
        self.relu2 = torch.nn.ReLU()
        self.output = torch.nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            self.first.weight.copy_(torch.eye(2))
            self.second.weight.copy_(torch.tensor([[1., -0.2], [0.1, 1.]]))
            self.output.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [0., 0.]]))

    def forward(self, value):
        # Evaluate the concrete test model on its supplied input tensors.
        hidden = self.relu1(self.first(value))
        return self.output(self.relu2(self.second(hidden) + hidden))
