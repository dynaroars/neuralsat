from dataclasses import dataclass
from beartype import beartype
import torch
from ....abstraction.constraints.quadratic.objective import Objective


@beartype
@dataclass(frozen=True)
class GRObjective:
    # Define the multiclass affine source objectives and destination-winning constraints for shared quadratic support.
    count: int
    classes: int
    source: int
    destination: int

    def __call__(self, graph) -> Objective:
        # Subtract the selected class row from all competitors without allocating a class identity matrix.
        weights = graph.output.reshape(self.count, self.classes, -1)
        bias = graph.offset.reshape(self.count, self.classes)
        labels = torch.arange(self.classes, device=weights.device)
        source_labels, destination_labels = labels[labels != self.source], labels[labels != self.destination]
        source = weights[:, self.source, None]-weights[:, source_labels]
        destination = weights[:, self.destination, None]-weights[:, destination_labels]
        source_bias = bias[:, self.source, None]-bias[:, source_labels]
        destination_bias = bias[:, self.destination, None]-bias[:, destination_labels]
        a = (source_labels == self.destination).to(weights).expand(self.count, -1).clone()
        b = (destination_labels == self.source).to(weights).expand(self.count, -1).clone()
        return Objective(source, destination, source_bias, destination_bias, a, b)
