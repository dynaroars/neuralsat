from beartype import beartype
import torch
from ..intervals.support import center_radius
from .bank import ConstraintBank, CapacityError
from .forms import AffineForm, linear
from .mapping import backward, identity
from .registry import is_affine, contribute
from ....common.discovery import discover


@beartype
class LiftedGraph:
    # Eliminate exact affine nodes and retain normalized variables for inputs and nonlinear graph outputs.
    def __init__(self, graph, values, settings):
        # Check coordinate and map memory limits before constructing the lifted graph representation.
        discover(__package__)
        self.graph, self.values, self.settings = graph, values, settings
        self.names = (*graph.inputs, *(node.name for node in graph.nodes if not is_affine(node.operator)))
        self.width = sum(values[name].lower[0].numel() for name in self.names)
        prototype = next(iter(values.values())).lower
        dtype = getattr(torch, settings.sector_dtype)
        itemsize = torch.empty((), dtype=dtype).element_size()
        size = sum(values[name].lower[0].numel() for name in (*graph.inputs, *(node.name for node in graph.nodes)))
        if self.width > settings.joint_max_variables or prototype.shape[0]*size*self.width*itemsize*settings.joint_working_factor > settings.joint_max_bytes:
            raise CapacityError('The lifted graph exceeds its configured joint coordinate or memory budget.')
        largest = max(values[node.name].lower[0].numel() for node in graph.nodes) if graph.nodes else self.width
        if prototype.shape[0]*largest*largest*itemsize*settings.joint_working_factor > settings.joint_max_bytes:
            raise CapacityError('Joint coordinate envelope rows exceed their configured memory budget.')
        self.forms, offset = {}, 0
        for name in self.names:
            value = values[name]
            lower, upper = value.lower.unsqueeze(-1).flatten(1).to(dtype), value.upper.unsqueeze(-1).flatten(1).to(dtype)
            center, radius = center_radius(lower, upper)
            # Cover both stored endpoints even when the midpoint rounds toward one side of the interval.
            radius = torch.maximum(center-lower, upper-center)
            radius = torch.where(radius > 0, torch.nextafter(radius, torch.full_like(radius, torch.inf)), radius)
            width = lower.shape[1]
            weight = lower.new_zeros(lower.shape[0], width, self.width)
            rows = torch.arange(width, device=lower.device)
            weight[:, rows, rows+offset] = radius
            self.forms[name] = AffineForm(weight, center)
            offset += width
        self.bank = ConstraintBank(settings, next(iter(self.forms.values())))
        for node in graph.nodes:
            if is_affine(node.operator):
                self.forms[node.name] = backward(node.operator, self, node, identity(values[node.name]))
            else:
                contribute(node.operator, self, node)
            # Refined intermediate bounds remain explicit constraints after affine elimination.
            form = self.forms[node.name]
            self.bank.add('affine', linear(form.shift(-values[node.name].lower.unsqueeze(-1).flatten(1))))
            self.bank.add('affine', linear(form.scale(-1).shift(values[node.name].upper.unsqueeze(-1).flatten(1))))

