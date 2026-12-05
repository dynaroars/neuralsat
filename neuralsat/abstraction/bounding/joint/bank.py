from beartype import beartype
from .forms import concatenate


@beartype
class ConstraintBank:
    # Collect valid equality and nonnegative inequality polynomials from registered graph operators.
    def __init__(self, settings, prototype):
        # Keep family selection and resource accounting alongside the shared lifted-coordinate prototype.
        self.settings, self.prototype = settings, prototype
        self.equalities, self.inequalities, self.families = [], [], []
        self.rows = 0

    def add(self, family, form, *, equality=False):
        # Normalize one constraint family before adding its independently optimized multipliers.
        if family not in self.settings.joint_families:
            return
        scale = (form.left.abs().sum(-1)*form.right.abs().sum(-1)
                 +form.affine.weight.abs().sum(-1)+form.affine.bias.abs()).clamp(min=1.)
        target = self.equalities if equality else self.inequalities
        target.append(form.scale(1/scale))
        self.rows += scale.shape[1]
        self.families.append((family, equality, scale.shape[1]))
        batch, _, width = form.left.shape
        if batch*self.rows*width*form.left.element_size()*4 > self.settings.joint_max_bytes:
            raise CapacityError('Joint constraint factors exceed their configured memory budget.')

    def packed(self):
        # Preserve deterministic row ordering for parent-to-child multiplier reuse.
        return (concatenate(tuple(self.equalities), self.prototype),
                concatenate(tuple(self.inequalities), self.prototype))


class CapacityError(RuntimeError):
    # Report a configured resource limit before allocating a larger joint representation.
    pass
