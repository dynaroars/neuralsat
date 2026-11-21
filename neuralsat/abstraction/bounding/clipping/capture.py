from functools import singledispatch
from beartype import beartype
import torch
from ...constraints.domains.box import BoxDomain
from ..intervals.bounds import Bounds


@singledispatch
def independent(domain):
    # Decline publication for domains whose support includes non-box restrictions.
    return False


@independent.register(BoxDomain)
def __box(domain):
    # Admit only the exact independent-box implementation rather than stronger subclasses.
    return type(domain) is BoxDomain


@beartype
def begin(graph, inputs, cache, settings, constraints, domain):
    # Authorize publication only from fresh unconstrained refinement of original root boxes.
    bank = cache.resources.get('clipping_planes')
    if bank is None or bank.graph is not graph or settings.clipping == 'disabled':
        return None
    if constraints or settings.mining_intermediate or settings.intermediate_iterations or settings.refine_children:
        return None
    if not independent(BoxDomain() if domain is None else domain):
        return None
    forbidden = ('lower', 'upper', 'refined', 'clip_cover', 'mining', 'optimized', 'slope', 'beta')
    if any(key[0] in forbidden for key in cache.tensors):
        return None
    signs = cache.tensors.get(('split', 'sign'))
    if signs is not None and bool((signs != 0).any()):
        return None
    roots = cache.tensors.get(('root_id',))
    if roots is None or set(inputs) != set(bank.inputs):
        return None
    if roots.dtype != torch.long or roots.ndim != 1 or bool(((roots < 0) | (roots >= bank.aliases.numel())).any()):
        return None
    if any(root in bank.captured for root in bank.aliases[roots].tolist()):
        return None
    for name, value in inputs.items():
        original = bank.inputs[name]
        if value.lower.dtype != original.lower.dtype or value.lower.device != original.lower.device:
            return None
        if not torch.equal(value.lower, original.lower.index_select(0, roots)) or not torch.equal(value.upper, original.upper.index_select(0, roots)):
            return None
    return RootCapture(bank, roots, settings)


@beartype
class RootCapture:
    # Publish affine rows and refined intervals only within one authorized root refinement call.
    def __init__(self, bank, roots, settings):
        # Retain original row identities separately from optional shared-computation rows.
        self.bank, self.roots, self.settings = bank, roots.detach().clone(), settings
        self.shared = False

    def publish(self, name, positions, result):
        # Save the paired affine coefficients already produced by the initial CROWN pass.
        roots = self.roots[:1] if self.shared else self.roots
        self.bank.publish(name, roots, positions, result, self.settings)

    def finish(self, values):
        # Snapshot unconditional recursive bounds for future lazy planes without sharing mutable cache tensors.
        representatives = {}
        for row, canonical in enumerate(self.bank.aliases[self.roots].tolist()):
            representatives.setdefault(canonical, row)
        canonical = torch.tensor(list(representatives), device=self.roots.device, dtype=torch.long)
        source = torch.tensor(list(representatives.values()), device=self.roots.device, dtype=torch.long)
        for name, value in values.items():
            previous = self.bank.values[name]
            lower, upper = previous.lower.clone(), previous.upper.clone()
            lower.index_copy_(0, self.roots, value.lower.detach())
            upper.index_copy_(0, self.roots, value.upper.detach())
            lower.index_copy_(0, canonical, value.lower.detach().index_select(0, source))
            upper.index_copy_(0, canonical, value.upper.detach().index_select(0, source))
            self.bank.values[name] = Bounds.from_validated(lower, upper)
        self.bank.captured.update(representatives)
