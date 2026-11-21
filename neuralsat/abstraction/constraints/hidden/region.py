from dataclasses import dataclass
from beartype import beartype
import torch


@beartype
@dataclass(frozen=True)
class RegionCuts:
    # Share only unconditionally certified value inequalities across intermediate objectives.
    name: str
    names: tuple
    shapes: tuple
    data: dict

    @property
    def nodes(self):
        # Expose the graph nodes used by the region-valid sparse expressions.
        return self.names

    @property
    def rhs(self):
        # Flatten original objective and cut slots into independent region inequalities.
        active = self.data['active'] & torch.isposinf(self.data['certificate'])
        return torch.where(active, self.data['rhs'], 0.).flatten(1)

    def terms(self, multiplier):
        # Broadcast valid hidden facts to any new intermediate objective without leaking conflict cuts.
        active = (self.data['active'] & torch.isposinf(self.data['certificate'])).flatten(1)
        weight = multiplier*active[:, None]
        identities = self.data['node'].flatten(1, 2)
        coordinates = self.data['coordinate'].flatten(1, 2)
        coefficients = self.data['coefficient'].flatten(1, 2)
        terms = {}
        for index, (name, shape) in enumerate(zip(self.names, self.shapes, strict=True)):
            selected = identities == index
            if not bool(selected.any()):
                continue
            values = weight[..., None]*(coefficients*selected)[:, None]
            coordinate = torch.where(selected, coordinates, 0)[:, None].expand_as(values)
            flat = values.new_zeros((*weight.shape[:2], torch.Size(shape).numel()))
            flat.scatter_add_(2, coordinate.flatten(2), values.flatten(2))
            terms[name] = flat.reshape(*weight.shape[:2], *shape)
        return terms, -(weight*self.rhs[:, None]).sum(-1)


@beartype
def from_cache(graph, values, cache):
    # Recover globally valid value facts from each objective's inherited mining metadata.
    groups = {(key[1], key[2].split('/')[0]) for key in cache.tensors
              if key[0] == 'mining' and key[2].startswith('value@')}
    names = tuple(node.name for node in graph.nodes)
    shapes = tuple(tuple(values[name].lower.shape[1:]) for name in names)
    result = []
    for objective, group in sorted(groups, key=str):
        prefix = group+'/'
        data = {key[2][len(prefix):]: value for key, value in cache.tensors.items()
                if key[:2] == ('mining', objective) and key[2].startswith(prefix)}
        if bool((data['active'] & torch.isposinf(data['certificate'])).any()):
            result.append(RegionCuts(f'__region_{objective!r}_{group}', names, shapes, data))
    return tuple(result)
