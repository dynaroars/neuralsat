from dataclasses import dataclass
from beartype import beartype
import torch
from .scope import original_boxes, phase_histories


@beartype
@dataclass(frozen=True)
class Observations:
    # Retain aligned host histories and certificates for exactly root-scoped selected domains.
    identities: torch.Tensor
    histories: torch.Tensor
    certificates: dict


@beartype
def collect(pool, batch, selected):
    # Filter scopes and phase decisions on device before transferring each aligned column once.
    cache = batch.cache
    if not pool.enabled or not len(batch) or ('split', 'node') not in cache.tensors:
        return None
    identities = batch.tensors['objective',]
    sign, node, point, coordinate = (cache.tensors['split', name] for name in ('sign', 'node', 'point', 'coordinate'))
    valid, mapped = phase_histories(pool, batch)
    eligible = selected & original_boxes(pool, batch) & valid
    rows = eligible.nonzero().flatten()
    if not rows.numel():
        return None
    histories = torch.stack((mapped.index_select(0, rows), coordinate.index_select(0, rows),
                             sign.index_select(0, rows).to(torch.long)), dim=-1).detach().cpu()
    roots = identities.index_select(0, rows).detach().cpu()
    certificates = {key[1]: value.index_select(0, rows).detach().cpu()
                    for key, value in cache.tensors.items()
                    if key[0] == 'certified' and key[1][0] != 'intermediate'}
    return Observations(roots, histories, certificates)


@beartype
def candidates(observations, region_empty=False):
    # Canonicalize transferred histories and combine only identical root-objective certificates.
    result = {}
    for row, identity in enumerate(observations.identities.tolist()):
        literals = tuple(sorted(set((node, coordinate, -sign) for node, coordinate, sign
                                    in observations.histories[row].tolist() if sign != 0)))
        for objective, values in observations.certificates.items():
            certificate = torch.full_like(values[row], torch.inf) if region_empty else values[row]
            if not region_empty and not bool(torch.isfinite(certificate).all()):
                continue
            key = (identity, objective, literals)
            previous = result.get(key)
            result[key] = certificate if previous is None else torch.maximum(previous, certificate)
    return result
