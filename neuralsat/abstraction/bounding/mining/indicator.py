from itertools import combinations, product
from beartype import beartype
import torch
from .cases import certify
from .bank import constraint, emit, pack
from .context import CertifiedScore


@beartype
def measured(context, base, kind, data):
    # Keep only cuts whose certificate-aware whole-domain bounds beat the plain bound.
    cut = constraint(context, kind, data)
    result = context.bound(extra=(cut,), warm=base.state, score=CertifiedScore(context.score, (cut,)))
    gain = result.lower-base.lower
    active = torch.isfinite(gain) & (gain > context.settings.mining_tolerance)
    data['active'] &= active[..., None]
    return data, torch.where(active, gain, -torch.inf)


@beartype
def mine(context, base, candidates):
    # Certify singleton and pair conflicts, refine near misses, and retain measured useful clauses.
    records, stubborn = [], []
    count = min(context.settings.mining_singles, candidates.score.shape[1])
    cases = [((rank, sign),) for rank in range(count) for sign in (1, -1)]
    pairs = list(combinations(range(count), 2))[:context.settings.mining_pairs]
    cases.extend(tuple(zip(pair, signs, strict=True)) for pair in pairs for signs in product((1, -1), repeat=2))
    safe_singles = {}
    for case in cases:
        if context.expired:
            break
        literals = tuple(candidates.literal(rank, sign) for rank, sign in case)
        eligible = torch.ones_like(base.lower, dtype=torch.bool)
        for rank, sign in case:
            eligible &= torch.isfinite(candidates.score[:, rank, None])
            if len(case) > 1:
                eligible &= ~safe_singles.get((rank, sign), torch.zeros_like(eligible))
        if not bool(eligible.any()):
            continue
        certificate, empty = certify(context, candidates, literals, 0)
        sufficient = (certificate > base.lower+context.settings.mining_tolerance) | empty[:, None]
        if bool((eligible & ~sufficient).any()) and not context.expired:
            refined, empty = certify(context, candidates, literals, context.settings.mining_case_iterations)
            certificate = torch.maximum(certificate, refined)
        admitted = eligible & (certificate > base.lower+context.settings.mining_tolerance)
        if len(case) == 1:
            safe_singles[case[0]] = admitted
        if bool((eligible & ~admitted).any()):
            stubborn.append((case, eligible & ~admitted))
        if bool(admitted.any()) and not context.expired:
            records.append(measured(context, base, 'indicator', emit(context, candidates, literals, certificate, admitted)))
    for case, eligible in stubborn[:context.settings.mining_refine_cases]:
        for rank in range(min(context.settings.mining_refine_candidates, candidates.score.shape[1])):
            if rank in {item[0] for item in case} or context.expired:
                continue
            literals = tuple(candidates.literal(index, sign) for index, sign in case)
            children = []
            for sign in (1, -1):
                certificate, _ = certify(context, candidates, literals+(candidates.literal(rank, sign),),
                                         context.settings.mining_case_iterations)
                children.append(certificate)
            certificate = torch.minimum(*children)
            admitted = eligible & torch.isfinite(candidates.score[:, rank, None]) & (certificate > base.lower+context.settings.mining_tolerance)
            if bool(admitted.any()) and not context.expired:
                records.append(measured(context, base, 'indicator', emit(context, candidates, literals, certificate, admitted)))
                eligible &= ~admitted
            if not bool(eligible.any()):
                break
    return pack(records, base.lower, context.settings.mining_max_cuts)
