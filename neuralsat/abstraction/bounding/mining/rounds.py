from beartype import beartype


@beartype
def eligible(pool, identities, selected, lookup, seen=()):
    # Keep proposed proof rows whose original root still has inference rounds available.
    return [row for row in selected.nonzero().flatten().tolist()
            if identities[row] in lookup
            and (identities[row] in seen or pool.root_rounds.get(identities[row], 0) < pool.settings.conflict_iterations)]


@beartype
def attempted(pool, identities, seen):
    # Charge each original root once per inference call immediately before its first proof bound.
    roots = set(identities)
    if roots and not seen:
        pool.round += 1
    for identity in roots-seen:
        pool.root_rounds[identity] = pool.root_rounds.get(identity, 0)+1
    seen.update(roots)
