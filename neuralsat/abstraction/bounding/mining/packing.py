from beartype import beartype
from ...constraints.hidden.sparse import allocate


@beartype
def pack(records, objective, root_count, prototype):
    # Transfer each changed root clause bank once instead of issuing per-literal GPU assignments.
    groups = [records.get((root, objective), ()) for root in range(root_count)]
    capacity = max(map(len, groups))
    width = max(1, max((len(literals) for entries in groups for entry in entries if entry is not None for literals, _ in (entry,)), default=0))
    host = prototype.new_empty(root_count, prototype.shape[1], device='cpu')
    data = allocate(host, capacity, width)
    for root, entries in enumerate(groups):
        for slot, entry in enumerate(entries):
            if entry is None:
                continue
            literals, certificate = entry
            for column, (node, coordinate, sign) in enumerate(literals):
                data['node'][root, :, slot, column] = node
                data['coordinate'][root, :, slot, column] = coordinate
                data['coefficient'][root, :, slot, column] = sign
            data['rhs'][root, :, slot] = sum(sign > 0 for _, _, sign in literals)-1
            data['active'][root, :, slot] = True
            data['certificate'][root, :, slot] = certificate
    return {name: value.to(device=prototype.device) for name, value in data.items()}
