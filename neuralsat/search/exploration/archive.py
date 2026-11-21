from beartype import beartype
import torch
from ..domains.storage import DomainStorage


@beartype
class Archive:
    # Preserve immutable domain snapshots and every complete alternative partition outside the work frontier.
    def __init__(self, root, settings, task):
        # Assign the original root an archive identity and retain its unconditional fallback snapshot.
        root.tensors['exploration_node',] = torch.zeros(len(root), device=root.tensors['bound',].device, dtype=torch.long)
        self.storage = DomainStorage(root, settings)
        self.task = task
        self.rows, self.bounds = [0], task.priority(root.tensors['bound',]).detach().cpu().tolist()
        self.closed = [task.empty_closed().detach().cpu()]
        self.terminal, self.ready, self.pairs = [False], [True], [[]]

    def closed_priority(self, node):
        # Compare archived covering bounds using the same direction as ordinary domain scheduling.
        return float(self.task.priority(self.closed[node].reshape(1, -1))[0])

    def add(self, parents, alternatives):
        # Record both children together before any heuristic selection can discard either sibling.
        children = alternatives.children
        if not len(children):
            return
        first = len(self.rows)
        count = len(children)
        children.tensors['exploration_node',] = torch.arange(first, first+count, device=children.tensors['bound',].device)
        start = len(self.storage)
        self.storage.append(children)
        self.rows.extend(range(start, start+count))
        self.bounds.extend(self.task.priority(children.tensors['bound',]).detach().cpu().tolist())
        empty = self.task.empty_closed().detach().cpu()
        self.closed.extend([empty]*count)
        self.terminal.extend([False]*count)
        self.ready.extend([False]*count)
        self.pairs.extend([] for _ in range(count))
        identities = parents.tensors['exploration_node',].detach().cpu()
        parent = alternatives.parent_index.detach().cpu()
        pair = alternatives.pair_id.detach().cpu()
        for identity in pair.unique().tolist():
            rows = (pair == identity).nonzero().flatten()
            if rows.numel() != 2 or parent[rows[0]] != parent[rows[1]]:
                raise ValueError('Exploration alternatives must contain complete sibling pairs.')
            owner = int(identities[parent[rows[0]]])
            self.pairs[owner].append((first+int(rows[0]), first+int(rows[1])))

    def record(self, batch, closed, survivors=None, evaluated=False):
        # Append updated certificates without overwriting snapshots belonging to another alternative.
        if not len(batch):
            return
        start = len(self.storage)
        self.storage.append(batch)
        identities = batch.tensors['exploration_node',].detach().cpu().tolist()
        bounds = self.task.priority(batch.tensors['bound',]).detach().cpu().tolist()
        closed = closed.detach().cpu()
        remaining = None if survivors is None else set(survivors.tensors['exploration_node',].detach().cpu().tolist())
        for offset, (node, lower) in enumerate(zip(identities, bounds, strict=True)):
            self.rows[node], self.bounds[node] = start+offset, lower
            self.closed[node] = self.task.merge_closed(self.closed[node], closed)
            terminal = remaining is not None and node not in remaining
            self.terminal[node] |= terminal
            self.ready[node] |= evaluated or terminal
