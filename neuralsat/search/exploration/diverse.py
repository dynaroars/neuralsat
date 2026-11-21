from dataclasses import replace
from beartype import beartype
import torch
from ..domains.storage import DomainStorage
from ..policies.alternatives import alternatives
from ..policies.result import BranchResult
from . import strategies
from .archive import Archive
from .cover import restore
from .diverse_task import DiverseTask


@beartype
class DiversePolicy:
    # Offer independent single-split alternatives at each selected parent through the shared search loop.
    def __init__(self, policy, archive, settings):
        # Retain the ordinary branch policy and root versus descendant alternative counts.
        self.policy, self.archive, self.settings = policy, archive, settings
        self.first = True

    def split(self, batch, task):
        # Archive complete alternative pairs before allowing the work frontier to retain only its best rows.
        count = self.settings.exploration_root_alternatives if self.first else self.settings.exploration_alternatives
        self.first = False
        result = alternatives(self.policy, batch, task, count)
        self.archive.add(batch, result)
        branched = torch.zeros(len(batch), dtype=torch.bool, device=batch.tensors['bound',].device)
        branched[result.parent_index] = True
        return BranchResult(result.children, branched, splits=len(result.children)//2)


@strategies.register('diverse')
@beartype
def explore(task, policy, settings, budget, splits, engine):
    # Explore each root independently and resume ordinary search from complete archived alternative covers.
    original = task.root
    empty = original.select(torch.empty(0, dtype=torch.long, device=original.tensors['bound',].device))
    restored = DomainStorage(empty, settings)
    configured = replace(settings, search_batch_size=settings.exploration_batch_size)
    for index in range(len(original)):
        root = original.select(torch.tensor([index], device=original.tensors['bound',].device))
        if (getattr(task, 'assignment', None) is not None or budget.expired
                or (settings.search_splits is not None and splits >= settings.search_splits)):
            restored.append(root)
            continue
        archive = Archive(root, configured, task)
        temporary = DiverseTask(task, root, archive, configured)
        result = engine(temporary, DiversePolicy(policy, archive, settings), configured, budget, splits)
        splits = result.splits
        cover = restore(archive)
        task.closed = task.merge_closed(task.closed, cover.closed.to(task.closed))
        for start in range(0, len(cover.rows), settings.search_batch_size):
            selected = archive.storage.select(torch.tensor(cover.rows[start:start+settings.search_batch_size]))
            del selected.tensors['exploration_node',]
            restored.append(selected)
    return engine(task, policy, settings, budget, splits, storage=restored)
