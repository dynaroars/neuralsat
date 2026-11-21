from beartype import beartype
import torch
from .packing import pack
from .candidates import phase_parent
from .admission import Admission
from .dominance import comparisons
from .observation import collect, candidates


@beartype
class ConflictPool:
    # Share certified closed-branch clauses only among descendants of the same root domain.
    def __init__(self, graph, inputs, settings):
        # Retain root identities and a bounded append-only pool with stable beta slots.
        self.graph, self.settings, self.inputs = graph, settings, inputs
        self.dominates = comparisons.resolve(settings.conflict_subsumption)
        self.enabled = settings.hidden_mining != 'disabled'
        self.records = {}
        self.banks = {}
        self.admissions = {}
        self.bank_generations = {}
        self.bank_slot_generations = {}
        self.root = None
        self.round = 0
        self.root_rounds = {}
        self.names = tuple(dict.fromkeys(name for node in graph.nodes for name in node.operator.branch_inputs(node.parents)))
        self.phases = {}
        for index, node in enumerate(graph.nodes):
            parent = phase_parent(node.operator, node.parents)
            if parent is not None:
                self.phases.setdefault(parent, index)

    def apply(self, batch, cache):
        # Broadcast root-scoped learned clauses while preserving inherited multiplier slot identities.
        if not self.enabled or not self.records:
            return
        identities = batch.tensors['objective',]
        objectives = {key[1] for key in cache.tensors if key[0] == 'certified'}
        for objective in objectives:
            prototype = cache.tensors['certified', objective]
            if not any(key[1] == objective and entries for key, entries in self.records.items()):
                continue
            if objective not in self.banks:
                count = next(iter(self.inputs.values())).lower.shape[0]
                self.banks[objective] = pack(self.records, objective, count, prototype)
                self.bank_generations[objective] = torch.tensor(
                    [self.admissions[root, objective].generation if (root, objective) in self.admissions else 0
                     for root in range(count)], device=prototype.device, dtype=torch.long)[:, None]
                capacity = self.banks[objective]['active'].shape[-1]
                self.bank_slot_generations[objective] = torch.tensor(
                    [[self.admissions[root, objective].slot_generations.get(slot, 0)
                      if (root, objective) in self.admissions else 0 for slot in range(capacity)]
                     for root in range(count)], device=prototype.device, dtype=torch.long)
            generation = self.bank_generations[objective].index_select(0, identities)
            key = ('mining', objective, 'search_generation')
            previous = cache.tensors.get(key, torch.zeros_like(generation))
            beta_key = ('beta', objective, '__hidden_indicator@search')
            if beta_key in cache.tensors:
                beta = cache.tensors[beta_key]
                stamps = self.bank_slot_generations[objective].index_select(0, identities)
                active = self.banks[objective]['active'].index_select(0, identities)
                width = min(beta.shape[-1], stamps.shape[1])
                preserved = (stamps[:, :width] <= previous)[:, None] & active[:, :, :width]
                restored = torch.zeros_like(beta)
                restored[:, :, :width] = torch.where(preserved, beta[:, :, :width], 0.)
                cache.tensors[beta_key] = restored
            cache.tensors[key] = generation
            for field, value in self.banks[objective].items():
                cache.tensors['mining', objective, 'indicator@search/'+field] = value.index_select(0, identities)

    def observe(self, batch, selected):
        # Learn complete phase histories without dropping input restrictions or unrecorded split conditions.
        observations = collect(self, batch, selected)
        if observations is None:
            return
        self.__admit(candidates(observations))

    def observe_empty(self, batch):
        # Publish only explicitly rebuilt empty original-root regions as unconditional phase exclusions.
        selected = torch.ones(len(batch), device=batch.tensors['bound',].device, dtype=torch.bool)
        observations = collect(self, batch, selected)
        if observations is not None:
            self.__admit(candidates(observations, region_empty=True))

    def __admit(self, gathered):
        # Apply shared duplicate and subsumption handling to validated region certificates.
        for (identity, objective, literals), certificate in sorted(gathered.items(), key=lambda item: len(item[0][2])):
            key = (identity, objective)
            if key not in self.admissions:
                self.admissions[key] = Admission(self.records.setdefault(key, []), self.settings.conflict_max_cuts, self.dominates)
            if self.admissions[key].add(literals, certificate):
                self.banks.pop(objective, None)

    def release(self, batch):
        # Keep shared search clauses in their root pool instead of duplicating them in every queued domain.
        batch.tensors = {key: value for key, value in batch.tensors.items()
                         if not (key[:2] == ('cache', 'mining') and key[3].startswith('indicator@search/'))}

    def infer(self, problem, batch, selected, lower, previous, budget, supplied_cache=None, full=None):
        # Dispatch optional batched history strengthening without changing ordinary search scheduling.
        from .inference import policies
        policies.resolve(self.settings.hidden_mining)(self, problem, batch, selected, lower, previous, budget, supplied_cache=supplied_cache, full=full)

