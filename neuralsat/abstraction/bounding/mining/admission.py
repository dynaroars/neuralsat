from heapq import heappush, heappop
from beartype import beartype
import torch
from .dominance import numeric


@beartype
class Admission:
    # Maintain bounded clause slots with indexed subsumption and generation-safe replacement.
    def __init__(self, entries, capacity, dominates=numeric):
        # Index stable slots without changing the record list shared with packing.
        self.entries, self.capacity = entries, capacity
        self.dominates = dominates
        self.lookup, self.postings, self.anchors = {}, {}, {}
        self.heap, self.revisions = [], {}
        self.generation = 0
        self.slot_generations = {}
        for slot, entry in enumerate(entries):
            if entry is not None:
                self.slot_generations[slot] = 0
                self.__index(slot)

    def add(self, literals, certificate):
        # Admit a clause and its indexed sibling resolvents without scanning the entire bank.
        pending = [(tuple(sorted(set(literals))), certificate)]
        visited, changed = set(), False
        for clause, bound in pending:
            if clause in visited:
                continue
            visited.add(clause)
            for index, literal in enumerate(clause):
                sibling = tuple(sorted((*clause[:index], (*literal[:2], -literal[2]), *clause[index+1:])))
                slot = self.lookup.get(sibling)
                if slot is not None and len(pending) <= self.capacity:
                    parent = clause[:index]+clause[index+1:]
                    pending.append((parent, torch.minimum(bound, self.entries[slot][1])))
            changed |= self.__admit(clause, bound)
        return changed

    def __admit(self, clause, certificate):
        # Prefer shorter clauses while removing supersets under the configured certificate comparison.
        previous = self.lookup.get(clause)
        if previous is not None:
            merged = torch.maximum(self.entries[previous][1], certificate)
            if torch.equal(merged, self.entries[previous][1]):
                return False
            self.entries[previous] = (clause, merged)
            self.__rank(previous)
            dominated = [slot for slot in self.__supersets(clause) if slot != previous
                         and self.dominates(merged, self.entries[slot][1])]
            for slot in dominated:
                self.__remove(slot)
            self.__changed(dominated)
            self.__trim()
            return True
        possible = set(self.anchors.get(None, ()))
        for literal in clause:
            possible.update(self.anchors.get(literal, ()))
        members = set(clause)
        for slot in possible:
            old, bound = self.entries[slot]
            if set(old) <= members and self.dominates(bound, certificate):
                return False
        dominated = sorted(slot for slot in self.__supersets(clause)
                           if self.dominates(certificate, self.entries[slot][1]))
        vacant = next((slot for slot, entry in enumerate(self.entries) if entry is None), None)
        if dominated:
            target = dominated[0]
        elif vacant is not None:
            target = vacant
        elif len(self.entries) < self.capacity:
            target = len(self.entries)
            self.entries.append(None)
        else:
            target = self.__worst()
            old, bound = self.entries[target]
            if (len(clause), -float(certificate.amin())) >= (len(old), -float(bound.amin())):
                return False
        for slot in set(dominated) | {target}:
            self.__remove(slot)
        self.entries[target] = (clause, certificate.detach().clone())
        self.__index(target)
        self.__changed(set(dominated) | {target})
        self.__trim()
        return True

    def __index(self, slot):
        # Register one clause in duplicate, subset, and quality indexes.
        clause, _ = self.entries[slot]
        self.lookup[clause] = slot
        self.anchors.setdefault(clause[0] if clause else None, set()).add(slot)
        for literal in clause:
            self.postings.setdefault(literal, set()).add(slot)
        self.__rank(slot)

    def __rank(self, slot):
        # Refresh a lazy worst-first heap entry without relocating any clause slot.
        clause, bound = self.entries[slot]
        revision = self.revisions.get(slot, 0)+1
        self.revisions[slot] = revision
        heappush(self.heap, (-len(clause), float(bound.amin()), slot, revision))

    def __worst(self):
        # Discard stale quality entries before selecting the least preferred current slot.
        while self.heap:
            _, _, slot, revision = self.heap[0]
            if slot < len(self.entries) and self.entries[slot] is not None and self.revisions[slot] == revision:
                return slot
            heappop(self.heap)
        raise RuntimeError('A full clause bank must contain an indexed clause.')

    def __remove(self, slot):
        # Retire a slot from all indexes while leaving its position available for reuse.
        entry = self.entries[slot]
        if entry is None:
            return
        clause, _ = entry
        del self.lookup[clause]
        self.anchors[clause[0] if clause else None].discard(slot)
        for literal in clause:
            self.postings[literal].discard(slot)
        self.entries[slot] = None

    def __supersets(self, clause):
        # Intersect literal postings to find clauses containing every incoming decision.
        slots = set(self.lookup.values()) if not clause else set(self.postings.get(clause[0], ()))
        for literal in clause[1:]:
            slots.intersection_update(self.postings.get(literal, ()))
        return slots

    def __trim(self):
        # Release trailing tombstones and compact obsolete priority entries without moving live slots.
        while self.entries and self.entries[-1] is None:
            self.entries.pop()
        if len(self.heap) > self.capacity+len(self.lookup):
            self.heap.clear()
            for slot in self.lookup.values():
                self.__rank(slot)

    def __changed(self, slots):
        # Stamp every newly assigned or retired slot without forgetting trimmed positions.
        if slots:
            self.generation += 1
            for slot in slots:
                self.slot_generations[slot] = self.generation
