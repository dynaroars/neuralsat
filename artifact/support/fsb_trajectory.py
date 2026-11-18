import csv
from dataclasses import replace
from pathlib import Path
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.common.budget import Budget
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.constraints.affine.splits import initialize
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.policies.fsb import FSB
from neuralsat.search.scoring.table import collect


class TrajectoryReplay:
    # Replay actual reference-picked domains through the production native FSB without changing its trajectory.
    def __init__(self, model, spec, output):
        # Compile the native specification once while leaving all root optimization to the reference run.
        import neuralsat as ns
        from neuralsat.model import load_onnx
        from neuralsat.common.discovery import discover
        discover('neuralsat.compiler.lowering.handlers')
        from neuralsat.compiler.verification.clauses import groups
        from neuralsat.compiler.verification.packing import pack
        self.settings = replace(DEFAULTS, dtype='float32', branch_iterations=20, test_tolerance=1e-5,
                                child_interval_policy='fixed', probe_interval_policy='fixed', optimization_start='warm')
        loaded = load_onnx(model, settings=self.settings)
        shapes = {name: (1, *shape[1:]) for name, shape in loaded.inputs.items()}
        samples = tuple(torch.zeros(shape, device='cuda') for shape in shapes.values())
        output_value = loaded.model(*samples)
        network = ns.Network('classifier', inputs=shapes, outputs={loaded.outputs[0]: tuple(output_value.shape)}, source=loaded)
        solver = ns.Solver(settings=self.settings)
        solver.add(ns.Specification.from_vnnlib(spec, network=network))
        self.budget = Budget(None)
        compiled = groups(solver.specification, self.settings, self.budget)
        clauses = next(compiled)
        if next(compiled, None) is not None:
            raise ValueError('Trajectory replay requires one compatible compiled group.')
        self.problem, inputs, cache = pack(clauses, self.settings)
        if len(inputs) != 1 or len(self.problem.names) != 1 or any(len(case.rows) != 1 for case in clauses):
            raise ValueError('Trajectory replay requires one-input, one-output, scalar-disjunct benchmark specifications.')
        initialize(inputs, cache, self.settings)
        self.template = DomainBatch.root(inputs, next(iter(inputs.values())).lower.new_zeros(len(clauses)), cache, self.settings)
        self.names = tuple(dict.fromkeys(parent for node in self.problem.graph.nodes for parent in node.operator.branch_inputs(node.parents)))
        self.activations = tuple(node for node in self.problem.graph.nodes if node.operator.branch_inputs(node.parents))
        self.iteration = 0
        self.predictions = {}
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        self.probe_stream = output.with_name(output.stem+'.probes.tsv').open('w', newline='')
        self.probe_writer = csv.writer(self.probe_stream, delimiter='\t')
        self.probe_writer.writerow(('iteration', 'parent', 'node', 'coordinate', 'candidate_source', 'native_positive', 'reference_positive', 'native_negative', 'reference_negative', 'fixed_crown_positive', 'fixed_crown_negative'))
        self.stream = output.open('w', newline='')
        self.writer = csv.writer(self.stream, delimiter='\t')
        self.writer.writerow(('iteration', 'parent', 'reference_node', 'reference_coordinate', 'native_node', 'native_coordinate', 'same_decision', 'primary_score_max_error', 'backup_score_max_error'))

    def prepare(self, abstractor, params):
        # Import reference parent intervals, final-objective slopes, and wedges before its candidate probes mutate the net.
        coefficient = self.template.cache.tensors['coefficient', next(iter(self.problem.names.values()))].flatten(1)
        offsets = self.template.cache.tensors['row_bias',].flatten()
        desired = params.cs.flatten(1)
        matches = (coefficient[None] == desired[:, None]).all(2) & ((offsets[None]+params.rhs.flatten()[:, None]).abs() <= self.settings.test_tolerance)
        if not matches.any(1).all():
            raise ValueError('A reference objective has no matching compiled scalar case.')
        identities = matches.to(torch.int64).argmax(1)
        batch = self.template.select(identities)
        input_name = next(iter(batch.inputs))
        shape = (len(batch), *self.template.tensors['input_lower', input_name].shape[1:])
        batch.tensors['input_lower', input_name] = params.input_lowers.reshape(shape).clone()
        batch.tensors['input_upper', input_name] = params.input_uppers.reshape(shape).clone()
        batch.tensors['reference_parent',] = torch.arange(len(batch), device=params.cs.device)
        cache = batch.cache
        output_name = next(iter(self.problem.names.values()))
        coefficient_shape = cache.tensors['coefficient', output_name].shape
        cache.tensors['coefficient', output_name] = params.cs.reshape(coefficient_shape).clone()
        cache.tensors['coefficient_error', output_name] = torch.zeros_like(cache.tensors['coefficient', output_name])
        cache.tensors['row_bias',] = -params.rhs.reshape(cache.tensors['row_bias',].shape).clone()
        originals = abstractor.net.split_nodes
        if len(originals) != len(self.names):
            raise ValueError('Reference and native split-node counts differ.')
        for original, name, activation in zip(originals, self.names, self.activations, strict=True):
            cache.tensors['lower', name] = params.lower_bounds[original.name][:, None]
            cache.tensors['upper', name] = params.upper_bounds[original.name][:, None]
            relu = abstractor.net.split_activations[original.name][0][0]
            slope = expand_alpha(relu, params.slopes[relu.name][abstractor.net.final_name], params.lower_bounds[original.name].shape[1:])
            cache.tensors['slope', ('verification',), activation.name] = slope.detach().clone()
            cache.tensors['slope_present', ('verification',), activation.name] = torch.ones(len(batch), device=slope.device, dtype=torch.bool)
            cache.tensors['wedge', ('verification',), activation.name] = params.lAs[relu.name].unsqueeze(2).detach().clone()
        cache.tensors['optimized', ('verification',)] = params.cs.new_ones((len(batch), 1))
        values = propagate(self.problem.graph, batch.inputs, cache)
        for original, name in zip(originals, self.names, strict=True):
            values[name] = Bounds(params.lower_bounds[original.name][:, None], params.upper_bounds[original.name][:, None])
        cache.retain_intervals(values)
        batch.retain(cache)
        return batch

    def compare(self, abstractor, params, batch, decisions, probes):
        # Compare production decisions and full primary/backup score tables on the unchanged reference parents.
        from heuristic.util import _compute_babsr_scores
        table = collect(self.problem.graph, batch)
        primary, backup = _compute_babsr_scores(abstractor, params.lower_bounds, params.upper_bounds, params.lAs,
                                               params.masks, torch.maximum, len(batch), params.cs.shape[1])
        expected = (torch.cat(primary, 1), -torch.cat(backup, 1))
        errors = []
        for own, reference in zip(table.scores, expected, strict=True):
            finite = torch.isfinite(own)
            errors.append(torch.where(finite, (own-reference).abs(), 0.).amax(1))
        self.predictions = {}
        branch = FSB().split(batch, self)
        if len(branch.children) != 2*len(batch):
            raise ValueError('Stable fallback changed child cardinality during ReLU FSB replay.')
        cache = branch.children.cache.tensors
        reference_names = [node.name for node in abstractor.net.split_nodes]
        mismatches = set()
        for parent, decision in enumerate(decisions):
            own_node = self.names[int(cache['split', 'node'][parent, 0])]
            own_coordinate = int(cache['split', 'coordinate'][parent, 0])
            reference_node = self.names[reference_names.index(decision[0])]
            same = own_node == reference_node and own_coordinate == int(decision[1])
            if not same or max(float(errors[0][parent]), float(errors[1][parent])) > self.settings.test_tolerance:
                mismatches.add(parent)
            self.writer.writerow((self.iteration, parent, reference_node, int(decision[1]), own_node, own_coordinate,
                                  same, float(errors[0][parent]), float(errors[1][parent])))
        observed = set()
        for candidates, lower in probes:
            half = len(candidates)
            margins = (lower.flatten()-params.rhs.flatten().repeat(4)).reshape(2, half)
            for index, decision in enumerate(candidates):
                parent = index % len(batch)
                name = self.names[reference_names.index(decision[0])]
                key = parent, name, int(decision[1])
                observed.add(key)
                native = self.predictions.get(key)
                source = 'reference_only' if native is None else 'both'
                native = ('', '', '', '') if native is None else native
                self.probe_writer.writerow((self.iteration, parent, name, int(decision[1]), source,
                    native[0], float(margins[0, index]), native[1], float(margins[1, index]), native[2], native[3]))
        for (parent, name, coordinate), native in self.predictions.items():
            if (parent, name, coordinate) not in observed:
                self.probe_writer.writerow((self.iteration, parent, name, coordinate, 'native_only', native[0], '', native[1], '', native[2], native[3]))
        self.probe_stream.flush()
        self.stream.flush()
        self.iteration += 1

    def probe(self, batch):
        # Evaluate only fixed-alpha child margins without witness checks or queue mutation.
        result = self.problem.probe(batch.inputs, batch.cache, self.settings)
        from neuralsat.abstraction.bounding.propagation.probe import fixed
        cache = batch.cache
        inherited = {name: Bounds(cache.tensors['lower', name], cache.tensors['upper', name])
                     for name in (*self.problem.graph.inputs, *(node.name for node in self.problem.graph.nodes))}
        objectives = {name: cache.tensors['coefficient', name] for name in self.problem.names.values()}
        direct = fixed(self.problem.graph, inherited, objectives, cache, ('verification',), self.settings, self.problem.domain)
        direct = (direct.lower+cache.tensors['row_bias',]+self.problem.correction(inherited, cache)).amax(1)
        half = len(batch)//2
        values = result.reshape(2, half)
        direct = direct.reshape(2, half)
        cache = batch.cache.tensors
        for index in range(half):
            parent = int(batch.tensors['reference_parent',][index])
            name = self.names[int(cache['split', 'node'][index, 0])]
            coordinate = int(cache['split', 'coordinate'][index, 0])
            self.predictions[parent, name, coordinate] = tuple(values[:, index].tolist()+direct[:, index].tolist())
        return result

    def combine_probe(self, values):
        # Apply the reference maximum-child-margin reducer to each trial partition.
        return values.amax(1)

    def close(self):
        # Flush every observed reference iteration when its run completes or fails.
        self.stream.close()
        self.probe_stream.close()


def expand_alpha(activation, stored, features):
    # Expand original sparse feature slopes into the native dense feature layout without changing unstable values.
    slope = stored[0].transpose(0, 1)
    if activation.alpha_indices is not None:
        expanded = slope.new_zeros((*slope.shape[:2], *features))
        expanded[(slice(None), slice(None), *activation.alpha_indices)] = slope
        slope = expanded
    if tuple(slope.shape[2:]) != tuple(features):
        raise ValueError('Reference final-objective alpha has an unsupported feature layout.')
    return slope.unsqueeze(2)
