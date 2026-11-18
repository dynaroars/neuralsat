import csv
from pathlib import Path
import torch
from neuralsat.abstraction import Bounds, backward
from neuralsat.abstraction.constraints.affine.splits import constraints as split_constraints
from neuralsat.abstraction.representation.wedges.state import dense
from neuralsat.search.scoring.table import collect
from neuralsat.search.policies.activation import children


def compare_predictions(reference, reference_nodes, names, task, pending, data, objective, rhs, state, generation, path):
    # Compare every shortlisted FSB child prediction using identical parent intervals and relaxation parameters.
    from abstractor.abstractor import NetworkAbstractor
    from heuristic.util import _compute_babsr_scores, compute_masks
    from abstractor.auto_LiRPA import BoundedTensor, PerturbationLpNorm
    batch = pending.select(torch.arange(len(pending), device=objective.device))
    cache = batch.cache
    key = ('verification',)
    for field in ('slope', 'beta'):
        for name, value in getattr(state, field).items():
            cache.tensors[field, key, name] = value
    values = {name: Bounds(cache.tensors['lower', name], cache.tensors['upper', name])
              for name in (*task.problem.graph.inputs, *(node.name for node in task.problem.graph.nodes))}
    terms = {name: cache.tensors['coefficient', name] for name in task.problem.names.values()}
    constraints = split_constraints(task.problem.graph, batch.inputs, cache, task.settings)
    result = backward(task.problem.graph, values, terms, state, constraints)
    for name, wedge in result.wedges.items():
        cache.tensors['wedge', key, name] = dense(wedge).detach()
    batch.retain(cache)
    table = collect(task.problem.graph, batch)
    own_relus = [node for node in task.problem.graph.nodes if node.operator.branch_inputs(node.parents)]
    activations = [next(node for node in reference.nodes()
                       if type(node).__name__ == 'BoundRelu' and node.inputs[0] is original)
                   for original in reference_nodes]
    lower = {node.name: values[name].lower.flatten(0, 1) for node, name in zip(reference_nodes, names, strict=True)}
    upper = {node.name: values[name].upper.flatten(0, 1) for node, name in zip(reference_nodes, names, strict=True)}
    ratios = {activation.name: dense(result.wedges[own.name]).squeeze(2)
              for activation, own in zip(activations, own_relus, strict=True)}
    abstractor = object.__new__(NetworkAbstractor)
    abstractor.net = reference
    primary, backup = _compute_babsr_scores(abstractor, lower, upper, ratios,
        compute_masks(lower, upper, str(objective.device)), torch.maximum, len(batch), objective.shape[1])
    reference_scores = (torch.cat(primary, 1), -torch.cat(backup, 1))
    count = min(task.settings.branch_candidates, table.points.shape[1])
    reference_ranked = [score.topk(count, 1) for score in reference_scores]
    reference_locations = [ranked.indices.clone() for ranked in reference_ranked]
    rows = torch.arange(len(batch), device=objective.device)
    reference_ranks = count
    for rank in range(count):
        primary = reference_locations[0][:, rank]
        if not torch.isfinite(table.scores[0][rows, primary]).all():
            reference_ranks = rank
            break
        backup = reference_locations[1][:, rank]
        stable = ~torch.isfinite(table.scores[0][rows, backup])
        reference_locations[1][stable, rank] = primary[stable]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ('generation', 'parent', 'family', 'rank', 'candidate_source', 'node', 'coordinate', 'native_score', 'reference_score',
              'native_positive', 'reference_positive', 'native_negative', 'reference_negative', 'prediction_delta')
    best = objective.new_full((2, 2, len(batch)), -torch.inf)
    tied = torch.zeros((2, 2, len(batch)), device=objective.device, dtype=torch.bool)
    chosen = torch.full((2, 2, len(batch)), -1, device=objective.device, dtype=torch.long)
    with path.open('a' if generation else 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        if generation == 0:
            writer.writeheader()
        for family in range(2):
            locations = torch.cat((table.scores[family].topk(count, 1).indices, reference_locations[family]), 1)
            for rank in range(2*count):
                if rank >= count+reference_ranks:
                    continue
                choice = locations[:, rank]
                rows = torch.arange(len(batch), device=objective.device)
                eligible = (table.scores[family][rows, choice] > task.settings.branch_score_floor) | (reference_scores[family][rows, choice] > task.settings.branch_score_floor)
                parents = eligible.nonzero().flatten()
                if not parents.numel():
                    continue
                choice = choice[parents]
                trial = children(batch.select(parents), table.layers[choice], table.coordinates[choice], table.points[parents, choice], table.names)
                native = task.probe(trial).reshape(2, -1)
                intervals = {node.name: (trial.cache.tensors['lower', name].flatten(0, 1),
                                        trial.cache.tensors['upper', name].flatten(0, 1))
                             for node, name in zip(reference_nodes, names, strict=True)}
                for activation, own in zip(activations, own_relus, strict=True):
                    slope = state.slope[own.name][parents].squeeze(2).transpose(0, 1).repeat(1, 2, *((1,)*(state.slope[own.name].ndim-3)))
                    activation.alpha[reference.final_name] = slope.unsqueeze(0).repeat(2, *((1,)*slope.ndim))
                expanded = BoundedTensor(data.data[parents].repeat(2, *((1,)*(data.ndim-1))), PerturbationLpNorm(
                    x_L=data.ptb.x_L[parents].repeat(2, *((1,)*(data.ndim-1))), x_U=data.ptb.x_U[parents].repeat(2, *((1,)*(data.ndim-1)))))
                reference.set_bound_opts({'optimize_bound_args': {'enable_beta_crown': False}})
                with torch.no_grad():
                    predicted, _ = reference.compute_bounds(x=(expanded,), C=objective[parents].repeat(2, 1, 1),
                        method='backward', reuse_alpha=True, interm_bounds=intervals, bound_upper=False)
                predicted = (predicted[:, 0]-rhs[parents].repeat(2)).reshape(2, -1)
                source = int(rank >= count)
                predictions = (native.amax(0), predicted.amax(0))
                scores = (table.scores[family], reference_scores[family])
                for engine in range(2):
                    valid = scores[engine][parents, choice] > task.settings.branch_score_floor
                    if engine == 1 and source == 1:
                        valid = reference_ranked[family].values[parents, rank-count] > task.settings.branch_score_floor
                    improved = valid & (predictions[engine] > best[engine, family, parents]) & (source == engine)
                    equal = valid & (predictions[engine] == best[engine, family, parents]) & (choice != chosen[engine, family, parents]) & (source == engine)
                    tied[engine, family, parents[equal]] = True
                    selected = parents[improved]
                    tied[engine, family, selected] = False
                    best[engine, family, selected] = predictions[engine][improved]
                    chosen[engine, family, selected] = choice[improved]
                for local, original in enumerate(parents.tolist()):
                    parent = original
                    index = int(choice[local])
                    writer.writerow(dict(zip(fields, (generation, parent, family, rank % count, ('native', 'reference')[source],
                        table.names[int(table.layers[index])], int(table.coordinates[index]),
                        float(table.scores[family][parent, index]), float(reference_scores[family][parent, index]),
                        float(native[0, local]), float(predicted[0, local]), float(native[1, local]),
                        float(predicted[1, local]), float(native[:, local].max()-predicted[:, local].max())), strict=True)))
    for parent in range(len(batch)):
        native_family = int(best[0, 1, parent] > best[0, 0, parent])
        reference_family = int(best[1, 1, parent] >= best[1, 0, parent])
        native_choice = int(chosen[0, native_family, parent])
        reference_choice = int(chosen[1, reference_family, parent])
        comparable = native_choice >= 0 and reference_choice >= 0 and not bool(tied[0, native_family, parent] | tied[1, reference_family, parent])
        print(f'FSB shortlist decision generation={generation} parent={parent} native_coordinate={native_choice} '
              f'reference_coordinate={reference_choice} native_prediction={float(best[0, native_family, parent]):.12g} '
              f'reference_prediction={float(best[1, reference_family, parent]):.12g} '
              f'decision_comparable={comparable} fallback_or_rank_tie_not_emulated={not comparable}', flush=True)
    print(f'FSB matched-state predictions generation={generation} saved={path}', flush=True)
