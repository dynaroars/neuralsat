import torch
from neuralsat.abstraction import Bounds, BoundState, backward, optimize
from neuralsat.abstraction.constraints.affine.splits import constraints as split_constraints

def unresolved_delta(native, reference):
    # Compare optimization strength only where production has not already proved its stopping threshold.
    selected = native <= 0
    return (native-reference)[selected].min().item() if selected.any() else float('inf')


def compare_root(model, sample, data, objective, rhs, pending, settings):
    # Optimize the unchanged reference independently from its own initial intervals on the same input boxes.
    from abstractor.auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    reference = BoundedModule(model.eval(), sample, bound_opts={'conv_mode': 'patches'}, device='cuda')
    reference.set_bound_opts({'optimize_bound_args': {'iteration': settings.slope_iterations,
        'lr_alpha': settings.slope_learning_rate, 'lr_decay': settings.learning_rate_decay,
        'fix_interm_bounds': True, 'use_shared_alpha': False, 'enable_alpha_crown': True,
        'enable_beta_crown': False, 'init_alpha': True}})
    results = []
    for index in range(objective.shape[0]):
        local = BoundedTensor(data.data[index:index+1], PerturbationLpNorm(
            x_L=data.ptb.x_L[index:index+1], x_U=data.ptb.x_U[index:index+1]))
        bound, _ = reference.compute_bounds(x=(local,), C=objective[index:index+1], method='CROWN-Optimized', bound_upper=False)
        results.append(bound.detach())
        print(f'independent_root_case index={index} bound={bound.flatten().tolist()}', flush=True)
    baseline = torch.cat(results)
    del reference
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    native = pending.tensors['bound',][:, None]
    baseline = baseline-rhs[:, None]
    print(f'independent_root native={native.flatten().tolist()} reference={baseline.flatten().tolist()} '
          f'unresolved_delta={unresolved_delta(native, baseline):.12g}', flush=True)
    if unresolved_delta(native, baseline) < -settings.test_tolerance:
        raise AssertionError('Independent root bound is weaker than the reference on an unresolved case.')


def compare_optimized(reference, reference_nodes, own_names, problem, pending, data, objective, intervals, settings, generation, rhs, warm=None, check_strength=True):
    # Compare optimized reference slopes and split multipliers on the same inherited child enclosures.
    iterations = settings.slope_iterations if generation == 0 else settings.branch_iterations
    rate = settings.slope_learning_rate if generation == 0 else settings.branch_learning_rate
    reference.get_split_nodes()
    if warm is not None:
        reference.init_alpha(x=(data,), c=objective, bound_lower=True, bound_upper=False, interm_bounds=intervals)
        own_relus = [node for node in problem.graph.nodes if node.operator.branch_inputs(node.parents)]
        for original, own in zip(reference_nodes, own_relus, strict=True):
            activation = next(node for node in reference.nodes()
                              if type(node).__name__ == 'BoundRelu' and node.inputs[0] is original)
            slopes = warm.slope[own.name].squeeze(2).transpose(0, 1)
            activation.alpha[reference.final_name] = slopes[None].repeat(2, *((1,)*slopes.ndim)).detach().requires_grad_()
    install_splits(reference, reference_nodes, own_names, pending, warm)
    reference.set_bound_opts({'optimize_bound_args': {'iteration': iterations, 'lr_alpha': rate,
        'lr_decay': settings.learning_rate_decay, 'fix_interm_bounds': True,
        'use_shared_alpha': False, 'enable_alpha_crown': True, 'enable_beta_crown': generation > 0,
        'lr_beta': rate, 'init_alpha': warm is None}})
    optimized, _ = reference.compute_bounds(x=(data,), C=objective, method='CROWN-Optimized',
                                            bound_upper=False, interm_bounds=intervals)
    retained_reference = optimized
    optimized, _ = reference.compute_bounds(x=(data,), C=objective, method='CROWN', reuse_alpha=True,
                                            bound_upper=False, interm_bounds=intervals)
    print(f'reference_state_replay generation={generation} max_retention_gap={(optimized-retained_reference).abs().max().item():.12g}', flush=True)
    state = BoundState()
    own_relus = [node for node in problem.graph.nodes if node.operator.branch_inputs(node.parents)]
    for original, own in zip(reference_nodes, own_relus, strict=True):
        activation = next(node for node in reference.nodes()
                          if type(node).__name__ == 'BoundRelu' and node.inputs[0] is original)
        slopes = activation.alpha[reference.final_name][0]
        state.slope[own.name] = slopes.transpose(0, 1).unsqueeze(2).detach()
    cache = pending.cache
    values = {name: Bounds(cache.tensors['lower', name], cache.tensors['upper', name])
              for name in (*problem.graph.inputs, *(node.name for node in problem.graph.nodes))}
    terms = {name: cache.tensors['coefficient', name] for name in problem.names.values()}
    constraints = split_constraints(problem.graph, pending.inputs, cache, settings)
    recover_beta(state, reference_nodes, own_names, pending, objective.shape[1], constraints)
    replay = backward(problem.graph, values, terms, state, constraints).lower
    error = (replay-optimized).abs().max().item()
    constraints = split_constraints(problem.graph, pending.inputs, cache, settings)
    improved = optimize(problem.graph, values, terms, constraints, settings=settings, warm_state=state)
    native = pending.tensors['bound',].reshape_as(optimized)+rhs[:, None]
    print(f'native rows={native.flatten().tolist()} reference rows={retained_reference.flatten().tolist()}', flush=True)
    print(f'matched_final_intermediate_diagnostic={generation == 0} matched_history_children={generation > 0} optimized generation={generation} reference_min={optimized.min().item():.12g} '
          f'all_rows_diagnostic_delta={(native-optimized).min().item():.12g} '
          f'all_rows_reference_best_diagnostic={(native-retained_reference).min().item():.12g} '
          f'unresolved_vs_reference_best={unresolved_delta(native-rhs[:, None], retained_reference-rhs[:, None]):.12g} '
          f'alpha_replay_max_error={error:.12g} '
          f'warm_alpha_beta_delta={(improved.result.lower-optimized).min().item():.12g}', flush=True)
    torch.testing.assert_close(replay, optimized, atol=settings.test_tolerance, rtol=settings.test_tolerance)
    if (improved.result.lower < optimized-settings.test_tolerance).any():
        raise AssertionError('Shared alpha/beta optimizer lost the matched reference certificate.')
    if check_strength and generation > 0 and unresolved_delta(native-rhs[:, None], retained_reference-rhs[:, None]) < -settings.test_tolerance:
        raise AssertionError('A native child bound is weaker on an unresolved matched-history case.')
    return state.detached()


def install_splits(reference, reference_nodes, own_names, pending, warm):
    # Translate stored nonpositive inequalities into the reference's positive split convention.
    cache = pending.cache.tensors
    histories = []
    for batch in range(len(pending)):
        history = {}
        for index, node in enumerate(reference_nodes):
            mask = (cache['split', 'node'][batch] == index) & (cache['split', 'sign'][batch] != 0)
            history[node.name] = (cache['split', 'coordinate'][batch, mask].cpu().tolist(),
                                  (-cache['split', 'sign'][batch, mask]).cpu().tolist(),
                                  cache['split', 'point'][batch, mask].cpu().tolist())
        histories.append(history)
    for index, node in enumerate(reference_nodes):
        count = max(len(history[node.name][0]) for history in histories)
        betas = [None]*len(pending)
        if warm is not None and '__activation_splits' in warm.beta:
            inherited = warm.beta['__activation_splits'][:, 0]
            for batch in range(len(pending)):
                mask = (cache['split', 'node'][batch] == index) & (cache['split', 'sign'][batch] != 0)
                slots = mask.nonzero().flatten()
                present = slots < inherited.shape[1]
                values = inherited.new_zeros(slots.numel())
                values[present] = inherited[batch, slots[present]]
                betas[batch] = values.cpu()
        reference.reset_beta(node, (len(pending), count), betas, bias=True)
        node.sparse_betas[0].apply_splits(histories, node.name)


def recover_beta(state, reference_nodes, own_names, pending, rows, constraints):
    # Expand reference per-domain split multipliers into the shared objective-specific history slots.
    if not constraints:
        return
    cache = pending.cache.tensors
    width = constraints[0].rhs.shape[1]
    beta = constraints[0].rhs.new_zeros((len(pending), rows, width))
    for batch in range(len(pending)):
        for index, node in enumerate(reference_nodes):
            mask = (cache['split', 'node'][batch, :width] == index) & (cache['split', 'sign'][batch, :width] != 0)
            count = int(mask.sum())
            beta[batch, :, mask] = node.sparse_betas[0].val[batch, :count].detach()[None]
    state.beta[constraints[0].name] = beta
