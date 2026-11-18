import inspect


_ORIGINAL = {}
_PATH = None
_TRACE = None
_CONFIGURATION = {}


def install(path, configuration=None):
    # Intercept original verifier events through runtime wrappers without modifying reference files.
    global _PATH, _CONFIGURATION
    _PATH = path
    _CONFIGURATION = configuration or {}
    from verifier.verifier import Verifier
    from heuristic.domains_list import DomainsList
    from abstractor.abstractor import NetworkAbstractor
    hooks = ((Verifier, 'verify', __verify), (Verifier, '_initialize', __initialize), (Verifier, '_parallel_dpll', __iteration),
             (Verifier, '_preprocess', __preprocess), (Verifier, '_check_full_assignment', __complete),
             (DomainsList, 'pick_out', __pick), (DomainsList, 'add', __add),
             (NetworkAbstractor, 'initialize', __bounds))
    for owner, name, replacement in hooks:
        _ORIGINAL[name] = (owner, getattr(owner, name))
        setattr(owner, name, replacement)


def restore():
    # Restore every intercepted method after the isolated reference execution.
    global _TRACE, _PATH
    for name, (owner, method) in _ORIGINAL.items():
        setattr(owner, name, method)
    _ORIGINAL.clear()
    _TRACE = _PATH = None


def __verify(verifier, *args, **kwargs):
    # Start solver timing at the original main call while preserving its exact load-inclusive clock.
    global _TRACE
    if _TRACE is not None:
        return _ORIGINAL['verify'][1](verifier, *args, **kwargs)
    from artifact.support.reference_trace import ReferenceTrace
    frame = inspect.currentframe().f_back
    main_start = frame.f_globals['START_TIME']
    del frame
    _TRACE = ReferenceTrace(_PATH, main_start, kwargs['timeout'])
    _TRACE.writer.metadata(seed=_CONFIGURATION.get('seed', 17), threads=_CONFIGURATION.get('threads', 4),
                           batch=_CONFIGURATION.get('batch', 128), model=str(_CONFIGURATION.get('net', '')), reference_source=str(_CONFIGURATION.get('reference', '')),
                           specification=str(_CONFIGURATION.get('spec', '')), original_cases=len(args[0]))
    verifier._trace = _TRACE
    status = 'error'
    try:
        status = _ORIGINAL['verify'][1](verifier, *args, **kwargs)
        return status
    finally:
        _TRACE.finish(verifier, status)


def __initialize(verifier, *args, **kwargs):
    # Record root construction and attach trace state only to the main verifier's queue.
    trace = getattr(verifier, '_trace', None)
    if trace is None:
        return _ORIGINAL['_initialize'][1](verifier, *args, **kwargs)
    trace.clock()
    verifier.abstractor._trace = trace
    try:
        result = _ORIGINAL['_initialize'][1](verifier, *args, **kwargs)
    finally:
        del verifier.abstractor._trace
    options = verifier.abstractor.net.bound_opts
    trace.writer.metadata(alpha_cache_dtype='float16', intermediate_alpha_policy='reference_auto',
                         spatial_intermediate_representation=options.get('conv_mode', 'unknown'),
                         spatial_alpha_threshold=options.get('use_full_conv_alpha_thresh', 'unknown'),
                         joint_checkpoint=False, probe_interval_policy='fixed')
    trace.queue = result
    if hasattr(result, 'visited'):
        result._trace = trace
    trace.root_elapsed = trace.clock()-trace.started
    from artifact.support.reference_alpha import write
    rows = getattr(trace, 'root_alpha_rows', [])
    group = getattr(trace, 'root_alpha_group', 0)
    written = write(_PATH, rows, group > 0)
    trace.writer.metadata(root_alpha_write_seconds=written, root_alpha_numel=sum(row['alpha_numel'] for row in rows))
    trace.root_alpha_rows = []
    trace.root_alpha_group = group+1
    trace.emit(verifier, 'root', 0.)
    return result


def __iteration(verifier, *args, **kwargs):
    # Record all loop calls including early returns from complete-assignment feasibility checks.
    trace = getattr(verifier, '_trace', None)
    if trace is None:
        return _ORIGINAL['_parallel_dpll'][1](verifier, *args, **kwargs)
    started = trace.begin()
    try:
        return _ORIGINAL['_parallel_dpll'][1](verifier, *args, **kwargs)
    finally:
        duration = trace.clock()-started
        trace.emit(verifier, 'iteration', duration)


def __preprocess(verifier, objectives, *args, **kwargs):
    # Preserve a conservative zero margin for cases closed without retained preprocessing bounds.
    count = len(objectives)
    result = _ORIGINAL['_preprocess'][1](verifier, objectives, *args, **kwargs)
    trace = getattr(verifier, '_trace', None)
    if trace is not None and len(result[0]) < count:
        trace.closed = min(trace.closed, 0.)
    return result


def __complete(verifier, domains, *args, **kwargs):
    # Account for feasible-region closures proved by the original stable-leaf LP routine.
    result = _ORIGINAL['_check_full_assignment'][1](verifier, domains, *args, **kwargs)
    trace = getattr(verifier, '_trace', None)
    if trace is not None and result[0] is None and result[1] is not None and len(result[1]) < len(domains.input_lowers):
        trace.closed = min(trace.closed, 0.)
    return result


def __pick(queue, *args, **kwargs):
    # Count actual popped domains separately from successful branching decisions.
    result = _ORIGINAL['pick_out'][1](queue, *args, **kwargs)
    trace = getattr(queue, '_trace', None)
    if trace is not None:
        trace.picked += len(result.input_lowers)
        trace.total_picked += len(result.input_lowers)
    return result


def __add(queue, domains, decisions, *args, **kwargs):
    # Count chosen parent splits and actual children while excluding temporary FSB probes.
    before = len(queue)
    result = _ORIGINAL['add'][1](queue, domains, decisions, *args, **kwargs)
    trace = getattr(queue, '_trace', None)
    if trace is not None:
        count, generated = len(decisions), len(domains.input_lowers)
        trace.splits += count
        trace.children += generated
        trace.total_splits += count
        trace.total_children += generated
        pruned = generated-(len(queue)-before)
        trace.pruned += pruned
        numeric = trace.close_margins(domains.output_lbs, domains.rhs)
        if pruned > numeric:
            trace.closed = min(trace.closed, 0.)
    return result


def __bounds(abstractor, objective, *args, **kwargs):
    # Capture numerical margins of root cases that initialization proves before queue allocation.
    result = _ORIGINAL['initialize'][1](abstractor, objective, *args, **kwargs)
    trace = getattr(abstractor, '_trace', None)
    if trace is not None:
        trace.close_margins(result.output_lbs, objective.rhs)
        from artifact.support.reference_alpha import capture
        trace.root_alpha_rows = capture(abstractor, getattr(trace, 'root_alpha_group', 0))
    return result
