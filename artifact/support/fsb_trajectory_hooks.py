from contextlib import nullcontext
import random
import numpy as np
import torch


_REPLAY = None
_ORIGINAL = None
_CONFIGURATION = None
_FORWARD = None
_CAPTURE = None
_CHILD = None
_CHILD_ENABLED = False
_ROOT = None
_ROOT_ENABLED = False
_GRADIENTS = False


def install(model, spec, output, child_replay=False, root_replay=False, gradients=False):
    # Attach an artifact-only observer to the original decision boundary without editing reference files.
    global _ORIGINAL, _CONFIGURATION, _FORWARD, _CHILD_ENABLED, _ROOT, _ROOT_ENABLED, _GRADIENTS
    _CHILD_ENABLED = child_replay
    _ROOT_ENABLED = root_replay
    _GRADIENTS = gradients
    from heuristic.decision_heuristics import DecisionHeuristic
    from abstractor.abstractor import NetworkAbstractor
    _ROOT = NetworkAbstractor.initialize
    NetworkAbstractor.initialize = __root
    _FORWARD = NetworkAbstractor._forward_hidden
    NetworkAbstractor._forward_hidden = __forward
    _ORIGINAL = DecisionHeuristic.__call__
    _CONFIGURATION = model, spec, output
    DecisionHeuristic.__call__ = __decide


def restore():
    # Restore original dispatch and flush the replay report even after comparison failures.
    global _REPLAY, _ORIGINAL, _CONFIGURATION, _FORWARD, _CAPTURE, _CHILD, _ROOT
    from heuristic.decision_heuristics import DecisionHeuristic
    if _ORIGINAL is not None:
        DecisionHeuristic.__call__ = _ORIGINAL
    if _FORWARD is not None:
        from abstractor.abstractor import NetworkAbstractor
        NetworkAbstractor._forward_hidden = _FORWARD
        NetworkAbstractor.initialize = _ROOT
    if _REPLAY is not None:
        _REPLAY.close()
    if _CHILD is not None:
        _CHILD.close()
    _CHILD = None
    _REPLAY = _ORIGINAL = _CONFIGURATION = _FORWARD = _CAPTURE = None


def __decide(heuristic, abstractor, params):
    # Replay native branching after preserving the real reference decision and its untouched parent state.
    global _REPLAY, _CAPTURE
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            if _REPLAY is None:
                from artifact.support.fsb_trajectory import TrajectoryReplay
                _REPLAY = TrajectoryReplay(*_CONFIGURATION)
            batch = _REPLAY.prepare(abstractor, params)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    _CAPTURE = []
    try:
        decisions = _ORIGINAL(heuristic, abstractor, params)
        probes = _CAPTURE
    finally:
        _CAPTURE = None
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            _REPLAY.compare(abstractor, params, batch, decisions, probes)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return decisions


def __forward(abstractor, domain_params, decisions, simplify):
    # Observe original candidate predictions without changing their batches or numerical state.
    global _CHILD
    batch = None
    if not simplify and _CHILD_ENABLED and _REPLAY is not None:
        if _CHILD is None:
            from artifact.support.child_replay import ChildReplay
            _CHILD = ChildReplay(_REPLAY, _CONFIGURATION[2])
        batch = _CHILD.prepare(abstractor, domain_params, decisions)
    observation = None
    if batch is not None and _GRADIENTS and _REPLAY.iteration == 1:
        from artifact.support.gradient_replay import ReferenceSteps
        observation = ReferenceSteps(abstractor, _REPLAY, batch)
    with observation if observation is not None else nullcontext():
        result = _FORWARD(abstractor, domain_params, decisions, simplify)
    if batch is not None:
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                _CHILD.compare(batch, result, observation)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
    if simplify and _CAPTURE is not None:
        _CAPTURE.append((tuple(tuple(value) for value in decisions), result.output_lbs.detach().clone()))
    return result


def __root(abstractor, objective, *args, **kwargs):
    # Observe actual main-root certificates and replay native optimization on their identical working predicates.
    global _REPLAY
    result = _ROOT(abstractor, objective, *args, **kwargs)
    if _ROOT_ENABLED and getattr(abstractor, '_trace', None) is not None:
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                if _REPLAY is None:
                    from artifact.support.fsb_trajectory import TrajectoryReplay
                    _REPLAY = TrajectoryReplay(*_CONFIGURATION)
                from artifact.support.root_replay import compare
                compare(_REPLAY, objective, result, _CONFIGURATION[2])
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
    return result
