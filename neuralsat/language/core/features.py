from beartype import beartype
from dataclasses import dataclass
from types import MappingProxyType


@beartype
@dataclass(frozen=True, slots=True)
class FeatureStatus:
    # Record a feature's validation state and the checks still required.
    status: str
    required_checks: tuple[str, ...]


FEATURES = MappingProxyType({
    'tensor': FeatureStatus('UNTESTED', ('broadcasting and indexing', 'empty reductions', 'exact tensor constants')),
    'network': FeatureStatus('UNTESTED', ('port binding', 'shared calls and parameters', 'ONNX signature agreement')),
    'classification': FeatureStatus('UNTESTED', ('batched labels', 'class ties', 'large output axes')),
    'regression': FeatureStatus('UNTESTED', ('input and output intervals', 'strict violations', 'error norms')),
    'global_robustness': FeatureStatus('TESTED_NUMERICAL', ('verified floating-point certificates', 'exhaustive GR reference corpus')),
    'object_detection': FeatureStatus('UNTESTED', ('selection ties', 'degenerate boxes', 'OD reference comparison')),
    'structural': FeatureStatus('UNTESTED', ('coordinate conventions', 'interpolation and padding', 'VeriS comparison')),
    'bitflip': FeatureStatus('UNTESTED', ('bit order', 'signed zero and nonfinite values', 'input and weight flips')),
    'nonlinear': FeatureStatus('UNTESTED', ('tensor nonlinear evaluation', 'Sin and Cos', 'sound bounds and domains')),
    'rounding': FeatureStatus('UNTESTED', ('strict endpoints', 'empty inward intervals', 'overflow and subnormals')),
    'large_disjunctions': FeatureStatus('UNTESTED', ('10000 and 100000 cases', 'bounded-memory search', 'one witness semantics')),
    'incremental': FeatureStatus('UNTESTED', ('nested scopes', 'restored assertions', 'core state invalidation')),
    'vnnlib_integration': FeatureStatus('UNTESTED', ('imported scalar to tensor binding', 'typed semantics', 'full corpus audit')),
})
