from ..network import network_call
from ..registry import numeric

numeric.register('network')(network_call)
