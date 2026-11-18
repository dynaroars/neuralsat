import math
from ..schema import Operation, operations
from ..scalar import Apply, Reduce, Scalar
from ..validation import Arity, Elementwise
from ...nonlinear.evaluation import Transcendental, sqrt, log, power

operations.register('exp')(Operation('Real', Elementwise(Arity(1, 1), 'Real', 'Real'), Scalar(Transcendental(math.exp))))
operations.register('sin')(Operation('Real', Elementwise(Arity(1, 1), 'Real', 'Real'), Scalar(Transcendental(math.sin))))
operations.register('cos')(Operation('Real', Elementwise(Arity(1, 1), 'Real', 'Real'), Scalar(Transcendental(math.cos))))
operations.register('sqrt')(Operation('Real', Elementwise(Arity(1, 1), 'Real', 'Real'), Scalar(sqrt)))
operations.register('log')(Operation('Real', Elementwise(Arity(1, 1), 'Real', 'Real'), Scalar(log)))
operations.register('pow')(Operation('Real', Elementwise(Arity(2, 2), 'Real', 'Real'), Scalar(power)))
operations.register('abs')(Operation('Real', Elementwise(Arity(1, 1), 'Real', 'Real'), Scalar(Apply(abs))))
operations.register('min')(Operation('Real', Elementwise(Arity(2, None), 'Real', 'Real'), Scalar(Reduce(min))))
operations.register('max')(Operation('Real', Elementwise(Arity(2, None), 'Real', 'Real'), Scalar(Reduce(max))))
