import operator
from ..schema import Operation, operations
from ..scalar import Apply, Reduce, Scalar
from ..validation import Arity, Elementwise

operations.register('and')(Operation('Bool', Elementwise(Arity(0, None), 'Bool', 'Bool'), Scalar(Reduce(all))))
operations.register('or')(Operation('Bool', Elementwise(Arity(0, None), 'Bool', 'Bool'), Scalar(Reduce(any))))
operations.register('not')(Operation('Bool', Elementwise(Arity(1, 1), 'Bool', 'Bool'), Scalar(Apply(operator.not_))))
operations.register('=')(Operation('Bool', Elementwise(Arity(2, 2), None, 'Bool'), Scalar(Apply(operator.eq))))
operations.register('<')(Operation('Bool', Elementwise(Arity(2, 2), 'Real', 'Bool'), Scalar(Apply(operator.lt))))
operations.register('<=')(Operation('Bool', Elementwise(Arity(2, 2), 'Real', 'Bool'), Scalar(Apply(operator.le))))
operations.register('>')(Operation('Bool', Elementwise(Arity(2, 2), 'Real', 'Bool'), Scalar(Apply(operator.gt))))
operations.register('>=')(Operation('Bool', Elementwise(Arity(2, 2), 'Real', 'Bool'), Scalar(Apply(operator.ge))))
