from types import MethodType


class ObservedMethod:
    # Preserve instance-method binding while an external observer wraps an unchanged implementation.
    def __init__(self, original, callback):
        # Retain the real method and its instrumentation callback.
        self.original, self.callback = original, callback

    def __get__(self, instance, owner):
        # Bind the observed method to the production instance without replacing that instance.
        return self if instance is None else MethodType(self, instance)

    def __call__(self, instance, *args, **kwargs):
        # Invoke the callback with both the real method and its original receiver.
        return self.callback(self.original, instance, *args, **kwargs)
