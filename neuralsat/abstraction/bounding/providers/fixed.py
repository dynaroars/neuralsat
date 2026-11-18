from beartype import beartype


@beartype
class FixedBounds:
    # Reuse inherited intermediate enclosures without introducing additional optimization parameters.
    def __init__(self, bounds):
        # Keep the caller's interval mapping as the fixed bound provider.
        self.bounds = bounds
        self.parameters = []

    def evaluate(self):
        # Return the same valid interval mapping for every objective evaluation.
        return self.bounds

    def project(self):
        # Fixed intervals have no relaxation parameters to project.
        pass

    def publish(self):
        # Preserve the caller's existing interval mapping.
        pass
