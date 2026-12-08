"""The instances: a class with one method per thing the problem needs.

`fleetgym template problem.yaml --name MyInstances --out my_instances.py` wrote the skeleton.
"""

import numpy as np

from fleetgym.data import StochasticGenerator


class MyInstances(StochasticGenerator):
    """Customers anywhere in a 100 x 100 square, the depot in the middle."""

    def __init__(self, customers=10):
        self.customers = customers

    def nodes(self, parts, rng):
        """X and y of every node, the depot first."""
        return {"coords": np.vstack([[50.0, 50.0], rng.uniform(0, 100, (self.customers, 2))])}

    def demands(self, parts, rng):
        """Expected demand per node, 0 at the depot."""
        return np.r_[0.0, rng.integers(2, 9, self.customers)]

    def fleet(self, parts, rng):
        """Two vehicles."""
        return {"vehicle_types": [{"capacity": 20.0, "count": 2}]}

    def distributions(self, instance, rng):
        """The actual demands are Poisson around the expected ones."""
        return {"demand": {"dist": "poisson", "mean": "demand"}}
