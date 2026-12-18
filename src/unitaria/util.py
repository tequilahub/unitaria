from types import GenericAlias
from abc import ABCMeta
from collections.abc import Callable

import numpy as np


_NOT_FOUND = object()


class cached_property:
    """
    Clone of `functools.cached_property`. Modified to hide the traceback
    """

    def __init__(self, func):
        self.func = func
        self.attrname = None
        self.__doc__ = func.__doc__
        self.__module__ = func.__module__

    def __set_name__(self, owner, name):
        """
        Set the name of the cached property.

        :raises TypeError: If attempting to assign the same cached_property to two different names.
        """
        if self.attrname is None:
            self.attrname = name
        elif name != self.attrname:
            raise TypeError(
                f"Cannot assign the same cached_property to two different names ({self.attrname!r} and {name!r})."
            )

    def __get__(self, instance, owner=None):
        """
        Get the property value.

        :raises TypeError: If used without __set_name__ called first, or if the instance does not support dictionary caching or item assignment.
        :raises AttributeError: If the instance does not have __dict__ attribute.
        """
        # This local variable tells many tracers/debuggers to skip this frame
        __tracebackhide__ = True
        if instance is None:
            return self
        if self.attrname is None:
            raise TypeError("Cannot use cached_property instance without calling __set_name__ on it.")
        try:
            cache = instance.__dict__
        except AttributeError:  # not all objects have __dict__ (e.g. class defines slots)
            msg = (
                f"No '__dict__' attribute on {type(instance).__name__!r} instance to cache {self.attrname!r} property."
            )
            raise TypeError(msg) from None
        val = cache.get(self.attrname, _NOT_FOUND)
        if val is _NOT_FOUND:
            val = self.func(instance)
            try:
                cache[self.attrname] = val
            except TypeError:
                msg = (
                    f"The '__dict__' attribute on {type(instance).__name__!r} instance "
                    f"does not support item assignment for caching {self.attrname!r} property."
                )
                raise TypeError(msg) from None
        return val

    __class_getitem__ = classmethod(GenericAlias)


def logreduce(f, values):
    if len(values) == 0:
        return None
    if len(values) == 1:
        return values[0]
    half = (len(values) + 1) // 2
    return f(logreduce(f, values[:half]), logreduce(f, values[half:]))


class LogReduceMeta(ABCMeta):
    """
    Metaclass for simplifying use of nodes implementing binary operations.

    This enables syntax like `Tensor(A, B, C, D)`, which is automatically
    interpreted as `Tensor(Tensor(A, B), Tensor(C, D))`.
    """

    def __new__(mcls, name, bases, ns, *, default=None, **kwargs):
        return super().__new__(mcls, name, bases, ns, **kwargs)

    def __init__(cls, name, bases, ns, default=None, **kwargs):
        cls._default = default
        super().__init__(name, bases, ns)

    def __call__(cls, *args, **kwargs):
        if len(args) == 0:
            if cls._default is None:
                raise TypeError(f"{cls.__name__}() needs at least one argument")
            else:
                return cls._default
        if len(args) == 1:
            return args[0]
        if len(args) == 2:
            return super().__call__(*args, **kwargs)
        return logreduce(lambda x, y: super(LogReduceMeta, cls).__call__(x, y, **kwargs), args)


def poly_sup_norm(poly, range=(-1.0, 1.0)):
    """
    Computes the sup norm of a polynomial in the range [-1, 1]
    """

    extrema = poly.deriv().roots()
    extrema = extrema[np.logical_and(extrema > range[0], extrema < range[1])]
    extrema = extrema[np.abs(np.imag(extrema)) < 1e-6]
    extrema = np.concatenate((extrema, [range[0], range[1]]))

    return np.max(np.abs(poly(extrema)))


def is_unitary(U: np.ndarray, tol: float = 1e-8) -> bool:
    """
    Check if a matrix is unitary within a given tolerance.

    :param U: The matrix to check.
    :param tol: Tolerance for unitarity check (default: 1e-8).
    :return: True if U is unitary, False otherwise.
    """
    identity = np.eye(U.shape[0])
    return np.allclose(U @ np.conj(U.T), identity, atol=tol) and np.allclose(np.conj(U.T) @ U, identity, atol=tol)


def is_ipython() -> bool:
    try:
        get_ipython()
        return True
    except NameError:
        return False


def sample_bound(precision: float, failure_probability: float) -> int:
    """
    Number of samples needed in Monte Carlo amplitude estimation

    Specificall, computes a number of samples that guarantees the given
    precision with the given failure probability, when computing the square root
    of the expected value (corresponding to the amplitude of a quantum state).
    """

    # This bound is obtained by a Bernstein inequality, stating that the failure
    # probability is bounded by
    #
    # 2 exp(-(n * precision**2) / 2 / (variance + precision / 3))
    #
    # Then use that the variance is p * (1 - p) where p is the expectation
    # value, and consider the cases p > precision**2 and p <= precision**2
    # separately.
    return int(np.ceil(8 / 3 * np.log(2 / failure_probability) / precision**2))


def rejection_sample(
    rng: np.random.Generator,
    n_samples: int,
    inverse_cdf: Callable[[np.ndarray], np.ndarray],
    acceptance_probability: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """
    Perform rejection sampling of a distribution.

    Let ``x`` be a random variable according to the cummulative distribution function (CDF)
    specified by its inverse in ``inverse_cdf``. Then the probability of
    the output taking a value ``y`` will be ``Pr(x = y) * acceptance_probability(y)``.

    When the number of possible output values is very large, this is much faster
    than using, e.g. rng.choice(...).

    :param rng: The random generator to use
    :param n_samples: How many (independent) samples should be drawn from the distribution
    :param inverse_cdf: Given an array of uniform random variables in [0, 1], should return an array random variables ``x`` as described above.
    :param acceptance_probablity: Given an array of random variables ``y``, should compute an array of acceptance probabilities as described above.

    :return: Array of size ``n_samples`` containing the random variables

    :raises ValueError: If the acceptance probability of an encountered value ``y`` is larger than 1.
    """
    round_off_tolerance = 1e-9

    if n_samples == 0:
        return inverse_cdf(rng.random(0))

    accepted_batches = []
    n_accepted = 0
    n_candidates_drawn = 0
    while n_accepted < n_samples:
        # Estimate how many candidates are needed from the acceptance rate so
        # far (assume everything is accepted at first), with a small safety
        # margin so one more round is rarely needed.
        acceptance_rate = n_accepted / n_candidates_drawn if n_accepted > 0 else 1.0
        n_candidates = int((n_samples - n_accepted) / acceptance_rate * 1.05) + 16

        candidates = inverse_cdf(rng.random(n_candidates))
        probabilities = acceptance_probability(candidates)
        if np.any(probabilities > 1.0 + round_off_tolerance):
            worst = candidates[np.argmax(probabilities)]
            raise ValueError(
                "acceptance probability exceeds 1 (up to "
                f"{probabilities.max():.6g}, at candidate {worst!r}): the "
                "envelope does not bound the target there"
            )
        is_accepted = rng.random(n_candidates) < probabilities
        batch = candidates[is_accepted][: n_samples - n_accepted]  # trim any surplus
        accepted_batches.append(batch)
        n_accepted += batch.size
        n_candidates_drawn += n_candidates

    return np.concatenate(accepted_batches)
