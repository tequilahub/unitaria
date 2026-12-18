from collections.abc import Callable

import numpy as np
from scipy.stats import binom

from unitaria.estimator.estimator import Estimator
from unitaria.nodes.node import Node
from unitaria.util import sample_bound, rejection_sample
from unitaria.t_count import get_t_count
from unitaria.circuit import Circuit

# TODO: Implement simulation of phase estimation


class Simulator(Estimator):
    """
    Estimator based on matrix-arithmetic simulation

    :param scheme:
        The measurement scheme, which is simulated. Should be one of ``"exact"`` or ``"monte-carlo"``.
    :param default_precision:
        Default for the ``precision`` parameter in `~Simulator.estimate_norm`.
    :param default_failure_probability:
        Default for the ``failure_probability`` parameter in
        `~Simulator.estimate_norm`.
    :param complexity_metric:
        A function which takes a `Circuit` and a precision, and returns a number
        to be used as the complexity for running that circuit. Defaults to an
        estimate of the required T gates. Set to ``None`` to disable complexity
        tracking, which avoids compliation of circuits.
    :param qubits:
        Determines how many ancillae are passed to `Node.circuit`.
        Specifically, the total qubits passed to that function will
        be the maximum of ``qubits`` or the qubits required to
        encode the node.
        If you want to estimate gates for a specific device, set ``qubits``
        to the number of qubits in that device.
    """

    def __init__(
        self,
        scheme: str = "exact",
        default_precision: float | None = None,
        default_failure_probability: float | None = None,
        seed: np.random.SeedSequence | None = None,
        complexity_metric: Callable[[Circuit, float], int] | None = get_t_count,
        qubits: int = 100,
    ):
        if scheme == "exact":
            if default_precision is not None or default_failure_probability is not None:
                raise ValueError('"exact" simulator does not support `precision` or `failure_probability` arguments')
            default_precision = 0
            default_failure_probability = 0
        else:
            if scheme not in ["monte-carlo", "phase-estimation"]:
                raise ValueError('Supported schemes are "exact", "monte-carlo" and "phase-estimation"')
            if default_precision is None:
                raise ValueError('Simulator with scheme != "exact" requires `default_precision` argument')
            if default_failure_probability is None:
                default_failure_probability = 0.01
        super().__init__(default_precision, default_failure_probability)
        self.scheme = scheme
        if seed is None:
            seed = np.random.SeedSequence()
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.complexity_metric = complexity_metric
        self.qubits = qubits
        self.complexity = 0

    def estimate_norm(
        self, node: Node, precision: float | None = None, failure_probability: float | None = None
    ) -> float:
        if not node.is_vector():
            raise ValueError("Can only estimate the norm of vectors")

        if precision is None:
            precision = self.default_precision
        if failure_probability is None:
            failure_probability = self.default_failure_probability

        if self.scheme == "exact":
            if precision != 0 or failure_probability != 0:
                raise ValueError('"exact" simulator does not support `precision` or `failure_probability` arguments')
            return node.compute_norm()

        if self.scheme not in ["monte-carlo", "phase-estimation"]:
            raise ValueError('Supported schemes are "exact", "monte-carlo" and "phase-estimation"')
        if precision <= 0:
            raise ValueError('Simulator with scheme != "exact" requires precision > 0')
        if not 0 < failure_probability < 1:
            raise ValueError('Simulator with scheme != "exact" requires 0 < failure_probability < 1')

        norm = node.compute_norm()
        normalization = node.normalization
        information_efficiency = norm / normalization
        normalized_precision = precision / normalization
        samples = None
        result = None

        if self.scheme == "monte-carlo":
            samples = sample_bound(normalized_precision, failure_probability)
            measurement = self.rng.binomial(samples, information_efficiency**2)
            result = np.sqrt(measurement / samples)
        elif self.scheme == "phase-estimation":
            # Following https://arxiv.org/abs/quant-ph/0005055

            # Find steps such that pi/steps + pi^2/steps^2 <= normalized_precision
            steps = int(
                np.ceil((np.pi + np.sqrt(np.pi**2 + 4 * normalized_precision * np.pi**2)) / (2 * normalized_precision))
            )

            # Compute number of tries using Chernoff bound
            tries = compute_retries(failure_probability)
            theta = np.arcsin(np.sqrt(information_efficiency))
            measured = sample_phase_estimation(self.rng, theta, steps, tries)

            samples = tries * steps
            result = float(np.sin(np.pi * np.median(measured) / steps) ** 2)

        if self.complexity_metric is not None:
            self.count_gates(node, samples=samples)

        return result * normalization

    def count_gates(
        self,
        node: Node,
        precision: float | None = None,
        failure_probability: float | None = None,
        samples: int | None = None,
    ):
        """
        Count the number of gates required to measure the norm of the given block encoding.

        :param node: The node representing the vector of which to compute the norm.
        :param precision:
            The absolute precision, with which the norm should be computed. If
            ``None``, ``self.default_precision`` is used instead.
        :param failure_probability:
            The maximum allowed failure probability, with which the absolute
            error of the estimate may exceed the given precision. If ``None``,
            ``self.default_failure_probability`` is used instead.
        :param samples:
            Number of times that the block encoding is executed. If given,
            overrides the number of samples computed from ``precision`` and
            ``failure_probability``.
        :raises ValueError: If the scheme is invalid or if arguments are incompatible with the scheme.
        """
        if precision is None:
            precision = self.default_precision
        if failure_probability is None:
            failure_probability = self.default_failure_probability

        if self.scheme == "exact":
            raise ValueError('"exact" simulator does not support gate counting')

        if self.scheme not in ["monte-carlo", "phase-estimation"]:
            raise ValueError('Supported schemes are "exact", "monte-carlo" and "phase-estimation"')
        if precision <= 0:
            raise ValueError('Simulator with scheme != "exact" requires precision > 0')
        if not 0 < failure_probability < 1:
            raise ValueError('Simulator with scheme != "exact" requires 0 < failure_probability < 1')
        normalization = node.normalization
        normalized_precision = precision / normalization

        if samples is None:
            if self.scheme == "monte-carlo":
                samples = sample_bound(normalized_precision, failure_probability)
            elif self.scheme == "phase-estimation":
                # Following https://arxiv.org/abs/quant-ph/0005055

                # Find steps such that pi/steps + pi^2/steps^2 <= normalized_precision
                steps = int(
                    np.ceil(
                        (np.pi + np.sqrt(np.pi**2 + 4 * normalized_precision * np.pi**2)) / (2 * normalized_precision)
                    )
                )

                # Compute number of tries using Chernoff bound
                tries = compute_retries(failure_probability)

                samples = tries * steps

        target_qubits = node.subspace_out.total_qubits
        ancilla_count = max(
            self.qubits - target_qubits - node.borrowed_ancilla_count(),
            node.clean_ancilla_count(),
        )
        circuit = node._cached_circuit(ancilla_count, node.borrowed_ancilla_count(), False)

        self.complexity += samples * self.complexity_metric(circuit, normalized_precision)


def compute_retries(target_failure=0.01, p_single_success=8 / (np.pi**2)):
    """
    Computes the minimum odd number of independent runs K such that
    the failure probability of taking the median is <= target_failure.
    """
    K = 1
    while True:
        # Median fails if floor(K/2) + 1 or more runs fail
        max_failures_allowed = K // 2
        p_single_fail = 1.0 - p_single_success

        # Cumulative probability of getting more than (K//2) failures
        p_fail_median = 1.0 - binom.cdf(max_failures_allowed, K, p_single_fail)

        if p_fail_median <= target_failure:
            return K

        K += 2  # Keep K odd to prevent ties in median calculation


def sample_phase_estimation(rng: np.random.Generator, theta: float, steps: int, tries: int):
    """
    Draw `tries` samples from the phase-estimation outcome distribution.

    :param rng: The random generator to use
    :param theta: Exact phase
    :param steps: Number of grid points N (outcomes are 0 .. steps-1).
    :param tries: Number of independent measurements to simulate.

    :return: Array of random variables, distributed as measurements of phase estimation
    """
    # Continuous peak position in units of bins, reduced to [0, steps).
    peak_position = (steps * theta / np.pi) % steps

    def weight(offset):
        # Unnormalised probability of a bin at the given offset from the peak.
        return 1.0 / np.sin(np.pi * offset / steps) ** 2

    # Special case: theta sits exactly on a grid point.
    peak_bin = int(np.rint(peak_position))  # grid point nearest to the peak
    if abs(peak_position - peak_bin) < 1e-12:
        return np.full(tries, peak_bin % steps)

    # For a window of 1024 bins around the peak, we simply sample using rng.choice()
    # If the sample lies further, we use rejection sampling
    window_half_width = 1024  # maximum size of the window where we simply sample using rng.choice()
    window_size = min(steps, 2 * window_half_width)
    window_start = peak_bin - window_size // 2 + 1
    window_bins = np.arange(window_start, window_start + window_size)
    window_weights = weight(window_bins - peak_position)
    window_weight_total = window_weights.sum()

    # Compute how many samples should land in the tail
    total_weight = steps * steps / np.sin(np.pi * peak_position) ** 2
    tail_prob = 0.0  # no tail if the window covers every bin
    if window_size < steps:
        tail_prob = max(0.0, 1.0 - window_weight_total / total_weight)  # clamp round-off
    n_tail_samples = rng.binomial(tries, tail_prob)
    n_window_samples = tries - n_tail_samples

    # Sample from the window
    window_samples = rng.choice(window_bins, p=window_weights / window_weight_total, size=n_window_samples)
    if n_tail_samples == 0:
        return window_samples % steps  # wrap unwrapped bin indices into [0, steps)

    # Sample from tail using rejetion sampling
    tail_start = (window_start + window_size) - peak_position - 0.5
    tail_end = (window_start + steps) - peak_position - 0.5

    # The proposal density is proportional to 1/sin^2(pi*offset/steps) on
    # [tail_start, tail_end].  Its CDF is proportional to
    # cot(pi*tail_start/steps) - cot(pi*offset/steps), so we draw
    # cot(pi*offset/steps) uniformly between cot_start and cot_end and invert.
    cot_start = 1.0 / np.tan(np.pi * tail_start / steps)
    cot_end = 1.0 / np.tan(np.pi * (tail_end - steps) / steps)

    def weight_integral_over_bin(bin_offset):
        # Integral of the weight over the unit-width bin centred at bin_offset:
        #   (steps/pi) * (cot(A) - cot(B)),  A, B = pi * (bin_offset -+ 1/2) / steps,
        # written as (steps/pi) * sin(B - A) / (sin A sin B) with B - A = pi/steps,
        # a numerically stable form of the cotangent difference.
        sin_lo = np.sin(np.pi * (bin_offset - 0.5) / steps)
        sin_hi = np.sin(np.pi * (bin_offset + 0.5) / steps)
        return (steps / np.pi) * np.sin(np.pi / steps) / (sin_lo * sin_hi)

    def tail_inverse_cdf(quantiles):
        # Inverse CDF of the proposal: cot(pi*offset/steps) is uniform in
        # [cot_end, cot_start], so a quantile q maps to
        # cot = cot_start - q * (cot_start - cot_end); arccot is computed via
        # arctan2.
        cot_offset = cot_start - quantiles * (cot_start - cot_end)
        offset = (steps / np.pi) * np.arctan2(1.0, cot_offset)
        return np.floor(peak_position + offset + 0.5).astype(np.int64)

    def tail_acceptance_probability(candidate_bins):
        bin_offset = candidate_bins - peak_position
        # The weights are periodic in the offset with period `steps`. Bins just
        # before the window wraps around have offsets close to `steps`, where
        # sin(pi * offset / steps) is evaluated near pi and loses precision, so
        # shift those to the equivalent negative offset close to 0.
        bin_offset = np.where(bin_offset > steps / 2, bin_offset - steps, bin_offset)
        return weight(bin_offset) / weight_integral_over_bin(bin_offset)

    tail_samples = rejection_sample(rng, n_tail_samples, tail_inverse_cdf, tail_acceptance_probability)

    # Wrap unwrapped bin indices back into [0, steps).
    samples = np.concatenate([window_samples, tail_samples]) % steps

    # Window and tail samples were concatenated in two blocks; shuffle so the
    # output order is exchangeable like ordinary i.i.d. samples.
    rng.shuffle(samples)
    return samples
