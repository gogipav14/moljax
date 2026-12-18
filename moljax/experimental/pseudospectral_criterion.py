"""Dense pseudospectral criterion for small experimental operators.

The field-of-values disk test can abstain on a non-normal operator even when
its spectrum is well separated from zero. This module probes that gap with a
dense pseudospectral construction intended for validation-sized operators.

It samples ``sigma_min(z I - A)`` on a Cartesian grid. A union-find sweep
finds the first sampled level at which every eigenvalue seed belongs to one
connected component. The 1-Lipschitz property of the shifted smallest
singular value supplies a conservative grid-spacing correction to that
connectivity threshold. If the corrected threshold lies below
``sigma_min(A)``, a spectrum-enclosing pseudospectral component exists while
the origin remains outside it.

For levels in that window, a linear program constructs a normalized
polynomial on the sampled component. The bound is then evaluated on an explicit
continuous contour: the staircase boundary ``Gamma`` of the component's grid
cells, which encloses every eigenvalue. On each boundary edge the 1-Lipschitz
property bounds ``sigma_min(z I - A)`` from below through the true coarse
samples, and a Lipschitz bound on ``p`` covers the points between polynomial
    samples. The Cauchy integral then gives
``||p(A)**k|| <= L(Gamma) / (2 pi s_Gamma) * M_Gamma**k`` with the proven
resolvent floor ``s_Gamma`` and modulus bound ``M_Gamma``, and no Crouzeix
spectral-set constant. The SVD roundoff allowance uses an assumed
``8 n eps`` constant; polynomial evaluation uses explicit forward-error
margins. This is a floating-point certificate, not interval arithmetic. Its dense
resolvent-sampling cost is exposed because a certificate can cost more than
the Krylov solve it describes.

The resolvent-contour estimate follows Trefethen and Embree, *Spectra and
Pseudospectra* (Princeton, 2005), DOI 10.1515/9780691213101.  For the GMRES
interpretation and corrected extension of Oxford Technical Report 99/08, see
Embree, "How Descriptive are GMRES Convergence Bounds?", arXiv:2209.01231,
DOI 10.48550/arXiv.2209.01231; there is no SIAM J. Matrix Analysis and
Applications version of that report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, comb, fsum, log, pi
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import scipy.interpolate
import scipy.linalg
import scipy.ndimage
import scipy.optimize

from moljax._precision import require_x64

Matvec = Callable[[jax.Array], jax.Array]


@dataclass(frozen=True)
class PseudospectralCriterionResult:
    """Result of the dense, grid-resolved pseudospectral criterion.

    Given the certified contour bounds, ``predicted_iterations`` is an
    exact-arithmetic upper bound for full GMRES in the Euclidean norm for
    every right-hand side. It is a multiple of the polynomial degree.
    The constant coefficient is 1 and is not stored. ``polynomial_coefficients[j]``
    gives the real and imaginary parts of the coefficient of
    ``(z / polynomial_scale)**(j + 1)``.
    """

    certified: bool
    reason: str
    matrix_dimension: int
    epsilon_zero: float
    eps_connect_grid: float
    eps_connect_upper: float
    selected_epsilon: float | None
    polynomial_degree: int | None
    polynomial_envelope_epsilon: float | None
    polynomial_constraint_point_count: int | None
    polynomial_sampled_max_modulus: float | None
    polynomial_effective_rate: float | None
    polynomial_coefficients: tuple[tuple[float, float], ...]
    theorem_prefactor: float | None
    target_tolerance: float
    predicted_iterations: int | None
    component_grid_point_count: int | None
    contour_arc_length_grid: float | None
    contour_sigma_min_lower_bound: float | None
    contour_modulus_bound: float | None
    contour_modulus_bound_origin_only: float | None
    minimum_origin_only_contour_bound: float | None
    contour_edge_count: int | None
    polynomial_lipschitz_bound: float | None
    real_grid: tuple[float, ...]
    imag_grid: tuple[float, ...]
    sigma_min_grid: tuple[tuple[float, ...], ...]
    domain_real_min: float
    domain_real_max: float
    domain_imag_min: float
    domain_imag_max: float
    grid_points_per_axis: int
    grid_spacing_real: float
    grid_spacing_imag: float
    sigma_min_evaluations: int
    sigma_min_seconds: float
    polynomial_search_seconds: float
    polynomial_scale: float | None = None


@dataclass(frozen=True)
class _PolynomialCandidate:
    epsilon: float
    degree: int
    envelope_epsilon: float
    constraint_point_count: int
    sampled_max_modulus: float
    effective_rate: float
    coefficients: tuple[tuple[float, float], ...]
    scale: float
    prefactor: float
    predicted_iterations: int
    component_grid_point_count: int
    arc_length: float
    contour_sigma_min_lower_bound: float
    contour_modulus_bound: float
    contour_modulus_bound_origin_only: float
    contour_edge_count: int
    polynomial_lipschitz_bound: float


@dataclass(frozen=True)
class _PolynomialSearch:
    candidate: _PolynomialCandidate | None
    touched_domain_boundary: bool
    largest_boundary_envelope_epsilon: float | None
    minimum_origin_only_contour_bound: float | None
    invalid_contour: str | None = None


def materialize_dense_operator(matvec: Matvec, n: int) -> np.ndarray:
    """Materialize a real/complex linear action in the standard basis."""
    require_x64("dense pseudospectral operator materialization")
    if n < 1:
        raise ValueError("n must be positive")
    basis = jnp.eye(n, dtype=jnp.float64)
    actions = jax.jit(jax.vmap(matvec))(basis)
    return np.asarray(jax.block_until_ready(actions.T), dtype=np.complex128)


def _validated_square_matrix(matrix: np.ndarray) -> np.ndarray:
    square = np.asarray(matrix, dtype=np.complex128)
    if square.ndim != 2 or square.shape[0] != square.shape[1] or square.shape[0] == 0:
        raise ValueError("matrix must be a nonempty square array")
    if not np.all(np.isfinite(square)):
        raise ValueError("matrix must contain only finite values")
    return square


def dense_sigma_min(matrix: np.ndarray, point: complex) -> float:
    """Return ``sigma_min(point * I - matrix)`` for one dense matrix."""
    square = _validated_square_matrix(matrix)
    shifted = complex(point) * np.eye(square.shape[0], dtype=np.complex128) - square
    return float(scipy.linalg.svdvals(shifted, overwrite_a=True, check_finite=False)[-1])


def _domain_from_spectrum_extrema(
    real_min: float,
    real_max: float,
    imag_max_abs: float,
    padding_fraction: float,
    *,
    spectrum_relative: bool = False,
) -> tuple[float, float, float, float]:
    spectral_scale = max(abs(real_min), abs(real_max), imag_max_abs)
    # The all-zero spectrum already fails origin exclusion. Keep a
    # nondegenerate sampling box in that case.
    floor = spectral_scale if spectrum_relative and spectral_scale else 1.0
    real_span = max(real_max - real_min, floor)
    imag_extent = max(imag_max_abs, 0.25 * real_span)
    left = min(real_min - padding_fraction * real_span, -0.1 * real_span)
    right = real_max + padding_fraction * real_span
    imag_bound = (1.0 + padding_fraction) * imag_extent
    return left, right, -imag_bound, imag_bound


def _pseudospectral_domain(
    eigenvalues: np.ndarray,
    padding_fraction: float,
    *,
    spectrum_relative: bool = False,
) -> tuple[float, float, float, float]:
    return _domain_from_spectrum_extrema(
        float(np.min(eigenvalues.real)),
        float(np.max(eigenvalues.real)),
        float(np.max(np.abs(eigenvalues.imag))),
        padding_fraction,
        spectrum_relative=spectrum_relative,
    )


def _sample_sigma_min_grid(
    matrix: np.ndarray,
    real_grid: np.ndarray,
    imag_grid: np.ndarray,
) -> tuple[np.ndarray, int, float]:
    values = np.empty((imag_grid.size, real_grid.size), dtype=float)
    real_matrix = not np.any(matrix.imag)
    identity = np.eye(matrix.shape[0], dtype=np.complex128)

    def sample(point: complex) -> float:
        # NumPy's scalar LAPACK wrapper keeps constant workspace on current
        # SciPy/NumPy stacks.  Repeated SciPy calls and batched drivers retain
        # gigabytes over the refined fallback grids.  The minima agree to the
        # existing SVD backward-error allowance (3e-15 in the stress check).
        value = float(np.linalg.svd(point * identity - matrix, compute_uv=False)[-1])
        if not np.isfinite(value):
            raise np.linalg.LinAlgError("non-finite shifted singular value")
        return value

    started = perf_counter()
    evaluations = 0
    if real_matrix and np.allclose(imag_grid, -imag_grid[::-1], rtol=0.0, atol=1.0e-14):
        middle = imag_grid.size // 2
        for row in range(middle, imag_grid.size):
            for column, real in enumerate(real_grid):
                values[row, column] = sample(complex(real, imag_grid[row]))
                evaluations += 1
            mirror = imag_grid.size - 1 - row
            if mirror != row:
                values[mirror] = values[row]
    else:
        for row, imag in enumerate(imag_grid):
            for column, real in enumerate(real_grid):
                values[row, column] = sample(complex(real, imag))
                evaluations += 1
    return values, evaluations, perf_counter() - started


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, item: int) -> int:
        parent = int(self.parent[item])
        if parent != item:
            self.parent[item] = self.find(parent)
        return int(self.parent[item])

    def union(self, first: int, second: int) -> None:
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first == root_second:
            return
        if self.rank[root_first] < self.rank[root_second]:
            root_first, root_second = root_second, root_first
        self.parent[root_second] = root_first
        if self.rank[root_first] == self.rank[root_second]:
            self.rank[root_first] += 1


def _eigenvalue_seed_indices(
    real_grid: np.ndarray,
    imag_grid: np.ndarray,
    eigenvalues: np.ndarray,
) -> tuple[np.ndarray, float]:
    points = real_grid[None, :] + 1j * imag_grid[:, None]
    flat_points = points.ravel()
    seeds: list[int] = []
    maximum_distance = 0.0
    for eigenvalue in np.asarray(eigenvalues).ravel():
        seed = int(np.argmin(np.abs(flat_points - eigenvalue)))
        seeds.append(seed)
        maximum_distance = max(maximum_distance, float(abs(flat_points[seed] - eigenvalue)))
    return np.unique(np.asarray(seeds, dtype=int)), maximum_distance


def _grid_connectivity_threshold(
    sigma_min: np.ndarray,
    seeds: np.ndarray,
) -> float:
    """Connect eigenvalue seed nodes through sampled pseudospectral sublevels."""
    rows, columns = sigma_min.shape
    order = np.argsort(sigma_min.ravel(), kind="stable")
    active = np.zeros(rows * columns, dtype=bool)
    disjoint = _DisjointSet(rows * columns)
    seed_set = set(int(seed) for seed in seeds)
    active_seeds = 0
    for flat_index in order:
        flat = int(flat_index)
        active[flat] = True
        if flat in seed_set:
            active_seeds += 1
        row, column = divmod(flat, columns)
        for neighbor_row, neighbor_column in (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        ):
            if not (0 <= neighbor_row < rows and 0 <= neighbor_column < columns):
                continue
            neighbor = neighbor_row * columns + neighbor_column
            if active[neighbor]:
                disjoint.union(flat, neighbor)
        if active_seeds == seeds.size:
            first_root = disjoint.find(int(seeds[0]))
            if all(disjoint.find(int(seed)) == first_root for seed in seeds[1:]):
                return float(sigma_min.ravel()[flat])
    raise RuntimeError("eigenvalue seed components did not connect on the grid")


def _connected_component(
    sigma_min: np.ndarray,
    epsilon: float,
    seeds: np.ndarray,
) -> np.ndarray | None:
    component, _ = _connected_component_status(sigma_min, epsilon, seeds)
    return component


def _connected_component_status(
    sigma_min: np.ndarray,
    epsilon: float,
    seeds: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    """Return a seed component and distinguish disconnection from edge contact."""
    inside = sigma_min <= epsilon
    labels, _ = scipy.ndimage.label(
        inside,
        structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int),
    )
    seed_labels = np.unique(labels.ravel()[seeds])
    seed_labels = seed_labels[seed_labels != 0]
    if seed_labels.size != 1 or np.any(labels.ravel()[seeds] != seed_labels[0]):
        return None, "disconnected"
    component = labels == seed_labels[0]
    if (
        np.any(component[0])
        or np.any(component[-1])
        or np.any(component[:, 0])
        or np.any(component[:, -1])
    ):
        return None, "touches_domain_boundary"
    return component, "closed"


def _grid_boundary_arc_length(component: np.ndarray, dx: float, dy: float) -> float:
    padded = np.pad(component, 1, constant_values=False)
    horizontal_edges = np.count_nonzero(padded[1:, :] != padded[:-1, :])
    vertical_edges = np.count_nonzero(padded[:, 1:] != padded[:, :-1])
    return float(horizontal_edges * dx + vertical_edges * dy)


def _grid_boundary_edges(
    component: np.ndarray,
    real_grid: np.ndarray,
    imag_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the start and end points of the component's cell-boundary edges.

    Each grid point owns the rectangle of half-spacing around it. The union of
    the component's rectangles is a closed region whose boundary is these
    edges; it contains every point of the component, including each
    eigenvalue's nearest grid point and therefore the eigenvalue itself.
    """
    dx = float(real_grid[1] - real_grid[0])
    dy = float(imag_grid[1] - imag_grid[0])
    padded = np.pad(component, 1, constant_values=False)
    horizontal_rows, horizontal_columns = np.nonzero(padded[1:, :] != padded[:-1, :])
    horizontal_y = imag_grid[0] + (horizontal_rows - 0.5) * dy
    horizontal_x = real_grid[0] + (horizontal_columns - 1) * dx
    vertical_rows, vertical_columns = np.nonzero(padded[:, 1:] != padded[:, :-1])
    vertical_x = real_grid[0] + (vertical_columns - 0.5) * dx
    vertical_y = imag_grid[0] + (vertical_rows - 1) * dy
    starts = np.concatenate(
        [
            (horizontal_x - 0.5 * dx) + 1j * horizontal_y,
            vertical_x + 1j * (vertical_y - 0.5 * dy),
        ]
    )
    ends = np.concatenate(
        [
            (horizontal_x + 0.5 * dx) + 1j * horizontal_y,
            vertical_x + 1j * (vertical_y + 0.5 * dy),
        ]
    )
    return starts, ends


def _contour_sigma_min_lower_bound(
    starts: np.ndarray,
    ends: np.ndarray,
    sigma_min: np.ndarray,
    real_grid: np.ndarray,
    imag_grid: np.ndarray,
    sample_error: float,
) -> float:
    """Bound ``sigma_min(z I - A)`` from below on every point of every edge.

    ``sigma_min`` is 1-Lipschitz in ``z``, and the distance to a fixed sample
    is convex along a segment, so ``sigma(q) - max(|a - q|, |b - q|)`` bounds
    the whole edge ``[a, b]`` for any coarse sample ``q``. The best of the
    nearby samples is used, minus the SVD backward-error allowance.
    """
    middles = 0.5 * (starts + ends)
    dx = float(real_grid[1] - real_grid[0])
    dy = float(imag_grid[1] - imag_grid[0])
    nearest_columns = np.rint((middles.real - real_grid[0]) / dx).astype(int)
    nearest_rows = np.rint((middles.imag - imag_grid[0]) / dy).astype(int)
    best = np.full(starts.shape, -np.inf)
    for row_offset in (-1, 0, 1):
        for column_offset in (-1, 0, 1):
            rows = np.clip(nearest_rows + row_offset, 0, imag_grid.size - 1)
            columns = np.clip(nearest_columns + column_offset, 0, real_grid.size - 1)
            samples = real_grid[columns] + 1j * imag_grid[rows]
            reach = np.maximum(np.abs(starts - samples), np.abs(ends - samples))
            best = np.maximum(best, sigma_min[rows, columns] - reach)
    return float(np.min(best)) - sample_error


def _contour_modulus_bound(
    starts: np.ndarray,
    ends: np.ndarray,
    coefficients: tuple[tuple[float, float], ...],
    scale: float,
    absolute_slack: float = 1.0e-3,
    max_subdivisions: int = 1024,
    *,
    basis: str = "min",
) -> tuple[float, float]:
    """Bound ``max |p|`` on every point of every edge, not only at samples.

    ``p(z) = 1 + sum_k c_k (z / scale)**k``. On the disk of radius ``R`` that
    contains the contour, ``|p'| <= sum_k k |c_k| R**(k-1) / scale**k``. Each
    edge is sampled so that every point lies within ``h / (2 K)`` of a sample,
    and the Lipschitz term covers the gap.  At each sample, Horner evaluation
    is enclosed by ``gamma_{4n} sum_i |a_i| |z|**i`` for complex Horner.
    The absolute and translation sums, complex modulus, and final additions
    have separate upward allowances.  Rounded contour samples lie within
    ``16u (R_abs + |c|)`` of their intended locations; the Lipschitz remainder
    includes that displacement.  Both derivative enclosures, the edge length,
    and the final sum are inflated for their arithmetic rounding.  The origin
    derivative sum also includes an absolute allowance for gradual underflow.
    The scale must be finite and positive. The sample positions are those of
    the origin-only algorithm. Taking the pointwise
    minimum of the two valid sample bounds and the smaller derivative bound
    cannot exceed the origin-only contour bound with the same allowances.
    The private ``absolute_sum`` mode uses the former basis-selection rule
    with the current allowances, for comparisons of the two effects.
    Non-finite intermediate bounds fail closed to infinity.
    """
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be finite and positive")
    if basis not in ("min", "origin", "absolute_sum"):
        raise ValueError("basis must be 'min', 'origin' or 'absolute_sum'")
    complex_coefficients = np.array([real + 1j * imag for real, imag in coefficients])
    orders = np.arange(1, complex_coefficients.size + 1)
    degree = complex_coefficients.size
    unit_roundoff = float(np.finfo(np.float64).eps) / 2.0
    radius_abs = float(max(np.max(np.abs(starts)), np.max(np.abs(ends))))
    edge_length = float(np.max(np.abs(ends - starts)))
    # Keep the original grid: this estimate chooses K, while the inflated
    # derivative and edge length below bound the continuous contour.
    sampling_radius = radius_abs / scale
    sampling_lipschitz = float(
        np.sum(orders * np.abs(complex_coefficients) * sampling_radius ** (orders - 1)) / scale
    )
    center, translated, translation_errors, _ = _translate_polynomial_to_contour_center(
        starts,
        ends,
        complex_coefficients,
        scale,
    )
    point_allowance = np.nextafter(16.0 * unit_roundoff * (radius_abs + abs(center)), np.inf)
    # The enlarged radius covers rounded sample positions; gamma_{2n+8}
    # covers the nonnegative power/product/sum and division operations.
    radius = np.nextafter((radius_abs + point_allowance) / scale, np.inf)
    weights = orders * np.abs(complex_coefficients)
    powers = radius ** (orders - 1)
    subnormal = np.nextafter(0.0, 1.0)
    # Count n moduli, n powers, 2n products and one division. With at most
    # half a subnormal of absolute error per basic operation (one subnormal
    # for pow), allow two for each modulus before weighting. Addition loses
    # no bits to underflow. The maxima bound propagation through the product.
    power_error = np.nextafter(subnormal * np.max(powers, initial=1.0), np.inf)
    weight_error = np.nextafter(subnormal * np.max(weights, initial=1.0), np.inf)
    # (2n+2) covers the rounded modulus and its multiplication by k;
    # the two unweighted subnormals cover the final product and cross term.
    weighted_error = np.nextafter((2 * degree + 2) * power_error, np.inf)
    term_error = np.nextafter(fsum((weighted_error, weight_error, 2 * subnormal)), np.inf)
    sum_error = np.nextafter(degree * term_error, np.inf)
    underflow_error = np.nextafter(sum_error / scale, np.inf) + subnormal
    origin_lipschitz = np.nextafter(
        (float(np.sum(weights * powers) / scale) + underflow_error)
        * np.nextafter(1.0 + _roundoff_gamma(2 * degree + 8), np.inf),
        np.inf,
    )
    geometry_allowance = 32.0 * unit_roundoff * max(1.0, abs(center), radius_abs)
    centered_lipschitz = _centered_polynomial_derivative_bound(
        starts,
        ends,
        complex_coefficients,
        scale,
        extra_radius=point_allowance if geometry_allowance < point_allowance else 0.0,
    )
    # Both enclose the derivative on the complete contour.  The origin mode
    # keeps the same samples and allowances for a direct monotonicity check.
    lipschitz = origin_lipschitz if basis == "origin" else min(origin_lipschitz, centered_lipschitz)
    # Complex endpoint subtraction/modulus is covered by gamma_4.
    edge_up = np.nextafter(edge_length * np.nextafter(1.0 + _roundoff_gamma(4), np.inf), np.inf)
    sampling_need = sampling_lipschitz * edge_length / (2.0 * absolute_slack)
    if not np.all(np.isfinite((sampling_need, origin_lipschitz, edge_up))):
        return float("inf"), float("inf")
    subdivisions = int(
        min(
            max(8, ceil(sampling_need)),
            max_subdivisions,
        )
    )
    fractions = np.linspace(0.0, 1.0, subdivisions + 1)
    points = starts[:, None] + fractions[None, :] * (ends - starts)[:, None]
    all_coefficients = np.concatenate((np.ones(1, dtype=np.complex128), complex_coefficients))
    scaled = points / scale
    origin_upper, origin_absolute_sum, _ = _horner_modulus_upper(
        scaled,
        all_coefficients,
    )
    centered_scaled = (points - center) / scale
    centered_upper, centered_absolute_sum, _ = _horner_modulus_upper(
        centered_scaled,
        translated,
        coefficient_errors=translation_errors,
    )
    # Both upper bounds cover each intended sample after the point allowance;
    # their pointwise minimum is the tighter valid enclosure.
    if basis == "origin":
        sampled_upper = origin_upper
    elif basis == "absolute_sum":
        sampled_upper = np.where(
            centered_absolute_sum < origin_absolute_sum, centered_upper, origin_upper
        )
    else:
        sampled_upper = np.minimum(origin_upper, centered_upper)
    sampled = float(np.max(sampled_upper))
    # gamma_4 covers the remainder product and the final addition.
    bound = np.nextafter(
        (sampled + lipschitz * (edge_up / (2.0 * subdivisions) + point_allowance))
        * np.nextafter(1.0 + _roundoff_gamma(4), np.inf),
        np.inf,
    )
    return float(bound), lipschitz


def _roundoff_gamma(operation_count: int) -> float:
    """Return ``gamma_n = n u / (1 - n u)`` or infinity if unavailable."""
    unit_roundoff = float(np.finfo(np.float64).eps) / 2.0
    product = operation_count * unit_roundoff
    if product >= 1.0:
        return float("inf")
    return product / (1.0 - product)


class _CentredArithmeticOutOfRange(ArithmeticError):
    """The normal-range model for centred arithmetic does not apply."""


def _checked_centred_result(
    value: complex | float, left: complex | float, right: complex | float
) -> complex | float:
    """Reject an actual tiny product, quotient or power of nonzero operands."""
    if not np.isfinite(value) or (left != 0 and right != 0 and abs(value) < np.ldexp(1.0, -1000)):
        raise _CentredArithmeticOutOfRange
    return value


def _translate_polynomial_to_contour_center(
    starts: np.ndarray,
    ends: np.ndarray,
    coefficients: np.ndarray,
    scale: float,
) -> tuple[complex, np.ndarray, np.ndarray, float]:
    """Translate ``p(z)`` to the contour centre with coefficient enclosures.

    The operation allowance counts complex products, powers, binomial-factor
    products, and summation for every translated coefficient; it is not merely
    a summation allowance.  The returned componentwise errors enclose the
    floating-point binomial translation under the standard round-to-nearest
    model.  Every explicit multiplication, division and power with nonzero
    operands is checked against the normal range; an actual tiny result makes
    the centred path return infinity.
    """
    degree = int(coefficients.size)
    all_coefficients = np.concatenate((np.ones(1, dtype=np.complex128), coefficients))
    points = np.concatenate((starts, ends))
    real_min = float(np.min(points.real))
    real_max = float(np.max(points.real))
    imag_min = float(np.min(points.imag))
    imag_max = float(np.max(points.imag))
    real_sum = real_min + real_max
    imag_sum = imag_min + imag_max
    center = complex(0.5 * real_sum, 0.5 * imag_sum)
    unit_roundoff = float(np.finfo(np.float64).eps) / 2.0
    geometry_scale = max(1.0, abs(center), float(np.max(np.abs(points))))
    geometry_unit = 32.0 * unit_roundoff
    geometry_allowance = geometry_unit * geometry_scale
    centered_radius = np.nextafter(
        float(np.max(np.abs(points - center))) + geometry_allowance,
        np.inf,
    )
    try:
        _checked_centred_result(center.real, 0.5, real_sum)
        _checked_centred_result(center.imag, 0.5, imag_sum)
        _checked_centred_result(geometry_unit, 32.0, unit_roundoff)
        _checked_centred_result(geometry_allowance, geometry_unit, geometry_scale)
        normalized_center = _checked_centred_result(center / scale, center, scale)

        # A complex multiply/add uses several real operations.  This deliberately
        # generous count covers powers, products, binomial-factor conversion, and
        # summation for all degree <= 40 fits used by the study.
        gamma = _roundoff_gamma(32 * (degree + 1) ** 2)
        translated_coefficients: list[complex] = []
        translation_errors: list[float] = []
        for shifted_order in range(degree + 1):
            translated_terms = []
            for origin_order in range(shifted_order, degree + 1):
                coefficient = all_coefficients[origin_order]
                binomial = comb(origin_order, shifted_order)
                first = _checked_centred_result(coefficient * binomial, coefficient, binomial)
                exponent = origin_order - shifted_order
                power = _checked_centred_result(
                    normalized_center**exponent, normalized_center, exponent
                )
                translated_terms.append(_checked_centred_result(first * power, first, power))
            translated = sum(translated_terms, 0.0j)
            absolute_sum = fsum(abs(term) for term in translated_terms)
            translated_coefficients.append(translated)
            translation_errors.append(
                float(
                    np.nextafter(
                        _checked_centred_result(gamma * absolute_sum, gamma, absolute_sum), np.inf
                    )
                )
            )
        return (
            center,
            np.asarray(translated_coefficients, dtype=np.complex128),
            np.asarray(translation_errors, dtype=np.float64),
            centered_radius,
        )
    except _CentredArithmeticOutOfRange:
        return (
            center,
            np.full(degree + 1, complex(np.nan, np.nan)),
            np.full(degree + 1, np.inf),
            centered_radius,
        )


def _horner_modulus_upper(
    points: np.ndarray,
    coefficients: np.ndarray,
    *,
    coefficient_errors: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enclose ``|p(z)|`` for ascending coefficients evaluated by Horner.

    Each complex Horner step is ``fl(fl(s*z) + a)``.  Complex multiplication
    has relative error at most ``sqrt(5)u`` (Brent, Percival and Zimmermann,
    Math. Comp. 76 (2007), 1469--1481); Higham's Lemma 3.5 also gives the
    sufficient ``sqrt(2) gamma_2`` bound.  Complex addition contributes at
    most ``u``.  Since ``(1 + sqrt(5)u)(1 + u) <= (1 + u)**4``, Higham's
    Lemma 3.1 gives ``|fl(p(z)) - p(z)| <= gamma_{4n} sum_i |a_i| |z|**i``
    over ``n`` steps (Higham, *Accuracy and Stability of Numerical Algorithms*,
    2nd ed., Sections 3.1, 3.6, 5.1).  The real Horner absolute and
    translation sums use at most ``3n+1`` rounded operations, covered by
    ``gamma_{4n}`` for ``n >= 1``.  A final ``gamma_4`` covers complex
    modulus and the two additions.  Gradual underflow contributes at most
    ``8n * 2**-1074 * sum_{k=0}**n |z|**k`` in absolute error.  Overflow
    fails closed to infinity; the underflow term covers subnormal results.
    If coefficients themselves are enclosed, their propagated uncertainty is
    added separately.  The result fails closed to infinity on non-finite data.
    """
    degree = int(coefficients.size - 1)
    if coefficient_errors is None:
        coefficient_errors = np.zeros(coefficients.size, dtype=np.float64)
    values = np.full(points.shape, coefficients[-1], dtype=np.complex128)
    absolute_sum = np.full(points.shape, abs(coefficients[-1]), dtype=np.float64)
    translation_sum = np.full(points.shape, coefficient_errors[-1], dtype=np.float64)
    point_modulus = np.abs(points)
    for coefficient, coefficient_error in zip(
        coefficients[-2::-1],
        coefficient_errors[-2::-1],
        strict=True,
    ):
        values = values * points + coefficient
        absolute_sum = absolute_sum * point_modulus + abs(coefficient)
        translation_sum = translation_sum * point_modulus + coefficient_error
    gamma = _roundoff_gamma(4 * degree)
    inflation = np.nextafter(1.0 + gamma, np.inf)
    absolute_sum_upper = np.nextafter(absolute_sum * inflation, np.inf)
    translation_sum_upper = np.nextafter(translation_sum * inflation, np.inf)
    geometric_sum = np.ones(points.shape, dtype=np.float64)
    for _ in range(degree):
        geometric_sum = geometric_sum * point_modulus + 1.0
    # gamma_{4n} encloses the real geometric recurrence; eight subnormals per
    # complex Horner step cover gradual underflow in its products and sums.
    geometric_sum_upper = np.nextafter(geometric_sum * inflation, np.inf)
    underflow_error = np.nextafter(
        (8.0 * degree * np.nextafter(0.0, 1.0)) * geometric_sum_upper,
        np.inf,
    )
    evaluation_error = np.nextafter(gamma * absolute_sum_upper + underflow_error, np.inf)
    upper = np.nextafter(
        (np.abs(values) + evaluation_error + translation_sum_upper)
        * np.nextafter(1.0 + _roundoff_gamma(4), np.inf),
        np.inf,
    )
    finite = (
        np.isfinite(upper)
        & np.isfinite(absolute_sum_upper)
        & np.isfinite(evaluation_error)
        & np.isfinite(translation_sum_upper)
    )
    return (
        np.where(finite, upper, np.inf),
        np.where(finite, absolute_sum_upper, np.inf),
        np.where(finite, evaluation_error, np.inf),
    )


def _centered_polynomial_derivative_bound(
    starts: np.ndarray,
    ends: np.ndarray,
    coefficients: np.ndarray,
    scale: float,
    *,
    extra_radius: float = 0.0,
) -> float:
    """Bound ``max |p'|`` after translating the polynomial to the contour.

    If ``p(z) = sum_j a_j (z / scale)**j`` and ``z = c + w``, then
    ``p(c + w) = sum_j b_j (w / scale)**j``.  On the contour-enclosing disk
    ``|w| <= R_c``, the triangle inequality gives
    ``|p'| <= sum_j j |b_j| (R_c / scale)**(j-1) / scale``.

    The coefficients are translated with the binomial identity.  The returned
    enclosure adds a standard floating-point ``gamma_n`` allowance to every
    translated coefficient and to the final nonnegative sum.  Under the usual
    IEEE round-to-nearest model, this covers the conversion error.  Every
    explicit multiplication, division and power with nonzero operands is
    checked against the normal range; an actual tiny result returns infinity.
    Any non-finite intermediate also fails closed to infinity.  The radius includes all edge
    endpoints; convexity of distance along a segment then includes every
    contour sample and every between-sample point as well.
    """
    degree = int(coefficients.size)
    if degree == 0:
        return 0.0
    _, translated, translation_errors, centered_radius = _translate_polynomial_to_contour_center(
        starts,
        ends,
        coefficients,
        scale,
    )
    if not np.all(np.isfinite(translated)) or not np.all(np.isfinite(translation_errors)):
        return float("inf")
    try:
        radius = centered_radius + extra_radius
        normalized_radius = np.nextafter(
            _checked_centred_result(radius / scale, radius, scale), np.inf
        )
        gamma = _roundoff_gamma(32 * (degree + 1) ** 2)
        derivative_terms: list[float] = []
        for shifted_order in range(1, degree + 1):
            coefficient_upper = np.nextafter(
                abs(translated[shifted_order]) + translation_errors[shifted_order],
                np.inf,
            )
            first = _checked_centred_result(
                shifted_order * coefficient_upper, shifted_order, coefficient_upper
            )
            exponent = shifted_order - 1
            power = _checked_centred_result(
                normalized_radius**exponent, normalized_radius, exponent
            )
            product = _checked_centred_result(first * power, first, power)
            derivative_terms.append(_checked_centred_result(product / scale, product, scale))
        bound = fsum(derivative_terms)
        return float(
            np.nextafter(_checked_centred_result(bound * (1.0 + gamma), bound, 1.0 + gamma), np.inf)
        )
    except _CentredArithmeticOutOfRange:
        return float("inf")


def _fit_polynomial(
    points: np.ndarray,
    degree: int,
    *,
    spectrum_relative: bool = False,
) -> tuple[float, float, tuple[tuple[float, float], ...], float] | None:
    """Minimize a square-envelope surrogate and report its sampled max modulus.

    The sampled maximum is only a search heuristic. It says nothing about the
    points between samples; the certificate uses ``_contour_modulus_bound``.
    """
    max_point = float(np.max(np.abs(points)))
    scale = max_point if spectrum_relative and max_point else max(max_point, 1.0)
    powers = np.column_stack([(points / scale) ** order for order in range(1, degree + 1)])
    real = powers.real
    imag = powers.imag
    minus_one = -np.ones((points.size, 1))
    constraints = np.block(
        [
            [real, -imag, minus_one],
            [-real, imag, minus_one],
            [imag, real, minus_one],
            [-imag, -real, minus_one],
        ]
    )
    bounds = [(None, None)] * (2 * degree) + [(0.0, None)]
    objective = np.zeros(2 * degree + 1)
    objective[-1] = 1.0
    right_hand_side = np.concatenate(
        [
            -np.ones(points.size),
            np.ones(points.size),
            np.zeros(points.size),
            np.zeros(points.size),
        ]
    )
    result = scipy.optimize.linprog(
        objective,
        A_ub=constraints,
        b_ub=right_hand_side,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        return None
    coefficients = result.x[:degree] + 1j * result.x[degree : 2 * degree]
    polynomial = 1.0 + powers @ coefficients
    maximum = float(np.max(np.abs(polynomial)))
    effective_rate = maximum ** (1.0 / degree)
    serialized = tuple((float(value.real), float(value.imag)) for value in coefficients)
    return maximum, effective_rate, serialized, scale


def _predicted_iterations(
    prefactor: float,
    block_factor: float,
    degree: int,
    tolerance: float,
) -> int | None:
    if not 0.0 <= block_factor < 1.0 or not 0.0 < prefactor < float("inf"):
        return None
    if prefactor <= tolerance:
        return 0
    if block_factor == 0.0:
        return degree
    blocks = max(0, ceil((log(tolerance) - log(prefactor)) / log(block_factor)))
    return degree * blocks


def _search_polynomial_certificate(
    sigma_min: np.ndarray,
    real_grid: np.ndarray,
    imag_grid: np.ndarray,
    eigenvalues: np.ndarray,
    eps_connect_upper: float,
    epsilon_zero: float,
    target_tolerance: float,
    polynomial_degrees: tuple[int, ...],
    epsilon_samples: int,
    sample_error: float,
    max_constraint_points: int | None = None,
    *,
    spectrum_relative: bool = False,
) -> _PolynomialSearch:
    dx = float(real_grid[1] - real_grid[0])
    dy = float(imag_grid[1] - imag_grid[0])
    interpolation_allowance = 0.5 * float(np.hypot(dx, dy))
    fine_real = np.linspace(real_grid[0], real_grid[-1], 2 * real_grid.size - 1)
    fine_imag = np.linspace(imag_grid[0], imag_grid[-1], 2 * imag_grid.size - 1)
    fine_points = fine_real[None, :] + 1j * fine_imag[:, None]
    fine_mesh = np.stack(
        np.meshgrid(fine_imag, fine_real, indexing="ij"),
        axis=-1,
    )
    interpolator = scipy.interpolate.RegularGridInterpolator(
        (imag_grid, real_grid),
        sigma_min,
        method="linear",
        bounds_error=True,
    )
    fine_sigma_min = interpolator(fine_mesh)
    fine_seeds, _ = _eigenvalue_seed_indices(fine_real, fine_imag, eigenvalues)
    gap = epsilon_zero - eps_connect_upper
    if gap <= 0.0:
        return _PolynomialSearch(None, False, None, None)
    candidates: list[_PolynomialCandidate] = []
    minimum_origin_only: float | None = None
    touched_domain_boundary = False
    boundary_envelope_epsilons: list[float] = []
    fractions = np.linspace(0.15, 0.9, epsilon_samples)
    invalid_contour = None
    for fraction in fractions:
        epsilon = eps_connect_upper + float(fraction) * gap
        envelope_epsilon = epsilon + interpolation_allowance
        if envelope_epsilon >= epsilon_zero:
            continue
        component, component_status = _connected_component_status(
            fine_sigma_min,
            epsilon,
            fine_seeds,
        )
        if component is None:
            if component_status == "touches_domain_boundary":
                touched_domain_boundary = True
                boundary_envelope_epsilons.append(envelope_epsilon)
            continue
        envelope, envelope_status = _connected_component_status(
            fine_sigma_min,
            envelope_epsilon,
            fine_seeds,
        )
        if envelope is None:
            if envelope_status == "touches_domain_boundary":
                touched_domain_boundary = True
                boundary_envelope_epsilons.append(envelope_epsilon)
            continue
        points = fine_points[envelope]
        arc_length = _grid_boundary_arc_length(component, 0.5 * dx, 0.5 * dy)
        starts, ends = _grid_boundary_edges(component, fine_real, fine_imag)
        contour_floor = _contour_sigma_min_lower_bound(
            starts,
            ends,
            sigma_min,
            real_grid,
            imag_grid,
            sample_error,
        )
        if not 0.0 < contour_floor < float("inf"):
            if not np.isfinite(contour_floor):
                invalid_contour = "nonfinite_contour_floor"
            continue
        # Cauchy's integral over Gamma gives the Trefethen-type bound
        # L(Gamma) / (2 pi min_Gamma sigma_min).  The resolvent floor is
        # proven on the whole contour, not assumed from the level epsilon.  A
        # Crouzeix constant belongs to functional calculus over W(A), not here.
        prefactor = arc_length / (2.0 * pi * contour_floor)
        if not 0.0 < prefactor < float("inf"):
            invalid_contour = "invalid_contour_prefactor"
            continue
        for degree in polynomial_degrees:
            constraint_limit = max_constraint_points
            if constraint_limit is None and degree > 20:
                # Degrees through 20 retain every old constraint, preserving
                # all pre-tightening candidates exactly.  Higher degrees are
                # new to the resolution study.  Their fit is only a search
                # heuristic, so a deterministic spread is sufficient; every
                # candidate still faces the complete contour certificate.
                constraint_limit = 4096
            fit_points = points
            if constraint_limit is not None and points.size > constraint_limit:
                indices = np.linspace(
                    0,
                    points.size - 1,
                    constraint_limit,
                    dtype=int,
                )
                fit_points = points[indices]
            fitted = _fit_polynomial(
                fit_points, degree, spectrum_relative=spectrum_relative
            )
            if fitted is None:
                continue
            maximum, _, coefficients, scale = fitted
            contour_maximum, lipschitz = _contour_modulus_bound(
                starts,
                ends,
                coefficients,
                scale,
            )
            origin_only, _ = _contour_modulus_bound(
                starts, ends, coefficients, scale, basis="origin"
            )
            minimum_origin_only = (
                origin_only
                if minimum_origin_only is None
                else min(minimum_origin_only, origin_only)
            )
            if not contour_maximum < 1.0:
                continue
            effective_rate = contour_maximum ** (1.0 / degree)
            predicted = _predicted_iterations(
                prefactor,
                contour_maximum,
                degree,
                target_tolerance,
            )
            if predicted is None:
                continue
            candidates.append(
                _PolynomialCandidate(
                    epsilon=epsilon,
                    degree=degree,
                    envelope_epsilon=envelope_epsilon,
                    constraint_point_count=fit_points.size,
                    sampled_max_modulus=maximum,
                    effective_rate=effective_rate,
                    coefficients=coefficients,
                    scale=scale,
                    prefactor=prefactor,
                    predicted_iterations=predicted,
                    component_grid_point_count=int(np.count_nonzero(component)),
                    arc_length=arc_length,
                    contour_sigma_min_lower_bound=contour_floor,
                    contour_modulus_bound=contour_maximum,
                    contour_modulus_bound_origin_only=origin_only,
                    contour_edge_count=int(starts.size),
                    polynomial_lipschitz_bound=lipschitz,
                )
            )
    if not candidates:
        return _PolynomialSearch(
            None,
            touched_domain_boundary,
            max(boundary_envelope_epsilons, default=None),
            minimum_origin_only,
            invalid_contour,
        )
    candidate = min(
        candidates,
        key=lambda item: (
            item.predicted_iterations,
            item.effective_rate,
            item.degree,
        ),
    )
    return _PolynomialSearch(
        candidate,
        touched_domain_boundary,
        max(boundary_envelope_epsilons, default=None),
        minimum_origin_only,
    )


def _numerical_range_outer_domain(
    matrix: np.ndarray,
    epsilon: float,
) -> tuple[float, float, float, float]:
    """Bound ``W(A) + D(0, epsilon)`` by an exact-support outer rectangle.

    The four sides are dense Hermitian support solves in the real and
    imaginary coordinate directions, so their rectangle is an outer support
    polygon for ``W(A)``.  For every unit vector ``x``, choosing a right
    singular vector of ``z I - A`` gives
    ``sigma_min(z I - A) >= dist(z, W(A))``.  Consequently
    ``sigma_epsilon(A)`` lies in ``W(A) + D(0, epsilon)`` and therefore in
    this rectangle expanded by ``epsilon``.
    """
    hermitian_real = 0.5 * (matrix + matrix.conj().T)
    hermitian_imag = (matrix - matrix.conj().T) / (2.0j)
    real_support = scipy.linalg.eigvalsh(hermitian_real, check_finite=False)
    imag_support = scipy.linalg.eigvalsh(hermitian_imag, check_finite=False)
    support_scale = max(
        1.0,
        float(np.max(np.abs(real_support))),
        float(np.max(np.abs(imag_support))),
        abs(epsilon),
    )
    allowance = 64.0 * matrix.shape[0] * np.finfo(np.float64).eps * support_scale
    expanded = float(np.nextafter(epsilon + allowance, np.inf))
    return (
        float(np.nextafter(real_support[0] - expanded, -np.inf)),
        float(np.nextafter(real_support[-1] + expanded, np.inf)),
        float(np.nextafter(imag_support[0] - expanded, -np.inf)),
        float(np.nextafter(imag_support[-1] + expanded, np.inf)),
    )


def _expanded_domain_grid(
    original_domain: tuple[float, float, float, float],
    outer_domain: tuple[float, float, float, float],
    original_dx: float,
    original_dy: float,
    original_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Union two domains without increasing either original grid spacing."""
    real_min = min(original_domain[0], outer_domain[0])
    real_max = max(original_domain[1], outer_domain[1])
    imag_min = min(original_domain[2], outer_domain[2])
    imag_max = max(original_domain[3], outer_domain[3])
    count = max(
        original_count,
        ceil((real_max - real_min) / original_dx) + 1,
        ceil((imag_max - imag_min) / original_dy) + 1,
    )
    if count % 2 == 0:
        count += 1
    return np.linspace(real_min, real_max, count), np.linspace(imag_min, imag_max, count)


def _sigma_min_evaluation_count(
    matrix: np.ndarray,
    real_grid: np.ndarray,
    imag_grid: np.ndarray,
) -> int:
    real_matrix = not np.any(matrix.imag)
    symmetric_imaginary_grid = np.allclose(
        imag_grid,
        -imag_grid[::-1],
        rtol=0.0,
        atol=1.0e-14,
    )
    if real_matrix and symmetric_imaginary_grid:
        return int(real_grid.size * (imag_grid.size // 2 + 1))
    return int(real_grid.size * imag_grid.size)


def _sampling_abstention(dimension: int, tolerance: float) -> PseudospectralCriterionResult:
    return PseudospectralCriterionResult(
        certified=False,
        reason="sigma_min_sampling_failed",
        matrix_dimension=dimension,
        epsilon_zero=0.0,
        eps_connect_grid=float("inf"),
        eps_connect_upper=float("inf"),
        selected_epsilon=None,
        polynomial_degree=None,
        polynomial_envelope_epsilon=None,
        polynomial_constraint_point_count=None,
        polynomial_sampled_max_modulus=None,
        polynomial_effective_rate=None,
        polynomial_coefficients=(),
        theorem_prefactor=None,
        target_tolerance=tolerance,
        predicted_iterations=None,
        component_grid_point_count=None,
        contour_arc_length_grid=None,
        contour_sigma_min_lower_bound=None,
        contour_modulus_bound=None,
        contour_modulus_bound_origin_only=None,
        minimum_origin_only_contour_bound=None,
        contour_edge_count=None,
        polynomial_lipschitz_bound=None,
        real_grid=(),
        imag_grid=(),
        sigma_min_grid=(),
        domain_real_min=0.0,
        domain_real_max=0.0,
        domain_imag_min=0.0,
        domain_imag_max=0.0,
        grid_points_per_axis=0,
        grid_spacing_real=0.0,
        grid_spacing_imag=0.0,
        sigma_min_evaluations=0,
        sigma_min_seconds=0.0,
        polynomial_search_seconds=0.0,
    )


def assess_dense_pseudospectral_criterion(
    matrix: np.ndarray,
    *,
    grid_points_per_axis: int = 61,
    domain_padding_fraction: float = 0.75,
    polynomial_degrees: tuple[int, ...] = (4, 8, 12, 16, 20),
    epsilon_samples: int = 6,
    target_tolerance: float = 1.0e-8,
    spectrum_relative_domain: bool = False,
) -> PseudospectralCriterionResult:
    """Assess one small dense operator with a pseudospectral criterion.

    With ``spectrum_relative_domain=True``, the sampling box and the polynomial
    fit scale follow the spectrum rather than a fixed unit floor.
    """
    require_x64("dense pseudospectral criterion")
    square = _validated_square_matrix(matrix)
    if grid_points_per_axis < 5 or grid_points_per_axis % 2 == 0:
        raise ValueError("grid_points_per_axis must be an odd integer of at least 5")
    if domain_padding_fraction <= 0.0:
        raise ValueError("domain_padding_fraction must be positive")
    if not polynomial_degrees or min(polynomial_degrees) < 1:
        raise ValueError("polynomial_degrees must contain positive values")
    if epsilon_samples < 1:
        raise ValueError("epsilon_samples must be positive")
    if not 0.0 < target_tolerance < 1.0:
        raise ValueError("target_tolerance must lie in (0, 1)")

    try:
        eigenvalues = scipy.linalg.eigvals(square, check_finite=False)
        real_min, real_max, imag_min, imag_max = _pseudospectral_domain(
            eigenvalues,
            domain_padding_fraction,
            spectrum_relative=spectrum_relative_domain,
        )
        original_domain = (real_min, real_max, imag_min, imag_max)
        real_grid = np.linspace(real_min, real_max, grid_points_per_axis)
        imag_grid = np.linspace(imag_min, imag_max, grid_points_per_axis)
        sigma_min, evaluations, sigma_seconds = _sample_sigma_min_grid(
            square,
            real_grid,
            imag_grid,
        )
    except np.linalg.LinAlgError:
        return _sampling_abstention(square.shape[0], target_tolerance)
    seeds, maximum_seed_distance = _eigenvalue_seed_indices(
        real_grid,
        imag_grid,
        eigenvalues,
    )
    eps_connect_grid = _grid_connectivity_threshold(sigma_min, seeds)
    dx = float(real_grid[1] - real_grid[0])
    dy = float(imag_grid[1] - imag_grid[0])
    eps_connect_upper = max(
        eps_connect_grid + 0.5 * max(dx, dy),
        maximum_seed_distance,
    )
    try:
        epsilon_zero = dense_sigma_min(square, 0.0)
        operator_norm = float(scipy.linalg.svdvals(square, check_finite=False)[0])
    except np.linalg.LinAlgError:
        return _sampling_abstention(square.shape[0], target_tolerance)

    if not np.isfinite(epsilon_zero) or not np.isfinite(operator_norm):
        return _sampling_abstention(square.shape[0], target_tolerance)

    def sample_error_for_grid(real_values: np.ndarray, imag_values: np.ndarray) -> float:
        # Backward-error allowance for each sampled sigma_min(z I - A).
        largest_shift = float(np.max(np.abs(real_values))) + float(np.max(np.abs(imag_values)))
        return (
            8.0
            * square.shape[0]
            * float(np.finfo(np.float64).eps)
            * (operator_norm + largest_shift)
        )

    sample_error = sample_error_for_grid(real_grid, imag_grid)
    search_started = perf_counter()
    search = _search_polynomial_certificate(
        sigma_min,
        real_grid,
        imag_grid,
        eigenvalues,
        eps_connect_upper,
        epsilon_zero,
        target_tolerance,
        polynomial_degrees,
        epsilon_samples,
        sample_error,
        spectrum_relative=spectrum_relative_domain,
    )
    search_seconds = perf_counter() - search_started
    candidate = search.candidate
    total_evaluations = evaluations
    total_sigma_seconds = sigma_seconds
    fallback_reason: str | None = None

    # A sampled component that touches the eigenvalue-padded box may be a
    # domain artefact rather than a geometric obstruction.  Retry once on an
    # outer-support box for W(A) + D(0, epsilon_env).  The singular-value
    # inequality sigma_min(z I - A) >= dist(z, W(A)) proves that this enlarged
    # box contains every pseudospectral component searched here.  Existing
    # certificates never enter this path, so the fallback is monotone.
    if candidate is None and eps_connect_upper < epsilon_zero and search.touched_domain_boundary:
        epsilon_env = float(np.nextafter(epsilon_zero + sample_error, np.inf))
        outer_domain = _numerical_range_outer_domain(square, epsilon_env)
        expanded_real, expanded_imag = _expanded_domain_grid(
            original_domain,
            outer_domain,
            dx,
            dy,
            grid_points_per_axis,
        )
        fallback_evaluations = _sigma_min_evaluation_count(
            square,
            expanded_real,
            expanded_imag,
        )
        seconds_per_evaluation = sigma_seconds / max(evaluations, 1)
        estimated_total_seconds = sigma_seconds + fallback_evaluations * seconds_per_evaluation
        if estimated_total_seconds <= 4.0 * 60.0 * 60.0:
            try:
                fallback_sigma, fallback_count, fallback_seconds = _sample_sigma_min_grid(
                    square,
                    expanded_real,
                    expanded_imag,
                )
            except np.linalg.LinAlgError:
                return _sampling_abstention(square.shape[0], target_tolerance)
            fallback_seeds, fallback_seed_distance = _eigenvalue_seed_indices(
                expanded_real,
                expanded_imag,
                eigenvalues,
            )
            fallback_eps_grid = _grid_connectivity_threshold(
                fallback_sigma,
                fallback_seeds,
            )
            fallback_dx = float(expanded_real[1] - expanded_real[0])
            fallback_dy = float(expanded_imag[1] - expanded_imag[0])
            fallback_eps_upper = max(
                fallback_eps_grid + 0.5 * max(fallback_dx, fallback_dy),
                fallback_seed_distance,
            )
            fallback_sample_error = sample_error_for_grid(expanded_real, expanded_imag)
            fallback_search_started = perf_counter()
            fallback_search = _search_polynomial_certificate(
                fallback_sigma,
                expanded_real,
                expanded_imag,
                eigenvalues,
                fallback_eps_upper,
                epsilon_zero,
                target_tolerance,
                polynomial_degrees,
                epsilon_samples,
                fallback_sample_error,
                max_constraint_points=4096,
                spectrum_relative=spectrum_relative_domain,
            )
            search_seconds += perf_counter() - fallback_search_started
            total_evaluations += fallback_count
            total_sigma_seconds += fallback_seconds
            real_grid = expanded_real
            imag_grid = expanded_imag
            sigma_min = fallback_sigma
            seeds = fallback_seeds
            eps_connect_grid = fallback_eps_grid
            eps_connect_upper = fallback_eps_upper
            dx = fallback_dx
            dy = fallback_dy
            sample_error = fallback_sample_error
            search = fallback_search
            candidate = fallback_search.candidate
            real_min = float(real_grid[0])
            real_max = float(real_grid[-1])
            imag_min = float(imag_grid[0])
            imag_max = float(imag_grid[-1])
            if candidate is None and fallback_search.touched_domain_boundary:
                fallback_reason = (
                    "the component or fitting envelope touches the exact-support "
                    "fallback domain boundary"
                )
        else:
            fallback_reason = (
                "the component or fitting envelope touches the padded domain; "
                "the exact-support fallback exceeds the four-hour estimated cap"
            )
    if eps_connect_upper >= epsilon_zero:
        certified = False
        reason = "spectrum connectivity reaches the origin-exclusion threshold"
    elif candidate is None:
        certified = False
        reason = search.invalid_contour or fallback_reason or (
            "the connected window has no polynomial with a proven contour bound below one"
        )
    else:
        certified = True
        reason = "connected pseudospectral window excludes the origin"

    return PseudospectralCriterionResult(
        certified=certified,
        reason=reason,
        matrix_dimension=square.shape[0],
        epsilon_zero=epsilon_zero,
        eps_connect_grid=eps_connect_grid,
        eps_connect_upper=eps_connect_upper,
        selected_epsilon=None if candidate is None else candidate.epsilon,
        polynomial_degree=None if candidate is None else candidate.degree,
        polynomial_envelope_epsilon=(None if candidate is None else candidate.envelope_epsilon),
        polynomial_constraint_point_count=(
            None if candidate is None else candidate.constraint_point_count
        ),
        polynomial_sampled_max_modulus=(
            None if candidate is None else candidate.sampled_max_modulus
        ),
        polynomial_effective_rate=None if candidate is None else candidate.effective_rate,
        polynomial_coefficients=() if candidate is None else candidate.coefficients,
        theorem_prefactor=None if candidate is None else candidate.prefactor,
        target_tolerance=target_tolerance,
        predicted_iterations=None if candidate is None else candidate.predicted_iterations,
        component_grid_point_count=(
            None if candidate is None else candidate.component_grid_point_count
        ),
        contour_arc_length_grid=None if candidate is None else candidate.arc_length,
        contour_sigma_min_lower_bound=(
            None if candidate is None else candidate.contour_sigma_min_lower_bound
        ),
        contour_modulus_bound=None if candidate is None else candidate.contour_modulus_bound,
        contour_modulus_bound_origin_only=(
            None if candidate is None else candidate.contour_modulus_bound_origin_only
        ),
        minimum_origin_only_contour_bound=search.minimum_origin_only_contour_bound,
        contour_edge_count=None if candidate is None else candidate.contour_edge_count,
        polynomial_lipschitz_bound=(
            None if candidate is None else candidate.polynomial_lipschitz_bound
        ),
        real_grid=tuple(float(value) for value in real_grid),
        imag_grid=tuple(float(value) for value in imag_grid),
        sigma_min_grid=tuple(tuple(float(value) for value in row) for row in sigma_min),
        domain_real_min=real_min,
        domain_real_max=real_max,
        domain_imag_min=imag_min,
        domain_imag_max=imag_max,
        grid_points_per_axis=int(real_grid.size),
        grid_spacing_real=dx,
        grid_spacing_imag=dy,
        sigma_min_evaluations=total_evaluations + 1,
        sigma_min_seconds=total_sigma_seconds,
        polynomial_search_seconds=search_seconds,
        polynomial_scale=None if candidate is None else candidate.scale,
    )


__all__ = [
    "PseudospectralCriterionResult",
    "assess_dense_pseudospectral_criterion",
    "dense_sigma_min",
    "materialize_dense_operator",
]
