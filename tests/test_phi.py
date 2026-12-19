"""
Tests for the phi functions phi_n(z) = (exp(z) - sum_{j<n} z^j/j!) / z^n.

The direct formula loses n digits of relative accuracy per decade below
|z| = 1 through cancellation, so the implementation switches to a Taylor
series below a dtype-dependent threshold. Reference values come from the
series in exact rational arithmetic.
"""

import math
from fractions import Fraction
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from moljax.core.jit_kernels import phi1, phi2, phi3

MAGNITUDES = [1e-8, 1e-6, 1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 0.5, 2.0]
PHI = {1: phi1, 2: phi2, 3: phi3}


def phi_reference(z: float, n: int) -> float:
    """phi_n(z) from 60 series terms in Fraction arithmetic (z is taken exactly)."""
    zf = Fraction(z)
    total = Fraction(0)
    for j in range(60):
        total += zf ** j / factorial(j + n)
    return float(total)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("magnitude", MAGNITUDES)
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_phi_float64(n, magnitude, sign):
    z = jnp.array([sign * magnitude], dtype=jnp.float64)
    value = float(PHI[n](z)[0])
    ref = phi_reference(float(z[0]), n)
    assert abs(value - ref) / abs(ref) < 1e-12, f"phi{n}({float(z[0])}): {value} vs {ref}"


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("magnitude", MAGNITUDES)
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_phi_float32(n, magnitude, sign):
    z = jnp.array([sign * magnitude], dtype=jnp.float32)
    value = float(PHI[n](z)[0])
    ref = phi_reference(float(z[0]), n)
    assert abs(value - ref) / abs(ref) < 1e-6, f"phi{n}({float(z[0])}): {value} vs {ref}"


@pytest.mark.parametrize("n", [1, 2, 3])
def test_phi_complex_point(n):
    """Advection eigenvalues are complex; the series must accept them."""
    z = jnp.array([-0.02 + 0.03j], dtype=jnp.complex128)
    value = complex(PHI[n](z)[0])
    ref = sum(complex(z[0]) ** j / factorial(j + n) for j in range(40))
    assert abs(value - ref) / abs(ref) < 1e-12


def test_phi_matches_direct_formula_away_from_zero():
    """Where cancellation is harmless the direct formula is the reference."""
    z = jnp.array([-10.0, -3.0, 3.0, 10.0], dtype=jnp.float64)
    ez = np.exp(np.asarray(z))
    zz = np.asarray(z)
    expected = {
        1: (ez - 1) / zz,
        2: (ez - 1 - zz) / zz**2,
        3: (ez - 1 - zz - zz**2 / 2) / zz**3,
    }
    for n, fn in PHI.items():
        assert np.allclose(np.asarray(fn(z)), expected[n], rtol=1e-13, atol=0)


# phi1(z) = 1 + z/2 + z^2/6 + ..., so phi1'(0) = 1/2; phi2'(0) = 1/6;
# phi3'(0) = 1/24 from the same series shifted by n. Before the fix, the
# direct branch's 0/0 at z = 0 produced a NaN cotangent through jnp.where
# even though the series branch is the one selected there.
EXPECTED_GRAD_AT_ZERO = {1: 0.5, 2: 1.0 / 6.0, 3: 1.0 / 24.0}


@pytest.mark.parametrize("n", [1, 2, 3])
def test_phi_gradients_finite_at_zero(n):
    """jax.grad(phi_n) at z = 0 must be finite and match the series derivative."""
    fn = PHI[n]

    def scalar(z):
        return fn(jnp.array([z], dtype=jnp.float64))[0]

    grad = jax.grad(scalar)(0.0)
    assert jnp.isfinite(grad), f"phi{n}'(0) is not finite: {grad}"
    assert abs(float(grad) - EXPECTED_GRAD_AT_ZERO[n]) < 1e-12

    grad_jit = jax.jit(jax.grad(scalar))(0.0)
    assert jnp.isfinite(grad_jit), f"jitted phi{n}'(0) is not finite: {grad_jit}"
    assert abs(float(grad_jit) - EXPECTED_GRAD_AT_ZERO[n]) < 1e-12


# Closed-form derivatives of phi_n obtained from the direct formula
# phi_n(z) = (exp(z) - sum_{j<n} z^j/j!) / z^n by the quotient rule; e^z is
# negligible at the z values tested here so no cancellation occurs when
# evaluating them in float64. Used as the reference for the float32
# gradient test below: before the fix, phi1/phi2/phi3 called _phi_taylor
# on the raw (unmasked) z even when the direct branch was selected, and a
# degree-15 Horner polynomial in float32 z = -1e4 overflows to -inf; the
# resulting 0 (unselected-branch cotangent) times inf is NaN in jax.grad
# even though the forward value only uses the finite direct branch.
def _analytic_phi_grad(n: int, z: float) -> float:
    z = float(z)
    ez = math.exp(z)
    if n == 1:
        return ((z - 1.0) * ez + 1.0) / z**2
    if n == 2:
        return ((z - 2.0) * ez + z + 2.0) / z**3
    if n == 3:
        return ((z - 3.0) * ez + 0.5 * z**2 + 2.0 * z + 3.0) / z**4
    raise ValueError(n)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("z0", [-1e4, -1e2])
def test_phi_gradients_finite_at_large_negative_z_float32(n, z0):
    """jax.grad(phi_n) at float32 z = -1e4 and z = -1e2 must be finite.

    z = +1e2 is excluded: exp(100) already overflows float32 in the
    forward pass, which is a separate, unfixable limitation.
    """
    fn = PHI[n]

    def scalar(z):
        return fn(jnp.array([z], dtype=jnp.float32))[0]

    ref = _analytic_phi_grad(n, z0)

    grad = jax.grad(scalar)(jnp.float32(z0))
    assert jnp.isfinite(grad), f"phi{n}'({z0}) is not finite: {grad}"
    assert abs(float(grad) - ref) / abs(ref) < 1e-2, (
        f"phi{n}'({z0}) = {float(grad)} vs analytic {ref}"
    )

    grad_jit = jax.jit(jax.grad(scalar))(jnp.float32(z0))
    assert jnp.isfinite(grad_jit), f"jitted phi{n}'({z0}) is not finite: {grad_jit}"
    assert abs(float(grad_jit) - ref) / abs(ref) < 1e-2, (
        f"jitted phi{n}'({z0}) = {float(grad_jit)} vs analytic {ref}"
    )


# For a stiff mode, exp(z) is zero to working precision and
# phi_n(z) = -sum_{j<n} z^(j-n)/j!. The quotient form of phi2 and phi3 has
# z^2 or z^3 in the denominator, and these powers overflow in float32 above
# |z| = 1.8e19 and |z| = 7e12: phi3 returned 0 at z = -1e13 and NaN at
# z = -1e20, and phi2 returned 0 at z = -1e20. The recurrence divides by z
# one time for each level and stays correct while 1/|z| is a normal number.
STIFF_MAGNITUDES = [1e3, 1e8, 1e13, 1e20, 1e30, 1e37]


def phi_stiff_reference(z: complex, n: int) -> complex:
    """phi_n(z) for exp(z) = 0, with one division by z for each level."""
    value = 0.0
    for j in range(n):
        value = (value - 1.0 / factorial(j)) / z
    return value


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("magnitude", STIFF_MAGNITUDES)
def test_phi_float32_stiff_real(n, magnitude):
    z = jnp.array([-magnitude], dtype=jnp.float32)
    value = float(PHI[n](z)[0])
    ref = phi_stiff_reference(float(z[0]), n)
    assert np.isfinite(value)
    assert abs(value - ref) / abs(ref) < 1e-6, f"phi{n}({float(z[0])}): {value} vs {ref}"


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("magnitude", [1e3, 1e8, 1e13, 1e17])
def test_phi_complex64_stiff(n, magnitude):
    """A damped advection mode. |z|^2 must stay finite for the complex division."""
    z = jnp.array([magnitude * (-0.6 + 0.8j)], dtype=jnp.complex64)
    value = complex(PHI[n](z)[0])
    ref = phi_stiff_reference(complex(z[0]), n)
    assert abs(value - ref) / abs(ref) < 1e-6, f"phi{n}({complex(z[0])}): {value} vs {ref}"


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("magnitude", [1e3, 1e60, 1e110, 1e200, 1e300])
def test_phi_float64_stiff_real(n, magnitude):
    z = jnp.array([-magnitude], dtype=jnp.float64)
    value = float(PHI[n](z)[0])
    ref = phi_stiff_reference(float(z[0]), n)
    assert abs(value - ref) / abs(ref) < 1e-13, f"phi{n}({float(z[0])}): {value} vs {ref}"


@pytest.mark.parametrize("n", [1, 2, 3])
def test_phi_float32_stiff_gradient_is_finite(n):
    """d phi_n / dz = -phi_n / z for exp(z) = 0."""
    z = jnp.float32(-1e13)
    grad = float(jax.grad(lambda x: PHI[n](x))(z))
    ref = -phi_stiff_reference(-1e13, n) / -1e13
    assert abs(grad - ref) / abs(ref) < 1e-5
