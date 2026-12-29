"""Mean-field preconditioner for reaction-diffusion systems on periodic grids (experimental).

FFTDiffusionPreconditioner inverts the diffusion part of an implicit step.
When the reaction is stiff as well, the part that is left out keeps GMRES
from converging within its budget. MeanFieldPreconditioner adds the reaction,
replaced by the spatial mean of its Jacobian. The operator that it inverts
then has constant coefficients, so the FFT still diagonalizes it, now into
one small block per Fourier mode that couples the fields.

Averaging a pointwise Jacobian over a periodic grid gives T. Chan's optimal
circulant approximation, block by block (SIAM J. Sci. Stat. Comput. 9, 766,
1988, doi 10.1137/0909051).
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from moljax.core.bc import BCType
from moljax.core.operators import NonlinearOp
from moljax.core.preconditioners import PrecondContext
from moljax.core.state import StateDict

# A mode's block is replaced by its diffusion part when its condition number,
# in the Frobenius norm, exceeds this value.
_MAX_BLOCK_CONDITION = 1e10


def _inverse_blocks(blocks: jnp.ndarray) -> jnp.ndarray:
    """Invert blocks of shape (n, n, *modes) along the first two axes."""
    if blocks.shape[0] == 2:
        # The closed form costs a small part of a batched factorization.
        (a, b), (c, d) = blocks
        return jnp.stack([jnp.stack([d, -b]), jnp.stack([-c, a])]) / (a * d - b * c)
    batched = jnp.linalg.inv(jnp.moveaxis(blocks, (0, 1), (-2, -1)))
    return jnp.moveaxis(batched, (-2, -1), (0, 1))


@dataclass(frozen=True)
class MeanFieldInverse:
    """
    The inverse that MeanFieldPreconditioner.prepare returns for one solve.

    Attributes:
        fields: Order of the fields along the first two axes of blocks
        blocks: Inverse blocks, shape (n_fields, n_fields, *modes), on the
            half spectrum of a real transform
    """
    fields: tuple[str, ...]
    blocks: jnp.ndarray
    name: str = "mean_field_inverse"

    def apply(self, r: StateDict, context: PrecondContext) -> StateDict:
        """Apply the inverse on the interior. Ghost entries pass through."""
        interior = context.grid.interior_slice
        modes = [jnp.fft.rfftn(r[f][interior]) for f in self.fields]
        shape = r[self.fields[0]][interior].shape
        result = {}
        for f, row in zip(self.fields, self.blocks, strict=True):
            y = jnp.fft.irfftn(sum(b * x for b, x in zip(row, modes, strict=True)), s=shape)
            result[f] = r[f].at[interior].set(y.astype(r[f].dtype))
        return result


@dataclass(frozen=True)
class MeanFieldPreconditioner:
    """
    Inverse of I - dt * (D * Laplacian + J), with J the mean reaction Jacobian.

    J is evaluated once per nonlinear solve, at the Newton start value, by one
    Jacobian-vector product of the reaction per field. With J = 0 this is
    FFTDiffusionPreconditioner.

    Settings. With CN, use NKParams(restart=50): at the default restart of 20
    some solves on the stiff Schnakenberg problem still stall. BDF2 works at
    the default restart. At 128 x 128 in float64, that problem also needs a
    newton_tol of about 1e-7, because 1e-8 is at the rounding level of the
    residual. On the measured periodic Brusselator problems with CN, a single
    cycle with a budget of 150 used 0.94 to 1.12 times the Jacobian-vector
    products of a budget of 50 on the original seeds and 0.75 times on
    one further seed.

    Limits. Periodic grids, real fields and pointwise reactions only. The
    reaction is evaluated at t = 0, so one that depends on time explicitly is
    frozen there. This affects the preconditioner and not the solution.

    Attributes:
        reaction_ops: The model's pointwise nonlinear operators
        field_diffusivity_keys: Dict mapping field name to diffusivity param
            key. A field without a key does not diffuse.
        fft_cache: Precomputed FFT cache (from create_fft_cache)
    """
    reaction_ops: tuple[NonlinearOp, ...]
    field_diffusivity_keys: dict[str, str]
    fft_cache: Any
    name: str = "mean_field"

    def mean_jacobian(self, context: PrecondContext) -> jnp.ndarray:
        """Spatial mean of the reaction Jacobian at context.state."""
        state = context.state
        if not self.reaction_ops:
            fields = len(state)
            dtype = next(iter(state.values())).dtype
            return jnp.zeros((fields, fields), dtype=dtype)
        fields = tuple(state)
        interior = context.grid.interior_slice

        def reaction(y):
            terms = [op.apply(y, context.grid, 0.0, context.params) for op in self.reaction_ops]
            return {f: sum(term[f] for term in terms) for f in fields}

        def column(name):
            tangent = {f: jnp.full_like(v, 1.0 if f == name else 0.0) for f, v in state.items()}
            _, derivative = jax.jvp(reaction, (state,), (tangent,))
            return jnp.stack([jnp.mean(derivative[f][interior]) for f in fields])

        return jnp.stack([column(name) for name in fields], axis=-1)

    def prepare(self, context: PrecondContext) -> MeanFieldInverse:
        """Build the inverse for one solve (see PrecondContext.state)."""
        if getattr(context, "state", None) is None:
            raise ValueError("The mean-field preconditioner requires a Newton start state.")
        fields = tuple(context.state)
        keys = self.field_diffusivity_keys
        # The fields are real and the symbol is even, so half of the last
        # axis is enough. A cache for the real transform holds only that half.
        symbol = self.fft_cache.laplacian_symbol[..., :context.grid.nx // 2 + 1]
        expand = (slice(None), slice(None)) + (None,) * symbol.ndim
        diagonal = [1.0 - context.dt * symbol * (context.params[keys[f]] if f in keys else 0.0)
                    for f in fields]
        zero = jnp.zeros_like(symbol)
        n = range(len(fields))
        diffusion = jnp.stack([jnp.stack([diagonal[i] if i == j else zero for j in n]) for i in n])
        blocks = diffusion - context.dt * self.mean_jacobian(context)[expand]
        inverse = _inverse_blocks(blocks)
        condition = jnp.sqrt(jnp.sum(blocks**2, axis=(0, 1)) * jnp.sum(inverse**2, axis=(0, 1)))
        fallback = jnp.stack([jnp.stack([1.0 / diagonal[i] if i == j else zero for j in n]) for i in n])
        return MeanFieldInverse(fields, jnp.where(condition < _MAX_BLOCK_CONDITION, inverse, fallback))

    def apply(self, r: StateDict, context: PrecondContext) -> StateDict:
        """Prepare and apply in one call, for callers that do not call prepare."""
        return self.prepare(context).apply(r, context)


def create_mean_field_preconditioner(
    model,
    fft_cache,
    field_diffusivity_keys: dict[str, str]
) -> MeanFieldPreconditioner:
    """
    Create a mean-field preconditioner for a model with pointwise reactions.

    Args:
        model: MOLModel with periodic boundaries, whose nonlinear operators
            are pointwise reactions
        fft_cache: Precomputed FFT cache (from create_fft_cache)
        field_diffusivity_keys: Dict mapping field name to diffusivity param key

    Returns:
        MeanFieldPreconditioner instance

    Example:
        >>> model, cache, _ = create_schnakenberg_periodic_fft(grid)
        >>> M = create_mean_field_preconditioner(model, cache, {'u': 'Du', 'v': 'Dv'})
        >>> adaptive_integrate(model, y0, 0.0, 1.0, 0.01, method=IntegratorType.CN,
        ...                    preconditioner=M, nk_params=NKParams(restart=50))
    """
    if any(bc.kind != BCType.PERIODIC for bc in model.bc_spec.values()):
        raise ValueError("The mean-field preconditioner requires periodic boundaries.")

    return MeanFieldPreconditioner(
        reaction_ops=tuple(model.nonlinear_ops),
        field_diffusivity_keys=dict(field_diffusivity_keys),
        fft_cache=fft_cache
    )
