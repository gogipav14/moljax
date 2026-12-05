"""Zoto–Bowman embedded exponential RK tableaux (arXiv:2303.12139v2, Tables 9–10).

The paper writes ``y' = F - L_paper y`` and ``phi_k(-c h L_paper)``.
Here ``u' = L_moljax u + N(u)``, with ``L_moljax <= 0``, so each term is
``phi_k(c h L_moljax)``. A term is ``(coefficient, phi index, argument scale)``.

Table 9 prints an undefined ``-a23`` in the first weight of its advancing
row. That row has only three weights, and the authors' symbolic source
(``stiffode/expint``, ``symbolically_discover_ERK32ZB.wls``) has only
``a20, a21, a22``. The defined row is transcribed with ``a20=phi1-a21-a22``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import jax.numpy as jnp

from moljax.core.jit_kernels import phi1, phi2, phi3

Term = tuple[Fraction, int, Fraction]
Expression = tuple[Term, ...]


def _term(coef: Fraction | int, k: int, arg: Fraction | int = 1) -> Expression:
    return ((Fraction(coef), k, Fraction(arg)),)


def _add(*expressions: Expression) -> Expression:
    combined: dict[tuple[int, Fraction], Fraction] = {}
    for expression in expressions:
        for coef, k, arg in expression:
            combined[k, arg] = combined.get((k, arg), Fraction(0)) + coef
    return tuple((coef, k, arg) for (k, arg), coef in sorted(combined.items()) if coef)


def _scale(expression: Expression, factor: Fraction | int) -> Expression:
    return tuple((Fraction(factor) * coef, k, arg) for coef, k, arg in expression)


def _minus(left: Expression, *rights: Expression) -> Expression:
    return _add(left, *(_scale(right, -1) for right in rights))


@dataclass(frozen=True)
class EmbeddedTableau:
    """Stage abscissae, preceding-stage weights, and the two output weights."""

    name: str
    c: tuple[Fraction, ...]
    a: tuple[tuple[Expression, ...], ...]
    b: tuple[Expression, ...]
    bhat: tuple[Expression, ...]
    advancing_order: int
    embedded_order: int


def _erk32zb() -> EmbeddedTableau:
    """Build the ERK32ZB tableau.

    ERK32ZB did not pass the pre-registered work-precision test of
    benchmarks/d3_work_precision.py: its median NFE ratio against step-doubling
    ETDRK4 was below 0.90 on the Gray–Scott and both Brusselator problems
    (benchmarks/results/D3_SUMMARY.md). It is included because, unlike ERK43ZB,
    it accepts a time-dependent right-hand side.

    The pair is FSAL, but the adaptive driver does not reuse the last RHS
    evaluation across steps, so each adaptive attempt costs four evaluations.
    """
    f = Fraction
    p = _term
    a10 = _scale(p(1, 1, f(1, 2)), f(1, 2))
    a21 = _add(_scale(p(1, 2, f(3, 4)), f(9, 8)), _scale(p(1, 2, f(1, 2)), f(3, 8)))
    a20 = _minus(_scale(p(1, 1, f(3, 4)), f(3, 4)), a21)
    b1 = _add(_scale(p(1, 2), f(3, 4)), _scale(p(1, 3), -f(1, 4)))
    b2 = _add(_scale(p(1, 2), f(5, 6)), _scale(p(1, 3), f(1, 6)))
    b0 = _minus(p(1, 1), b1, b2)
    bh0 = _add(
        _scale(p(1, 1), f(29, 18)),
        _scale(p(1, 1, f(3, 4)), f(7, 6)),
        _scale(p(1, 1, f(1, 2)), f(9, 14)),
        _scale(p(1, 2), f(3, 4)),
        _scale(p(1, 2, f(3, 4)), f(2, 7)),
        _scale(p(1, 2, f(1, 2)), f(1, 12)),
        _scale(p(1, 3), -f(8083, 420)),
        _scale(p(1, 3, f(1, 2)), f(11, 30)),
    )
    bh1 = _add(
        _scale(p(1, 1), -f(1, 9)),
        _scale(p(1, 1, f(3, 4)), -f(1, 6)),
        _scale(p(1, 2), -f(1, 2)),
        _scale(p(1, 2, f(3, 4)), -f(1, 7)),
        _scale(p(1, 2, f(1, 2)), -f(1, 3)),
        _scale(p(1, 3), f(1, 6)),
        _scale(p(1, 3, f(1, 2)), f(1, 6)),
    )
    bh2 = _add(
        _scale(p(1, 1), f(2, 3)),
        _scale(p(1, 1, f(3, 4)), -f(1, 2)),
        _scale(p(1, 1, f(1, 2)), -f(1, 7)),
        _scale(p(1, 2), f(1, 3)),
        _scale(p(1, 2, f(3, 4)), -f(1, 7)),
        _scale(p(1, 3, f(1, 2)), -f(1, 5)),
    )
    bh3 = _add(
        _scale(p(1, 1), -f(7, 6)),
        _scale(p(1, 1, f(3, 4)), -f(1, 2)),
        _scale(p(1, 1, f(1, 2)), -f(1, 2)),
        _scale(p(1, 2), -f(7, 12)),
        _scale(p(1, 2, f(1, 2)), f(1, 4)),
        _scale(p(1, 3), f(2671, 140)),
        _scale(p(1, 3, f(1, 2)), -f(1, 3)),
    )
    return EmbeddedTableau(
        "erk32zb",
        (f(0), f(1, 2), f(3, 4), f(1)),
        ((), (a10,), (a20, a21), (b0, b1, b2)),
        (b0, b1, b2, ()),
        (bh0, bh1, bh2, bh3),
        3,
        2,
    )


def _erk43zb() -> EmbeddedTableau:
    f = Fraction
    p = _term
    a10 = _scale(p(1, 1, f(1, 6)), f(1, 6))
    a21 = _add(_scale(p(1, 2, f(1, 2)), f(3, 2)), _scale(p(1, 2, f(1, 6)), f(1, 2)))
    a20 = _minus(_scale(p(1, 1, f(1, 2)), f(1, 2)), a21)
    a31 = _add(
        _scale(p(1, 1), f(19, 60)),
        _scale(p(1, 1, f(1, 2)), f(1, 2)),
        _scale(p(1, 1, f(1, 6)), f(1, 2)),
        _scale(p(1, 2, f(1, 2)), 2),
        _scale(p(1, 2, f(1, 6)), f(13, 6)),
        _scale(p(1, 3, f(1, 2)), f(3, 5)),
    )
    a32 = _add(
        _scale(p(1, 1), -f(19, 180)),
        _scale(p(1, 1, f(1, 2)), -f(1, 6)),
        _scale(p(1, 1, f(1, 6)), -f(1, 6)),
        _scale(p(1, 2, f(1, 2)), -f(1, 6)),
        _scale(p(1, 2, f(1, 6)), f(1, 9)),
        _scale(p(1, 3, f(1, 2)), -f(1, 5)),
    )
    a30 = _minus(_scale(p(1, 1, f(1, 2)), f(1, 2)), a31, a32)
    e3 = _add(p(1, 2), p(1, 2, f(1, 2)), _scale(p(1, 3), -6), _scale(p(1, 3, f(1, 2)), -3))
    e1 = _add(
        _scale(p(1, 2), 3),
        _scale(p(1, 2, f(1, 2)), -f(9, 2)),
        _scale(p(1, 2, f(1, 6)), -f(5, 2)),
        _scale(e3, 6),
        a31,
    )
    e2 = _add(_scale(p(1, 3), 6), _scale(p(1, 3, f(1, 2)), 3), _scale(e3, -2), a32)
    e0 = _minus(p(1, 1), e1, e2, e3)
    b0 = _add(p(1, 1), _scale(p(1, 2), -f(67, 9)), _scale(p(1, 3), f(52, 3)))
    b1 = _add(_scale(p(1, 2), 8), _scale(p(1, 3), -24))
    b2 = _add(_scale(p(1, 3), f(26, 3)), _scale(p(1, 2), -f(11, 9)))
    b3 = _add(_scale(p(1, 2), f(7, 9)), _scale(p(1, 3), -f(10, 3)))
    b4 = _add(_scale(p(1, 3), f(4, 3)), _scale(p(1, 2), -f(1, 9)))
    return EmbeddedTableau(
        "erk43zb",
        (f(0), f(1, 6), f(1, 2), f(1, 2), f(1)),
        ((), (a10,), (a20, a21), (a30, a31, a32), (e0, e1, e2, e3)),
        (b0, b1, b2, b3, b4),
        (e0, e1, e2, e3, ()),
        4,
        3,
    )


ERK32ZB = _erk32zb()
ERK43ZB = _erk43zb()


def pair_step_at(y, stage_times, h, linear_ops, nonlinear_rhs, tableau, *, advancing_only=False):
    """Take one embedded ERK step and return (advancing, embedded) states.

    The Fourier layout follows the existing ETD stepper. Each distinct
    phi_k(argument * h * L) is built once per field and trial step.
    Reusing the final stage leaves 5/4 and 6/5 forward/inverse transforms
    per field for ERK32ZB and ERK43ZB, respectively.
    With advancing_only, return only the advancing state and omit any RHS
    evaluation used solely by the embedded result.
    """
    from moljax.core.fft_integrators import _fft_pair

    phi_functions = {1: phi1, 2: phi2, 3: phi3}
    fields = {}
    for name, value in y.items():
        op = linear_ops.get(name)
        if op is None:
            forward = inverse = lambda array: array
            z = jnp.asarray(0, dtype=value.dtype)
        else:
            forward, inverse = _fft_pair(op, value)
            z = h * op.eigenvalues
        expressions = [expression for row in tableau.a for expression in row]
        expressions.extend(tableau.b)
        if not advancing_only:
            expressions.extend(tableau.bhat)
        keys = {(k, arg) for expression in expressions for _, k, arg in expression}
        phis = {(k, arg): phi_functions[k](float(arg) * z) for k, arg in keys}

        def weight(expression, phis=phis):
            return sum(float(coef) * phis[k, arg] for coef, k, arg in expression)

        exps = {c: jnp.exp(float(c) * z) for c in set(tableau.c) if c}
        fields[name] = (forward, inverse, z, forward(value), weight, exps)

    n_hat = []
    for i, c in enumerate(tableau.c):
        if i == 0:
            stage = y
        else:
            stage = {}
            for name, (_, inverse, _, y_hat, weight, exps) in fields.items():
                hat = exps[c] * y_hat + h * sum(
                    weight(tableau.a[i][j]) * n_hat[j][name] for j in range(i) if tableau.a[i][j]
                )
                stage[name] = inverse(hat)
        if advancing_only and i == len(tableau.c) - 1 and not tableau.b[-1]:
            break
        n = nonlinear_rhs(stage, stage_times[i])
        n_hat.append({name: fields[name][0](n[name]) for name in fields})

    results = []
    for weights in (tableau.b,) if advancing_only else (tableau.b, tableau.bhat):
        if weights[:-1] == tableau.a[-1] and not weights[-1]:
            if tableau.c[-1] != 1:
                raise ValueError("reusing the final stage as an output requires c[-1] == 1")
            results.append(stage)
            continue
        result = {}
        for name, (_, inverse, _, y_hat, weight, exps) in fields.items():
            hat = exps[tableau.c[-1]] * y_hat + h * sum(
                weight(weights[i]) * n_hat[i][name] for i in range(len(weights)) if weights[i]
            )
            result[name] = inverse(hat)
        results.append(result)
    return results[0] if advancing_only else (results[0], results[1])
