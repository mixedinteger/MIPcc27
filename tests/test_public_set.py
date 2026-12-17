"""
Every model in ``public_set/`` must load with every installed backend, and the
backends must read it identically (names, senses, right-hand sides, bounds,
integrality and every coefficient).  Slow: the set holds ~11M nonzeros.
"""

from pathlib import Path

import numpy as np
import pytest

from mipcc_iis_checker.backend import HAS_GUROBI, HAS_HIGHS, HAS_SCIP, get_backend
from mipcc_iis_checker.naming import find_model, model_names

PUBLIC_SET = Path(__file__).resolve().parent.parent / "public_set"
_BACKENDS = [
    name
    for name, present in (("gurobi", HAS_GUROBI), ("scip", HAS_SCIP), ("highs", HAS_HIGHS))
    if present
]
_NAMES = model_names(PUBLIC_SET) if PUBLIC_SET.is_dir() else []


def _load(solver: str, path: Path):
    backend = get_backend(solver=solver, verbose=False)
    backend.load_mps(str(path))
    return backend.np_model


def _align(names, ref_names, ctx):
    """Indices that reorder *names* into *ref_names* order."""
    index = {n: i for i, n in enumerate(names.tolist())}
    assert len(index) == len(names), f"{ctx}: duplicate names"
    assert set(index) == set(ref_names.tolist()), f"{ctx}: different names"
    return np.array([index[n] for n in ref_names.tolist()])


@pytest.mark.slow
@pytest.mark.parametrize("name", _NAMES)
def test_public_model_reads_identically(name):
    path = find_model(name, PUBLIC_SET)
    models = {s: _load(s, path) for s in _BACKENDS}
    first, *rest = models.items()
    ref_solver, ref = first
    for solver, m in rest:
        ctx = f"{name}: {solver} vs {ref_solver}"
        assert m.A.shape == ref.A.shape, ctx
        # Backends may order rows and columns differently: align by name.
        rows = _align(m.constraint_names, ref.constraint_names, ctx)
        cols = _align(m.variable_names, ref.variable_names, ctx)
        assert m.senses[rows].tolist() == ref.senses.tolist(), ctx
        assert np.array_equal(m.rhs[rows], ref.rhs), ctx
        assert np.array_equal(m.lb[cols], ref.lb), ctx
        assert np.array_equal(m.ub[cols], ref.ub), ctx
        assert np.array_equal(m.is_integer[cols], ref.is_integer), ctx
        assert (m.A[rows][:, cols] != ref.A).nnz == 0, ctx
