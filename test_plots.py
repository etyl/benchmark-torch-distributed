"""Check the communication-ratio estimators: `pytest test_plots.py`."""
import importlib.util

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("ratio_plot", "plots/ratio.py")
ratio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ratio)


def _row(solver, n, r, run, comm=np.nan, noop=None):
    params = "amp=True,compile=True," + (f"noop_comm={noop}," if noop is not None else "")
    return dict(solver_name=f"{solver}[{params}slurm_nodes={n}]", p_solver_slurm_nodes=n,
                p_solver_noop_comm=noop, idx_rep=r, objective_run_time=run, objective_comm_time=comm)


def test_noop_ratio():
    df = pd.DataFrame([_row("ddp", 2, r, 10.0, noop=False) for r in range(3)]
                      + [_row("ddp", 2, r, 9.0, noop=True) for r in range(3)])
    assert np.allclose(ratio.ddp_ratio(df), 0.1)  # (10 - 9) / 10


def test_fallback_on_results_without_noop():
    # T_comm_ar=1, T_nbar=11, T_ddp=10.5 -> 1 - (11 - 1) / 10.5
    df = pd.DataFrame([_row("all-reduce", 2, 0, 12.0, comm=1.0), _row("all-reduce-nolock", 2, 0, 11.0),
                       _row("ddp", 2, 0, 10.5)]).drop(columns="p_solver_noop_comm")
    assert np.allclose(ratio.ddp_ratio(df), 1 - 10 / 10.5)
    assert np.allclose(ratio.ar_ratio(df), 1 / 11)


def test_run_curves_without_nodes_in_name():
    # benchopt drops never-varying params from names: slurm_nodes must come from its column
    spec = importlib.util.spec_from_file_location("curve_plot", "plots/time_curve.py")
    curve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(curve)
    df = pd.DataFrame([_row("ddp", 1, r, 10.0 + r, noop=False) for r in range(3)]
                      + [_row("ddp", 1, 0, 9.0, noop=True)]).assign(
        solver_name=lambda d: d.solver_name.str.replace(r"slurm_nodes=\d+", "", regex=True),
        objective_name="o", dataset_name="d")
    out = {c["label"]: c for c in curve.Plot().plot(df, "o", "d")}
    assert out["ddp"]["x"] == [1] and out["ddp"]["y"] == [11.0]
    assert out["ddp (no comm)"]["y"] == [9.0]
