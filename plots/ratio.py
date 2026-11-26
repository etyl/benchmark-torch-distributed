import pandas as pd
from benchopt import BasePlot


def _runs(df, solver, col, noop=None):
    df = df[df["solver_name"].str.split("[").str[0] == solver]
    if noop is not None:  # results predating noop_comm count as noop=False
        flag = df["p_solver_noop_comm"] if "p_solver_noop_comm" in df else False
        df = df[(pd.Series(flag, index=df.index).fillna(False).astype(bool)) == noop]
    return df.sort_values("idx_rep")[col].dropna().values


def ddp_ratio(df):
    """Exposed DDP comm time / DDP run time, one value per repetition.

    With no-op runs: (T_ddp - T_ddp_noop) / T_ddp, a direct measurement.
    Otherwise (older results): 1 - (T_nbar - T_comm_ar) / T_ddp, clipped at 0.
    """
    t_ddp = _runs(df, "ddp", "objective_run_time", noop=False)
    t_noop = _runs(df, "ddp", "objective_run_time", noop=True)
    if len(t_noop):
        return [(t - t0) / t for t, t0 in zip(t_ddp, t_noop)]
    t_comm = _runs(df, "all-reduce", "objective_comm_time")
    t_nbar = _runs(df, "all-reduce-nolock", "objective_run_time")
    return [max(0, c - (n - t)) / t for c, n, t in zip(t_comm, t_nbar, t_ddp)]


def ar_ratio(df):
    t_comm = _runs(df, "all-reduce", "objective_comm_time")
    t_nbar = _runs(df, "all-reduce-nolock", "objective_run_time")
    return [c / n for c, n in zip(t_comm, t_nbar)]


class Plot(BasePlot):
    name = "communication_ratio"
    type = "boxplot"
    options = {
        "dataset": ...,
        "display_method": ["all-reduce", "ddp", "both"],
    }

    def plot(self, df, dataset, display_method):
        df = df[df["dataset_name"] == dataset]
        dataset_short = dataset.split("[")[0]
        plot_data = []
        for n_nodes, df_n in sorted(df.groupby("p_solver_slurm_nodes")):
            n_nodes = int(n_nodes)
            if display_method in ["all-reduce", "both"]:
                plot_data.append({
                    "y": [[100 * r for r in ar_ratio(df_n)]],
                    "x": [f"{n_nodes} nodes"],
                    "label": dataset_short,
                    "color": self.get_style(dataset_short)["color"],
                })
            if display_method in ["ddp", "both"]:
                plot_data.append({
                    "y": [[100 * r for r in ddp_ratio(df_n)]],
                    "x": [f"{n_nodes} nodes (DDP)"],
                    "label": f"{dataset_short} (DDP)",
                    "color": self.get_style(f"{dataset_short} (DDP)")["color"],
                })
        return plot_data

    def get_metadata(self, df, dataset, display_method):
        return {
            "title": "",
            "ylabel": "Communication Time (% of Total Time)",
            "showfliers": False,
            "box_width": 0.6,
        }
