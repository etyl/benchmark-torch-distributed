from benchopt import BasePlot
import pandas as pd


class Plot(BasePlot):
    name = "Run Curves"
    type = "scatter"
    options = {
        "objective": ...,
        "dataset": ...,
    }

    def plot(self, df, objective, dataset):
        df = df.query(f"objective_name == '{objective}' and dataset_name == '{dataset}'")
        plot_data = []
        if "objective_run_time" not in df.columns:
            return plot_data

        # Parameter columns, not solver_name: benchopt drops parameters that
        # never vary (e.g. slurm_nodes=1) from the displayed names.
        noop = df.get("p_solver_noop_comm", pd.Series(False, index=df.index))
        noop = noop.fillna(False).astype(bool)
        label = df["solver_name"].str.split("[").str[0].where(~noop, lambda s: s + " (no comm)")

        for solver_name, df_s in sorted(df.groupby(label)):
            q = df_s.groupby("p_solver_slurm_nodes")["objective_run_time"].quantile([.25, .5, .75]).unstack().dropna()
            if q.empty:
                continue
            plot_data.append({
                "x": q.index.astype(int).tolist(),
                "y": q[.5].tolist(),
                "y_low": q[.25].tolist(),
                "y_high": q[.75].tolist(),
                "label": solver_name,
                **self.get_style(solver_name),
            })

        return plot_data

    def get_metadata(self, df, objective, dataset):
        return {
            "title": f"Run Time Curves\n{objective}\nData: {dataset}",
            "xlabel": "Number of nodes",
            "ylabel": "Time (s)",
            "scale": "semilog-x"
        }