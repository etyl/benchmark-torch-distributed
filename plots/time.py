from benchopt import BasePlot


class Plot(BasePlot):
    name = "Metrics"
    type = "bar_chart"
    options = {
        "objective": ...,
        "dataset": ...,
        "metric": ["comm_time", "comm_time_cpu", "run_time"],
    }

    def plot(self, df, objective, dataset, metric):
        df = df.query(f"objective_name == '{objective}' and dataset_name == '{dataset}'")
        objective_column = f"objective_{metric}"
        plot_data = []

        if objective_column not in df.columns:
            return plot_data
        # slurm_nodes from its column: benchopt drops never-varying params from names
        order = df.sort_values(["p_solver_slurm_nodes", "solver_name"])
        for s in order['solver_name'].unique():
            y = df[df['solver_name'] == s][objective_column].dropna().values.tolist()
            if len(y) == 0:
                continue
            plot_data.append({
                "y": y,
                "label": s,
                "color": self.get_style(s.split('[')[0])["color"],
            })

        return plot_data

    def get_metadata(self, df, objective, dataset, metric):
        return {
            "title": f"{metric}\n{objective}\nData: {dataset}",
            "ylabel": "Time (s)",
        }