from benchopt import BaseObjective
import copy


class Objective(BaseObjective):
    name = "all-reduce"
    min_benchopt_version = "1.10"

    requirements = ["pip::pytorch"]

    parameters = {
        "device": ["cpu"],
        "local_batch_size": [-1],
    }

    def set_data(self, dataset, model):
        self.dataset = dataset
        self.model = model

    def get_one_result(self):
        return dict()

    def evaluate_result(self, logs={}):
        total_logs = {
            k: sum(v) for k, v in logs.items()
        }
        if "comm_time" in total_logs:
            total_logs["comm_ratio"] = total_logs["comm_time"] / total_logs["run_time"]
        return total_logs

    def get_objective(self):
        return dict(
            dataset=copy.deepcopy(self.dataset),
            model=copy.deepcopy(self.model),
            device=self.device,
            local_batch_size=self.local_batch_size,
        )
