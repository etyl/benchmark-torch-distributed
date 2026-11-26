from collections import defaultdict
import time
from benchopt import BaseSolver
import os
from functools import partial
import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.debugging_hooks import noop_hook

from benchmark_utils.dataset_utils import get_dataloader
from benchmark_utils.batch_size_probe import get_max_batch_size
from benchmark_utils.distributed_utils import setup_distributed


class Solver(BaseSolver):
    name = "ddp"

    parameters = {
        "slurm_nodes": [2],
        "compile": [True],
        "amp": [True],
        "noop_comm": [False],
    }

    sampling_strategy = "run_once"

    def set_objective(self, dataset, model, device, local_batch_size):
        self.device = device
        self.dataset = dataset
        self.model = model
        self.local_batch_size = local_batch_size

    def run(self, _):
        setup_distributed(self.device)
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        model = torch.nn.parallel.DistributedDataParallel(
            self.model.to(device=self.device),
            device_ids=[local_rank],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            static_graph=True,
        )
        if self.noop_comm:
            model.register_comm_hook(None, noop_hook)  # must precede the first backward
        if self.local_batch_size == -1:
            selected_batch_size = get_max_batch_size(model, self.dataset, self.device, amp=self.amp)
        else:
            selected_batch_size = self.local_batch_size
        dataloader = get_dataloader(self.dataset, batch_size=selected_batch_size)
        # compile after the batch-size probe so its varying shapes do not trigger recompiles
        if self.compile:
            model = torch.compile(model)
        amp = partial(torch.autocast, self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.amp)

        use_cuda = self.device.startswith("cuda")
        if use_cuda:
            start_run = torch.cuda.Event(enable_timing=True)
            end_run = torch.cuda.Event(enable_timing=True)

        optim = torch.optim.Adam(model.parameters(), lr=float(0.01))
        self.logs = defaultdict(list)

        for batch in dataloader:
            optim.zero_grad()

            batch = [x.to(self.device, non_blocking=True) for x in batch]
            with amp():
                loss, *_ = model(*batch)
            loss.backward()
            optim.step()
            break

        if use_cuda:
            torch.cuda.synchronize()
            dist.barrier()
            start_run.record()
        else:
            t0_run = time.perf_counter()

        k = 0
        stop_training = False
        while not stop_training:
            for batch in dataloader:
                optim.zero_grad()

                batch = [x.to(self.device, non_blocking=True) for x in batch]
                with amp():
                    loss, *_ = model(*batch)
                loss.backward()

                optim.step()

                k += 1
                if k > 20:
                    stop_training = True
                    break

        if use_cuda:
            end_run.record()
            torch.cuda.synchronize()
            run_time = start_run.elapsed_time(end_run)/1000
        else:
            run_time = time.perf_counter() - t0_run
        # Without comm (noop_comm) ranks drift apart: the step is done when the slowest rank is.
        run_time = torch.tensor(run_time, device=self.device)
        dist.all_reduce(run_time, op=dist.ReduceOp.MAX)
        self.logs["run_time"].append(run_time.item())

    def get_result(self):
        return dict(
            logs=self.logs
        )
