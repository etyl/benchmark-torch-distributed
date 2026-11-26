from benchopt import BaseDataset
import torch.nn as nn
import torch


class MLPDataset:
    def __init__(self, d):
        self.d = d

    def get_dataloader(self, batch_size):
        # On the GPU: CPU randn of 2x12000x4000 floats per step dominated the timing.
        # "cuda" is the current device, i.e. the rank's GPU set by the solver.
        device = "cuda" if torch.cuda.is_available() else "cpu"

        def get_batch():
            for _ in range(10000):
                x = torch.randn(batch_size, self.d, device=device)
                y = torch.randn_like(x)
                yield x, y
        return get_batch()


class MLP(nn.Module):
    def __init__(self, d, layers=1, bias=False):
        super().__init__()
        self.d = d
        self.bias = bias
        layer_list = []
        for _ in range(layers):
            layer_list.append(nn.Linear(self.d, self.d, bias=self.bias))
            layer_list.append(nn.ReLU())
        self.model = nn.Sequential(*layer_list)
        self.criterion = nn.MSELoss()

    def forward(self, x, y):
        y_pred = self.model(x)
        loss = self.criterion(y_pred, y)
        return loss, None


class Dataset(BaseDataset):
    name = "mlp"

    parameters = {
        'd': [400],
        'layers': [1],
    }
    requirements = ["numpy"]

    def get_data(self):
        dataset = MLPDataset(self.d)
        model = MLP(self.d, self.layers)
        return dict(dataset=dataset, model=model)
