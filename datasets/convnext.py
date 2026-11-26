from benchopt import BaseDataset

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ConvDataset:
    def __init__(self, image_size):
        self.image_size = image_size

    def get_dataloader(self, batch_size):
        # On the GPU, like mlp: CPU randn + copy each step distorted the timings.
        device = "cuda" if torch.cuda.is_available() else "cpu"

        def get_batch():
            for _ in range(10000):
                x = torch.randn(batch_size, 3, self.image_size, self.image_size, device=device)
                y = torch.randn(batch_size, 101, device=device)
                yield x, y
        return get_batch()


class ConvNeXtV2Wrapper(nn.Module):
    def __init__(self, variant="convnextv2_tiny", num_classes=1000):
        super().__init__()
        self.backbone = timm.create_model(
            variant, pretrained=False, num_classes=num_classes,
        )

    def forward(self, images, labels):
        logits = self.backbone(images)
        loss = F.cross_entropy(logits, labels)
        return loss, logits


class Dataset(BaseDataset):
    name = "convnext"

    parameters = {
        "variant": ["convnextv2_tiny"],
        "image_size": [224],
    }

    requirements = ["pip::timm", "pip::torchvision"]

    def get_data(self):
        dataset = ConvDataset(image_size=self.image_size)
        model = ConvNeXtV2Wrapper(
            variant=self.variant, num_classes=101,
        )
        return dict(dataset=dataset, model=model)
