"""The saved Run 8.31 classifier architecture, without desktop dependencies."""
import torch
from torch import nn
import segmentation_models_pytorch as smp


class CalibratedUNetPlusPlus(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name="efficientnet-b0",
            encoder_weights=None,
            in_channels=3,
            classes=1,
            aux_params=dict(classes=2, dropout=0.5, pooling="avg"),
        )
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        segmentation, classification = self.model(x)
        return segmentation, classification / self.temperature
