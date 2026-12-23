"""UNet-3D baseline (deepinv.models.UNet, dim=3, scales=4).

in_channels = 1 (target only) or 1 + G (target + guidance, early fusion).
residual=True : out = x + UNet([x, y_1..y_G])   (residual learning on the target)
residual=False: out = UNet([x, y_1..y_G])       (no residual learning)
deepinv pads odd sizes internally (checked for 11x95x75).
"""
import torch
import torch.nn as nn


class UNet3D(nn.Module):
    def __init__(self, num_guiding=3, use_guidance=True, residual=True, scales=4, batch_norm=True):
        super().__init__()
        from deepinv.models import UNet
        self.num_guiding, self.use_guidance, self.residual = num_guiding, use_guidance, residual
        cin = 1 + (num_guiding if use_guidance else 0)
        self.net = UNet(in_channels=cin, out_channels=1, residual=False, scales=scales,
                        batch_norm=batch_norm, dim=3)

    def forward(self, x, y, return_components=False):
        inp = torch.cat([x] + [y[:, i] for i in range(y.shape[1])], 1) if self.use_guidance else x
        out = self.net(inp)
        if self.residual:
            out = out + x
        return (out, {}) if return_components else out


class Identity(nn.Module):
    """'Model' that returns the degraded input (noisy input / trilinear upsampling)."""

    def __init__(self, **_):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x, y, return_components=False):
        return (x, {}) if return_components else x
