"""Learned convolutional sparse coding (LCSC) block used by the 3D CU-Net.
As in the CU-Net of Deng and Dragotti (IEEE TPAMI 2021), in three dimensions."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def soft(x, lam):
    return torch.sign(x) * F.relu(torch.abs(x) - lam)


class CNNEncoder3D(nn.Module):
    """Conv(3x3x3)+ReLU, Conv+ReLU, Conv -> out_channels (with bias)."""

    def __init__(self, in_channels, out_channels=64, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(width, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv3d(width, out_channels, 3, padding=1))

    def forward(self, x):
        return self.net(x)


class LCSC3D(nn.Module):
    """u_0 = S(E_in x), u_{i+1} = S(u_i - E_i D_i u_i + E_in x), i = 0..n_layers-1.

    Separate E_i, D_i, lambda_i per iteration (no weight sharing across iterations).
    init='linear': E_in is one bias-free 3x3x3 convolution.
    init='cnn'   : E_in is a small CNN encoder .
    """

    def __init__(self, in_channels, num_filters=64, num_layers=4, kernel_size=3, init='linear'):
        super().__init__()
        self.num_layers, self.in_channel, self.num_filters = num_layers, in_channels, num_filters
        pad = kernel_size // 2
        if init == 'linear':
            self.layer_in = nn.Conv3d(in_channels, num_filters, kernel_size, padding=pad, bias=False)
            nn.init.xavier_uniform_(self.layer_in.weight)
        elif init == 'cnn':
            self.layer_in = CNNEncoder3D(in_channels, num_filters)
        else:
            raise ValueError(f'unknown init {init!r}')
        self.lam_in = nn.Parameter(torch.tensor([0.01]))
        for i in range(num_layers):
            d = nn.Conv3d(num_filters, in_channels, kernel_size, padding=pad, bias=False)
            e = nn.Conv3d(in_channels, num_filters, kernel_size, padding=pad, bias=False)
            nn.init.xavier_uniform_(d.weight)
            nn.init.xavier_uniform_(e.weight)
            setattr(self, f'down_conv_{i}', d)
            setattr(self, f'up_conv_{i}', e)
            setattr(self, f'lam_{i}', nn.Parameter(torch.tensor([0.01])))

    def thresholds(self):
        return [self.lam_in] + [getattr(self, f'lam_{i}') for i in range(self.num_layers)]

    def forward(self, vol):
        p1 = self.layer_in(vol)
        t = soft(p1, self.lam_in)
        for i in range(self.num_layers):
            d = getattr(self, f'down_conv_{i}')
            e = getattr(self, f'up_conv_{i}')
            t = soft(t - e(d(t)) + p1, getattr(self, f'lam_{i}'))
        return t
