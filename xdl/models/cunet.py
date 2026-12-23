"""3D CU-Net (LCSC-based) with ablation switches.
Follows the CU-Net of Deng and Dragotti (IEEE TPAMI 2021), extended to three dimensions.

branches:
  'both'        : out = H_u u + H_c c                      (default, the model of the article)
  'common_only' : no unique branches; c = LCSC([x, y_1..y_G]); out = H_c c
  'unique_only' : no common branch; out = H_u u, u = LCSC(x). Guidance is unused,
                  because LCSC unique modules see only their own contrast.
num_guiding = 0 gives the target-only model (unique + common computed on x alone).
residual_input=True: output = input + H_u u + H_c c (decomposition describes the correction).
zero_init_output=True: decoder starts at zero (with residual_input: starts as the identity).
"""
import torch
import torch.nn as nn

from .lcsc import LCSC3D


class Decoder3D(nn.Module):
    def __init__(self, num_filters=64, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.conv_1 = nn.Conv3d(num_filters, 1, kernel_size, padding=pad, bias=False)
        self.conv_2 = nn.Conv3d(num_filters, 1, kernel_size, padding=pad, bias=False)
        nn.init.xavier_uniform_(self.conv_1.weight)
        nn.init.xavier_uniform_(self.conv_2.weight)


class CUNet3D(nn.Module):
    def __init__(self, num_guiding=3, init='linear', branches='both', num_filters=64,
                 num_layers=4, kernel_size=3, residual_input=False, zero_init_output=False):
        super().__init__()
        self.residual_input = residual_input
        assert branches in ('both', 'common_only', 'unique_only'), branches
        self.num_guiding, self.branches = num_guiding, branches
        pad = kernel_size // 2
        mk = lambda c: LCSC3D(c, num_filters, num_layers, kernel_size, init)
        conv = lambda: nn.Conv3d(num_filters, 1, kernel_size, padding=pad, bias=False)
        if branches != 'common_only':
            self.net_u = mk(1)
        if branches == 'both':
            self.conv_u = conv()
            nn.init.xavier_uniform_(self.conv_u.weight)
            self.net_v_list = nn.ModuleList([mk(1) for _ in range(num_guiding)])
            self.conv_v_list = nn.ModuleList([conv() for _ in range(num_guiding)])
            for c in self.conv_v_list:
                nn.init.xavier_uniform_(c.weight)
        if branches != 'unique_only':
            self.net_z = mk(num_guiding + 1)
        self.decoder = Decoder3D(num_filters, kernel_size)
        if zero_init_output:  # with residual_input: the untrained network returns its input exactly
            nn.init.zeros_(self.decoder.conv_1.weight)
            nn.init.zeros_(self.decoder.conv_2.weight)

    def forward(self, x, y, return_components=False):
        G = y.shape[1]
        assert G == self.num_guiding, f'model built for G={self.num_guiding}, got {G}'
        comps = {}
        if self.branches == 'common_only':
            z = self.net_z(torch.cat([x] + [y[:, i] for i in range(G)], dim=1))
            rec_c = self.decoder.conv_2(z)
            out, rec_u = rec_c, torch.zeros_like(x)
        elif self.branches == 'unique_only':
            u = self.net_u(x)
            rec_u = self.decoder.conv_1(u)
            out, rec_c = rec_u, torch.zeros_like(x)
        else:
            u = self.net_u(x)
            p_x = x - self.conv_u(u)
            p_y = [y[:, i] - self.conv_v_list[i](self.net_v_list[i](y[:, i])) for i in range(G)]
            z = self.net_z(torch.cat([p_x] + p_y, dim=1))
            rec_u, rec_c = self.decoder.conv_1(u), self.decoder.conv_2(z)
            out = rec_u + rec_c
            comps['residual_x'] = p_x
        if self.residual_input:
            out = out + x
        if return_components:
            comps.update(unique=rec_u, common=rec_c)
            return out, comps
        return out
