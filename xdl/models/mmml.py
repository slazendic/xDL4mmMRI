"""Multimodal multilayer ISTA (the multilayer pursuit module of ML-CU-Net), depth L = 1, 2, 3, ...
Unrolls the multilayer ISTA of Sulam, Aberdam, Beck and Elad (IEEE TPAMI 2020) for several contrasts.

K unrolled iterations with linear or CNN initialization of the deepest code. The shared analysis
dictionaries Phi_m are owned by the parent model and passed to forward(), so they are counted once.

Parameters: D1..DL (deep dictionaries), lam1..lamL (deep thresholds), gamma_initializer.net.* (CNN init).
deep_threshold: 'free'    -> lam_j used as is (default; may become negative)
                'nonneg'  -> softplus(lam_j) (non-negative-threshold ablation)
step:           'unit'    -> gamma_hat - grad (default)
                'learned' -> gamma_hat - eta * grad, eta = softplus(eta_raw) > 0, initialised at step_init
                             (ISTA converges for eta < 2 / ||sum_m Phi_m Phi_m^T||)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lcsc import soft

NONNEG_INIT = math.log(math.expm1(1e-3))  # softplus(raw) = 1e-3 at start


class CNNGammaInitializer3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=64, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, width, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv3d(width, width, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv3d(width, out_channels, 3, padding=1, bias=True))

    def forward(self, xs):
        return self.net(torch.cat(xs, dim=1))


class MMMLISTA3D(nn.Module):
    def __init__(self, n_inputs, depth=3, n_iterations=4, c_gamma=64, filters=None,
                 kernel_size=3, init='linear', deep_threshold='free', step='unit', step_init=0.2):
        super().__init__()
        self.n_inputs, self.depth, self.n_iterations = n_inputs, depth, int(n_iterations)
        self.pad = kernel_size // 2
        self.deep_threshold = deep_threshold
        filters = list(filters or [64] * depth)
        assert len(filters) == depth
        chans = [c_gamma] + filters
        lam0 = NONNEG_INIT if deep_threshold == 'nonneg' else 0.0
        for j in range(1, depth + 1):
            D = nn.Parameter(torch.empty(chans[j], chans[j - 1], kernel_size, kernel_size, kernel_size))
            nn.init.xavier_uniform_(D)
            setattr(self, f'D{j}', D)
            setattr(self, f'lam{j}', nn.Parameter(torch.full((1, chans[j], 1, 1, 1), lam0)))
        if init == 'cnn':
            self.gamma_initializer = CNNGammaInitializer3D(n_inputs, c_gamma)
        elif init != 'linear':
            raise ValueError(f'unknown init {init!r}')
        self.init = init
        self.step = step
        if step == 'learned':
            self.eta_raw = nn.Parameter(torch.tensor(math.log(math.expm1(step_init))))
        elif step != 'unit':
            raise ValueError(f'unknown step {step!r}')

    def eta(self):
        return F.softplus(self.eta_raw) if self.step == 'learned' else 1.0

    def D(self, j):
        return getattr(self, f'D{j}')

    def lam(self, j):
        raw = getattr(self, f'lam{j}')
        return F.softplus(raw) if self.deep_threshold == 'nonneg' else raw

    def synthesize(self, g_deep):
        """gamma_L -> [gamma_L_hat, ..., gamma_1_hat, gamma_hat] (top-down)."""
        hats = [g_deep]
        for j in range(self.depth, 0, -1):
            hats.append(F.conv_transpose3d(hats[-1], self.D(j), padding=self.pad))
        return hats[::-1]  # index j -> gamma_j_hat, index 0 -> gamma_hat

    def data_fit(self, code, xs, Phis):
        return 0.5 * sum(((F.conv_transpose3d(code, P, padding=self.pad) - x) ** 2).sum((1, 2, 3, 4))
                         for x, P in zip(xs, Phis)).mean()

    def forward(self, xs, Phis, lam, trace=False):
        assert len(xs) == len(Phis) == self.n_inputs
        p = self.pad
        if self.init == 'cnn':
            z = self.gamma_initializer(xs)
        else:
            z = sum(F.conv3d(x, P, padding=p) for x, P in zip(xs, Phis))
        gamma = soft(z, lam)
        g = [gamma]
        for j in range(1, self.depth + 1):
            g.append(F.relu(F.conv3d(g[-1], self.D(j), padding=p) - self.lam(j)))
        hist = []
        for _ in range(self.n_iterations):
            hats = self.synthesize(g[-1])
            gamma_hat = hats[0]
            grad = sum(F.conv3d(F.conv_transpose3d(gamma_hat, P, padding=p) - x, P, padding=p)
                       for x, P in zip(xs, Phis))
            g[0] = soft(gamma_hat - self.eta() * grad, lam)
            for j in range(1, self.depth + 1):
                g[j] = F.relu(hats[j] - F.conv3d(hats[j - 1] - g[j - 1], self.D(j), padding=p)
                              - self.lam(j))
            if trace:
                gh = self.synthesize(g[-1])[0]
                hist.append({'fit_gamma_hat': float(self.data_fit(gh, xs, Phis)),
                             'fit_gamma': float(self.data_fit(g[0], xs, Phis)),
                             'l1_gamma': float(g[0].abs().sum((1, 2, 3, 4)).mean()),
                             'consistency': float(((g[0] - gh) ** 2).sum((1, 2, 3, 4)).mean().sqrt())})
        gamma_hat = self.synthesize(g[-1])[0]
        if trace:
            return g[-1], g[0], gamma_hat, hist
        return g[-1], g[0], gamma_hat
