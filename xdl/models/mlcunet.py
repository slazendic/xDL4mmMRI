"""Multimodal multilayer CU-Net (ML-CU-Net): multilayer pursuit modules (MMMLISTA3D, xdl/models/mmml.py)
for the unique code of every contrast and for the common code, and a decoder out = H_u u + H_c c.

Options (the first value is the default)
  depth          : L (number of multilayer dictionaries)
  init           : 'linear' (sum_m Phi_m x_m) | 'cnn' (CNN initializer of gamma on cat(x_m))
  unique_inputs  : 'all' (every unique module sees all contrasts)
                   'own' (unique module m sees only contrast m; own-contrast ablation)
  branches       : 'both' | 'common_only' | 'unique_only'
  cfpm           : 'mmml' (multilayer pursuit for the common code) | 'lcsc'
  shallow        : 'raw' (shallow threshold lambda_0 used as is; L = 1 and L = 2 models)
                   | 'softplus' (lambda_0 = softplus(.) >= 0; L = 3 models)
  deep_threshold : 'free' (deep thresholds used as is, may become negative) | 'nonneg'
  step           : 'unit' | 'learned' (learned positive step size in every pursuit module)
  shallow_per_channel : False (one shallow threshold per module) | True (one per code channel)
  residual_input : False | True (output = input + H_u u + H_c c; the decomposition then
                   describes the correction, not the image)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cunet import Decoder3D
from .lcsc import LCSC3D
from .mmml import MMMLISTA3D


class MLCUNet3D(nn.Module):
    def __init__(self, num_guiding=3, depth=3, init='linear', unique_inputs='all', branches='both',
                 cfpm='mmml', shallow='softplus', deep_threshold='free', n_iterations=4,
                 c_gamma=64, filters=None, kernel_size=3, step='unit', step_init=0.2,
                 shallow_per_channel=False, residual_input=False, zero_init_output=False):
        super().__init__()
        assert branches in ('both', 'common_only', 'unique_only')
        assert unique_inputs in ('all', 'own') and cfpm in ('mmml', 'lcsc')
        assert shallow in ('raw', 'softplus')
        self.G, self.branches, self.unique_inputs = num_guiding, branches, unique_inputs
        self.cfpm, self.shallow, self.pad = cfpm, shallow, kernel_size // 2
        self.residual_input = residual_input
        self.mods = ['x'] + [f'y{i + 1}' for i in range(num_guiding)]
        k = kernel_size
        filters = filters or [64] * depth

        def phi(name):
            if not hasattr(self, name):
                P = nn.Parameter(torch.empty(c_gamma, 1, k, k, k))
                nn.init.xavier_uniform_(P)
                setattr(self, name, P)

        def lam(a):
            shape = (1, c_gamma, 1, 1, 1) if shallow_per_channel else (1, 1, 1, 1, 1)
            setattr(self, self._lam_name(a), nn.Parameter(torch.full(shape, 0.01)))

        mm = lambda n: MMMLISTA3D(n, depth, n_iterations, c_gamma, filters, k, init, deep_threshold, step, step_init)
        # unique modules
        ufem = {'both': self.mods, 'unique_only': ['x'], 'common_only': []}[branches]
        self.ufem_mods = ufem
        for a in ufem:
            ins = self.mods if unique_inputs == 'all' else [a]
            for b in ins:
                phi(f'Phi_{a}_{b}')
            lam(a)
        name = {'x': 'net_u'}
        for i in range(num_guiding):
            name[f'y{i + 1}'] = f'net_v{i + 1}'
        self._net_name = name
        for a in ufem:
            setattr(self, name[a], mm(len(self.mods) if unique_inputs == 'all' else 1))
        # common module
        if branches != 'unique_only':
            if cfpm == 'mmml':
                for b in self.mods:
                    phi(f'Phi_c_{b}')
                lam('c')
                self.net_z = mm(len(self.mods))
            else:
                self.net_z = LCSC3D(len(self.mods), c_gamma, n_iterations, k, init)
        self.decoder = Decoder3D(c_gamma, k)
        if zero_init_output:
            nn.init.zeros_(self.decoder.conv_1.weight)
            nn.init.zeros_(self.decoder.conv_2.weight)

    def _lam_name(self, a):
        return f'lam_{a}_raw' if self.shallow == 'softplus' else f'lam_{a}'

    def shallow_lam(self, a):
        raw = getattr(self, self._lam_name(a))
        return F.softplus(raw) + 1e-6 if self.shallow == 'softplus' else raw

    def _unique(self, a, xs, trace=False):
        if self.unique_inputs == 'all':
            ins, phis = xs, [getattr(self, f'Phi_{a}_{b}') for b in self.mods]
        else:
            ins, phis = [xs[self.mods.index(a)]], [getattr(self, f'Phi_{a}_{a}')]
        return getattr(self, self._net_name[a])(ins, phis, self.shallow_lam(a), trace=trace)

    def _common(self, ps, trace=False):
        if self.cfpm == 'lcsc':
            return None, None, self.net_z(torch.cat(ps, 1))
        phis = [getattr(self, f'Phi_c_{b}') for b in self.mods]
        return self.net_z(ps, phis, self.shallow_lam('c'), trace=trace)

    def forward(self, x, y, return_components=False, trace=False):
        G = y.shape[1]
        assert G == self.G, f'model built for G={self.G}, got {G}'
        xs = [x] + [y[:, i] for i in range(G)]
        traces, comps = {}, {}

        def run(fn, key, *a):
            r = fn(*a, trace=trace)
            if trace and len(r) == 4:
                traces[key] = r[3]
            return r[2]

        if self.branches == 'common_only':
            z = run(self._common, 'common', xs)
            rec_c = self.decoder.conv_2(z)
            out, rec_u = rec_c, torch.zeros_like(x)
        else:
            u = {a: run(self._unique, a, a, xs) for a in self.ufem_mods}
            rec_u = self.decoder.conv_1(u['x'])
            if self.branches == 'unique_only':
                out, rec_c = rec_u, torch.zeros_like(x)
            else:
                ps = [xs[i] - F.conv_transpose3d(u[m], getattr(self, f'Phi_{m}_{m}'), padding=self.pad)
                      for i, m in enumerate(self.mods)]
                z = run(self._common, 'common', ps)
                rec_c = self.decoder.conv_2(z)
                out = rec_u + rec_c
                comps['residual_x'] = ps[0]
        if self.residual_input:
            out = out + x
        if return_components or trace:
            comps.update(unique=rec_u, common=rec_c)
            if trace:
                comps['trace'] = traces
            return out, comps
        return out
