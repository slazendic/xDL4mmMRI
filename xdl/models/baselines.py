"""Single-modality baselines of the article (target FLAIR only, guidance ignored).

Denoising
  dncnn3d   deepinv DnCNN, dim=3 (residual inside deepinv), trained with the common protocol
  drunet3d  deepinv DRUNet, dim=3, non-blind: receives the noise std of the input
  wavelet3d deepinv WaveletDictDenoiser, wvdim=3, threshold = factor * sigma (factor tuned on val)
  bm3d      deepinv BM3D applied slice by slice (2D algorithm), sigma = noise std of the input
Super-resolution
  srresnet2d  SRResNet (self-contained implementation), pre-upsampled input, upscale=1,
              applied slice by slice (2D single-image baseline)

Models with needs_sigma=True receive the per-volume noise std in standardised units
(known from the simulation, i.e. oracle noise level, as usual for non-blind denoisers).
"""
import math

import torch
import torch.nn as nn


class DnCNN3D(nn.Module):
    def __init__(self, depth=20, nf=64, **_):
        super().__init__()
        from deepinv.models import DnCNN
        self.net = DnCNN(in_channels=1, out_channels=1, depth=depth, nf=nf, pretrained=None, dim=3)

    def forward(self, x, y, return_components=False, sigma=None):
        out = self.net(x)
        return (out, {}) if return_components else out


class DRUNet3D(nn.Module):
    needs_sigma = True

    def __init__(self, nc=(64, 128, 256, 512), nb=4, **_):
        super().__init__()
        from deepinv.models import DRUNet
        self.net = DRUNet(in_channels=1, out_channels=1, nc=tuple(nc), nb=nb, pretrained=None, dim=3)

    def forward(self, x, y, return_components=False, sigma=None):
        s = sigma.view(-1, 1, 1, 1, 1).to(x) if torch.is_tensor(sigma) else sigma
        out = self.net(x, s)
        return (out, {}) if return_components else out


class Wavelet3D(nn.Module):
    needs_sigma = True
    tune_grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]   # threshold factors tried on the validation set

    def __init__(self, ths_factor=1.0, level=3, **_):
        super().__init__()
        from deepinv.models import WaveletDictDenoiser
        self.den = WaveletDictDenoiser(level=level, wvdim=3)
        self.ths_factor = ths_factor
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x, y, return_components=False, sigma=None):
        outs = [self.den(x[i:i + 1], ths=float(self.ths_factor * float(sigma[i]))) for i in range(len(x))]
        out = torch.cat(outs)
        return (out, {}) if return_components else out


class BM3DSlices(nn.Module):
    needs_sigma = True

    def __init__(self, **_):
        super().__init__()
        from deepinv.models import BM3D
        self.den = BM3D()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x, y, return_components=False, sigma=None):
        xc = x.detach().cpu()
        out = torch.empty_like(xc)
        for i in range(len(xc)):
            s = float(sigma[i])
            for k in range(xc.shape[2]):
                out[i, :, k] = self.den(xc[i:i + 1, :, k], s)[0]
        out = out.to(x.device)
        return (out, {}) if return_components else out


# ---------------- SRResNet (Ledig et al., 2017): 2D single-image super-resolution baseline -------------
class _ResidualBlock(nn.Module):
    def __init__(self, feats, actv, norm):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(feats, feats, 3, 1, 1), norm(feats), actv(),
                                    nn.Conv2d(feats, feats, 3, 1, 1), norm(feats))

    def forward(self, x):
        return x + self.layers(x)


class SRResNet2D(nn.Module):
    def __init__(self, num_blocks=16, im_c=1, feats=64, upscale=1, actv=nn.PReLU, final_kernel_size=9):
        super().__init__()
        norm = nn.BatchNorm2d
        self.fe = nn.Sequential(nn.Conv2d(im_c, feats, 9, 1, 4), actv())
        self.blocks = nn.Sequential(*[_ResidualBlock(feats, actv, norm) for _ in range(num_blocks)])
        self.post_blocks = nn.Sequential(nn.Conv2d(feats, feats, 3, 1, 1), norm(feats))
        n_up = int(math.log2(upscale))
        self.upsampling = nn.Sequential(*[nn.Sequential(nn.Conv2d(feats, feats * 4, 3, 1, 1), nn.PixelShuffle(2), actv())
                                          for _ in range(n_up)])
        p = (final_kernel_size - 1) // 2
        self.final_conv = nn.Sequential(nn.Conv2d(feats, im_c, final_kernel_size, 1, p))

    def forward(self, x):
        f = self.fe(x)
        t = f + self.post_blocks(self.blocks(f))
        return self.final_conv(self.upsampling(t))


class SRResNetSlices(nn.Module):
    """Pre-upsampled 2D SRResNet applied to every axial slice of the volume."""

    def __init__(self, num_blocks=16, feats=64, **_):
        super().__init__()
        self.net = SRResNet2D(num_blocks=num_blocks, feats=feats, upscale=1)

    def forward(self, x, y, return_components=False, sigma=None):
        B, C, D, H, W = x.shape
        s = x.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
        out = self.net(s).reshape(B, D, C, H, W).permute(0, 2, 1, 3, 4).contiguous()
        return (out, {}) if return_components else out
