"""Model registry: build_model(cfg['model'], num_guiding); run(model, x, y, sigma)."""
from .baselines import BM3DSlices, DnCNN3D, DRUNet3D, SRResNetSlices, Wavelet3D
from .cunet import CUNet3D
from .mlcunet import MLCUNet3D
from .unet import Identity, UNet3D

REGISTRY = {'cunet3d': CUNet3D, 'mlcunet3d': MLCUNet3D, 'unet3d': UNet3D, 'identity': Identity,
            'dncnn3d': DnCNN3D, 'drunet3d': DRUNet3D, 'wavelet3d': Wavelet3D, 'bm3d': BM3DSlices,
            'srresnet2d': SRResNetSlices}
NO_TRAINING = ('identity', 'wavelet3d', 'bm3d')


def build_model(mcfg, num_guiding):
    m = dict(mcfg)
    arch = m.pop('arch')
    if arch not in REGISTRY:
        raise ValueError(f'unknown arch {arch!r}; choose from {sorted(REGISTRY)}')
    if arch in ('cunet3d', 'mlcunet3d', 'unet3d'):
        return REGISTRY[arch](num_guiding=num_guiding, **m)
    return REGISTRY[arch](**m)


def run(model, x, y, sigma=None, **kw):
    """Forward pass; passes the noise std to models that need it (non-blind baselines)."""
    if getattr(model, 'needs_sigma', False):
        return model(x, y, sigma=sigma, **kw)
    return model(x, y, **kw)


def count_parameters(model):
    """Unique trainable tensors (shared Phi counted once)."""
    seen, n = set(), 0
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            n += p.numel()
    return n
