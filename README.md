# Multimodal Hierarchical Sparse Coding for MRI Restoration: Unfolded Networks and Learned Representations

Code for the article

> A. Kršić, E. Van De Meersch, N. Ralević, S. Lazendić. *Multimodal Hierarchical Sparse Coding for MRI Restoration:
> Unfolded Networks and Learned Representations.* Mathematics (MDPI), 2026 (under review).

The repository contains the code to prepare the data, train and evaluate all networks of the article (CU-Net and the multilayer ML-CU-Net with multilayer pursuit modules, and all baselines), run the post-training analyses and the paired statistics, and check the trained networks against the step-size conditions and the guidance-routing theorem.

## Repository structure

```
xDL4mmMRI/
├── xdl/                      core scientific implementation (data, models, training, evaluation, metrics, analyses, statistics)
├── configs/                  final experimental configurations (one YAML file per reported model, run lists)
├── scripts/                  training, evaluation and mathematical analyses
├── tests/                    synthetic data and known-answer tests
├── data/xdl2021/             permitted reproducibility metadata (subject split, checksums, manifest, data freeze)
├── env/                      exact research environment snapshot (pip_freeze_final.txt)
├── exclusions_brats2021.txt  the 42 subjects excluded by the automated audit, with reasons
├── requirements.txt
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

Model names in the code: `cunet3d` is CU-Net, `mlcunet3d` is ML-CU-Net; the multilayer pursuit module is
`MMMLISTA3D` in `xdl/models/mmml.py`; suffix `_res` denotes the residual variant (-R).

## Installation

Python ≥ 3.10. Install PyTorch for your platform first (<https://pytorch.org/get-started/locally/>), then

```bash
pip install -e .                  # or: pip install -r requirements.txt
```

The exact package versions used for the article are in `env/pip_freeze_final.txt`.

## Data

The experiments use the training set of the RSNA-ASNR-MICCAI BraTS 2021 challenge (1251 subjects). The data are not redistributed here; obtain them from the challenge organisers under their terms of use.

```bash
# read-only audit of the whole cohort (geometry, labels, intensities, spatial support of the contrasts,
# slice windows, duplicate candidates); writes reports/brats2021_audit/ (subjects.csv, summary.json, ...)
python scripts/audit_brats2021.py --root /path/to/BraTS2021_Training_Data --out reports/brats2021_audit
# exclusions_brats2021.txt = every subject flagged in reports/brats2021_audit/subjects.csv
# prepare: eleven axial slices, 2x2 in-plane averaging, 11 x 95 x 75 voxels, brain and tumour masks
python -m xdl.data.prepare --raw /path/to/BraTS2021_Training_Data --out data/prepared \
       --exclude exclusions_brats2021.txt --split-sizes 847 181 181
# verify: split, checksums, shapes, intensities, duplicate subjects across sets
python -m xdl.data.verify data/prepared --expect 847 181 181
# compare with the split and the data used in the article
diff data/prepared/test.txt data/xdl2021/test.txt && diff data/prepared/checksums.sha256 data/xdl2021/checksums.sha256
```

`data/xdl2021/` holds the subject split, the checksums of the prepared data and the record of the data freeze
(`DATA_FREEZE.txt`); `verify_report.json` is from a repeated verification after the freeze, with the same result.

`configs/base.yaml` reads the prepared data from `data/prepared` (`data.root`).

## Training and evaluation

All learned models use one protocol (MSE loss, Adam 1e-4 multiplied by 0.9 every 9 epochs, batch 6, 60 epochs, checkpoint with the best validation PSNR inside the brain mask). Models still improving after 60 epochs are continued to 180 epochs by a fixed rule (`scripts/extend_runs.py`).

```bash
# one model
python -m xdl.train configs/runs/dn_ml3_cnn.yaml --runs-dir runs
# all models of a run list (one job per GPU; finished runs are skipped, interrupted runs resume)
python scripts/run_queue.py configs/runlists/P.txt --gpus 0,1 --extend
# evaluation of the baselines without training, post-training analyses, statistics tables
python scripts/postprocess.py --runs-dir runs --out results
```

Run lists: `P` models of the main comparisons (Rician noise, both tasks), `B` ablations and further training seeds, `G` Gaussian noise, matched noise levels and noisy guidance, `C` further seeds and the own-contrast ablation, `E` models continued to 180 epochs by the convergence rule (written by `scripts/extend_runs.py`);
`baselines.txt` lists the methods without training.

## Checks of the trained networks

```bash
python scripts/operator_norms.py --all       # operator norms and threshold signs (step-size conditions)
python scripts/guidance_jacobians.py --all   # Jacobians w.r.t. the guidance (guidance-routing theorem)
python scripts/objective_summary.py          # objective along the unfolded iterations (needs postprocess.py first)
```

## Synthetic experiments (no BraTS access needed)

```bash
python -m tests.make_synthetic_brats /tmp/fake_brats --n 10
python -m xdl.data.prepare --raw /tmp/fake_brats --out /tmp/xdl_fake --split-sizes 6 2 2
SMALL=1 DATA=/tmp/xdl_fake VERIFY_ARGS="--expect 6 2 2" bash scripts/smoke_test.sh   # tiny models, CPU
```

The smoke test trains one model of every family for one epoch, post-processes them and ends with
`SMOKE TEST PASSED`. Known-answer tests of the analyses and the statistics:
`python -m tests.test_analyses /tmp/xdl_fake` and `python -m tests.test_stats`.

## Third-party software

The baselines U-Net, DnCNN, DRUNet, wavelet denoising and BM3D use the implementations of
DeepInverse (https://deepinv.github.io). The code builds on PyTorch, scikit-image (SSIM),
scikit-learn (subject-level split), SciPy, NumPy, nibabel and PyYAML. Please cite the original
methods as referenced in the article.

## License

MIT (see `LICENSE`). The BraTS2021 data are subject to their own terms of use.

## Citation

Please cite the article above (the reference will be completed on publication).
