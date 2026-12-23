#!/usr/bin/env bash
# End-to-end check of the whole pipeline (writes to runs_smoke/, delete afterwards).
#
#   DATA=data/prepared bash scripts/smoke_test.sh         # real data, full-size models,
#                                                         # 4 train / 2 val / 2 test subjects, 1 epoch
#   Without BraTS (tiny models, CPU, synthetic data):
#   python -m tests.make_synthetic_brats /tmp/fake_brats --n 10
#   python -m xdl.data.prepare --raw /tmp/fake_brats --out /tmp/xdl_fake --split-sizes 6 2 2
#   SMALL=1 DATA=/tmp/xdl_fake VERIFY_ARGS="--expect 6 2 2" bash scripts/smoke_test.sh
#
# Passes if it ends with "SMOKE TEST PASSED". The printed s/epoch of the full-size runs (real data)
# x (training subjects)/4 x (epochs) / 3600 = GPU-hours per full run (BraTS 2021: 847/4 x 60).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/prepared}
OUT=${OUT:-runs_smoke}
DEV=${DEVICE:-auto}
C="data.root=$DATA data.limit=4 data.val_limit=2 train.epochs=${EPOCHS:-1} train.batch_size=2 train.num_workers=0"
T="--runs-dir $OUT --device $DEV"
rm -rf "$OUT"
python -m xdl.data.verify "$DATA" ${VERIFY_ARGS:-} || { echo "data verification failed"; exit 1; }
python -m tests.test_analyses

if [[ "${SMALL:-0}" == "1" ]]; then
  ML="model.c_gamma=8 model.filters=[8,8,8] model.n_iterations=1"; ML1="model.c_gamma=8 model.filters=[8] model.n_iterations=1"
  CU="model.num_filters=8 model.num_layers=1"; UN="model.scales=2"
  DNC="model.depth=3 model.nf=8"; DRU="model.nc=[8,16,32,64] model.nb=1"; SRR="model.num_blocks=1 model.feats=8"
else
  ML=""; ML1=""; CU=""; UN=""; DNC=""; DRU=""; SRR=""
fi
# one of every model family and option
for r in dn_cunet3d_cnn dn_cunet3d_common dn_cunet3d_unique dn_cunet3d_target dn_cunet3d_g_t1_t2 \
         dn_cunet3d_cnn_noisyguid dn_cunet3d_cnn_gauss dn_cunet3d_cnn_r050 sr_cunet3d_lin; do
  python -m xdl.train configs/runs/$r.yaml $C $CU $T
done
python -m xdl.train configs/runs/dn_ml3_cnn.yaml $C $ML $T
python -m xdl.train configs/runs/sr_ml3_lin.yaml $C $ML $T
python -m xdl.train configs/runs/dn_ml3_cnn_nonneg.yaml $C $ML $T
python -m xdl.train configs/runs/dn_ml3_cnn_res.yaml $C $ML $T
python -m xdl.train configs/runs/dn_unet4.yaml $C $UN $T
python -m xdl.train configs/runs/dn_dncnn3d.yaml $C $DNC $T
python -m xdl.train configs/runs/dn_drunet3d.yaml $C $DRU $T
python -m xdl.train configs/runs/sr_srresnet.yaml $C $SRR $T
python -m xdl.train configs/runs/dn_ml3_cnn.yaml $C $ML $T      # resume check: must say "already finished"

python scripts/postprocess.py --runs-dir $OUT --out $OUT/results --device $DEV \
  --overrides data.root=$DATA data.limit=2 data.val_limit=2
echo "SMOKE TEST PASSED"
