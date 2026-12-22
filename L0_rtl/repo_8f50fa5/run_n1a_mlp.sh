#!/bin/bash
# N1a: per-channel shift / 16-bit activation table. Per group: R C S MB Dm F I8 NBUF LAT THR WSRC NG BIAS CHSH L16
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for c in "4 4 2 2 16 16 1 3 4 1 1 0 0 1 0" "4 4 2 2 16 16 1 3 4 1 1 0 0 0 1" "4 4 2 2 16 16 1 3 4 1 1 0 1 1 1" "4 4 2 3 8 4 1 3 4 1 1 1 1 1 1" "8 4 4 1 32 32 0 3 4 1 0 0 1 1 1" "4 8 2 2 32 16 1 3 4 2 1 1 0 1 1" "4 4 4 1 32 32 1 4 5 3 1 0 0 1 1"; do
  set -- $c
  rm -rf sim_build_mlp results.xml
  ML_R=$1 ML_C=$2 ML_S=$3 ML_MB=$4 ML_DM=$5 ML_F=$6 ML_I8=$7 ML_NBUF=$8 ML_LAT=$9 ML_THR=${10} ML_WSRC=${11} ML_NG=${12} ML_BIAS=${13} ML_CHSH=${14} ML_L16=${15} \
    make -f Makefile.mlp > mlp_n1a.log 2>&1
  if grep -aq "MLP R=" mlp_n1a.log; then grep -aE "MLP R=|FAIL=|AssertionError|wrong gate [1-9]" mlp_n1a.log | cut -c1-300 | head -4; else echo "config [$c] has no result line:"; grep -aE "Error|error|ssert" mlp_n1a.log | head -5; fi
done
