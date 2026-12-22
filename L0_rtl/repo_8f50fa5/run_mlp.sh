#!/bin/bash
# per group: R C S MB Dm F I8 NBUF LAT THR WSRC
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
CFGS=(
 "4 4 2 2 16 16 1 3 4 1 1"
 "4 4 2 2 16 16 0 3 4 2 0"
 "4 4 4 1 32 32 1 4 5 3 1"
 "8 4 4 1 32 32 0 3 4 1 0"
 "4 8 2 2 32 16 1 3 4 2 1"
)
for c in "${CFGS[@]}"; do
  set -- $c
  rm -rf sim_build_mlp results.xml
  ML_R=$1 ML_C=$2 ML_S=$3 ML_MB=$4 ML_DM=$5 ML_F=$6 ML_I8=$7 ML_NBUF=$8 ML_LAT=$9 ML_THR=${10} ML_WSRC=${11} \
    make -f Makefile.mlp > mlp.log 2>&1
  if grep -q "MLP R=" mlp.log; then grep -E "MLP R=|FAIL|got |want " mlp.log | head -8; else echo "config [$c] has no result line, last output:"; tail -25 mlp.log; fi
done
