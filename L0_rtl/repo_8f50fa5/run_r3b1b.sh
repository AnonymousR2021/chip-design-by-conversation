#!/bin/bash
# R3b-1b: MLP fused H (cfg_vm bit1) + second-pass wide quantization (VW words/cycle). Per group: R C S MB Dm F I8 NBUF LAT THR WSRC FBN VW [extra]; default ML_VM=3
source ~/chip/venv/bin/activate 2>/dev/null
export PYTHONPATH=$PWD:$PYTHONPATH
CFGS=(
 "4 4 2 2 16 32 1 3 4 1 1 0 1"
 "4 4 2 2 16 32 1 3 4 1 1 0 2"
 "4 4 2 2 16 64 1 3 4 1 1 0 4"
 "4 4 2 2 16 64 1 3 4 1 1 0 4 ML_VM=2"
 "4 4 2 2 16 64 0 3 4 2 0 0 4"
 "4 4 4 1 32 64 1 4 5 3 1 0 4"
 "8 4 4 1 32 64 0 3 4 1 0 0 4"
 "4 8 2 2 32 128 1 3 4 2 1 0 4"
 "4 4 2 2 16 64 1 3 4 1 1 8 4"
 "4 4 4 1 32 64 1 4 5 3 1 8 4"
 "4 4 2 2 16 64 1 3 4 1 1 0 4 ML_NG=1 ML_BIAS=1"
 "4 4 2 2 16 64 1 3 4 1 1 8 4 ML_NG=1"
 "4 4 2 2 16 64 1 3 4 1 0 8 4 ML_L16=1 ML_CHSH=1"
 "4 8 4 2 32 128 1 3 4 1 1 8 4 ML_L16=1 ML_CHSH=1 ML_BIAS=1"
)
for c in "${CFGS[@]}"; do
  set -- $c
  rm -rf sim_build_mlp results.xml
  env ML_VM=3 ${14} ${15} ${16} ${17} ML_VW=${13} ML_FBN=${12} ML_R=$1 ML_C=$2 ML_S=$3 ML_MB=$4 ML_DM=$5 ML_F=$6 ML_I8=$7 ML_NBUF=$8 ML_LAT=$9 ML_THR=${10} ML_WSRC=${11} \
    make -f Makefile.mlp > mlp_r3b1b.log 2>&1
  if grep -aq "MLP R=" mlp_r3b1b.log && ! grep -aq "_ERROR" mlp_r3b1b.log; then grep -aE "MLP R=|FAIL=[1-9]" mlp_r3b1b.log | cut -c1-280 | head -3
  else echo "config [$c] has no result line or has _ERROR:"; grep -aE "_ERROR|rror|ssert|\[intermediate\]" mlp_r3b1b.log | grep -v "rror messages" | cut -c1-260 | head -6; fi
done
