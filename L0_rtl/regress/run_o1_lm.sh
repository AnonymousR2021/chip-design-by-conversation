#!/bin/bash
# O1: multi-layer hardware loop layer_loop with all vector modes on (LM_VM=63, VW=2: configs where F/C have a factor 2; wide quantization requires F/C to be multiples of VW). Per group: R C S MB DM H D F I8 NBUF LAT THR WSRC NL
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 mk_loop.py || exit 1
CFGS=(
 "4 4 2 2 16 2 8 32 1 3 4 1 1 2"
 "4 4 4 2 32 2 16 32 0 4 5 3 0 3"
 "8 4 2 1 16 1 8 8 1 2 4 1 1 2"
 "4 8 4 4 32 2 16 64 0 3 4 2 0 1"
)
for c in "${CFGS[@]}"; do
  set -- $c
  rm -rf sim_build_lm results.xml
  LM_VM=${LMVM:-63} LC_VW=2 LM_NL=${14} LC_R=$1 LC_C=$2 LC_S=$3 LC_MB=$4 LC_DM=$5 LC_H=$6 LC_D=$7 LC_F=$8 LC_I8=$9 LC_NBUF=${10} LC_LAT=${11} LC_THR=${12} LC_WSRC=${13} \
    make -f Makefile.lm > lm.log 2>&1
  if grep -q "LC R=" lm.log; then grep -E "LC R=|\[program\]|\[feedback\]|FAIL" lm.log | cut -c1-260 | head -10; else echo "config [$c] has no result line:"; grep -E "feedback|ERROR|Error|error" lm.log | cut -c1-260 | head -12; tail -8 lm.log; fi
done
