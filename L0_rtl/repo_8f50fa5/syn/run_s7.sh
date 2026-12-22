#!/bin/bash
# switch to ASAP7 (7nm predictive process, TT typical corner, 1 GHz target): the same three modules, synthesis -> timing -> quick placement -> buffering -> timing
cd ~/chip3 || exit 1
IMG=openroad/orfs:latest
docker info > /dev/null 2>&1 || { echo "the docker service is not running"; exit 1; }
docker run --rm -e SYN_PDK=asap7 -e SYN_STA_ONLY -e SYN_PERIOD -e SYN_TLIM -e SYN_CG -e SYN_PWRONLY -e SYN_OUTD -e SYN_NOSTA -e SYN_VCD -e SYN_NPATH -e SYN_BOOTH --user $(id -u):$(id -g) -v $HOME/chip3:/work -w /work $IMG bash -c \
  "python3 syn/run_syn.py $*" 2>&1 | tee syn/s7_out.txt
