#!/bin/bash
# Synthesis step 1: prepare the tools (openroad/orfs container: Yosys + OpenROAD + Nangate45 library), synthesize the three key decode modules and run timing.
cd ~/chip3 || exit 1
IMG=openroad/orfs:latest
docker info > /dev/null 2>&1 || { echo "the docker service is not running (open Docker Desktop and enable WSL integration, or sudo service docker start)"; exit 1; }
docker image inspect $IMG > /dev/null 2>&1 || { echo "== pulling $IMG (several GB, takes a while the first time)"; docker pull $IMG || exit 1; }
python3 gen_rsqrt_lut.py > /dev/null 2>&1
[ -f dexp_lut.hex ] || python3 -c "
from gen_exp_lut import exp_lut
open('dexp_lut.hex', 'w').write(''.join('%08x\n' % int(v) for v in exp_lut()))"
docker run --rm -e SYN_STA_ONLY -e SYN_PERIOD -e SYN_TLIM --user $(id -u):$(id -g) -v $HOME/chip3:/work -w /work $IMG bash -c \
  "ls /OpenROAD-flow-scripts/flow/platforms; python3 syn/run_syn.py $*" 2>&1 | tee syn/s1_out.txt
