#!/bin/bash
#SBATCH -J v12_nd
#SBATCH -p day
#SBATCH -c 2
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -o v12/nd_%j.out
# Re-run structural diff r18 netlist -> r22 netlist with lecg.py v2 (comment fix). Read-only; writes $SCR/v12/lec/netdiff_v2.txt
NPU=${NPU:-$HOME/npu}; SCR=${SCR:-/scratch/$USER}
N0=$NPU/chip3/syn/net_F2-n/netlist.v; N22=$SCR/gds_F2-n_r22/netlist.v
md5sum $N0 $N22 $SCR/v12/lecg.py
python3 -I $SCR/v12/lecg.py netdiff $N0 $N22 2>&1 | tee $SCR/v12/lec/netdiff_v2.txt
