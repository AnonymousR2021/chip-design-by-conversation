#!/bin/bash
#SBATCH -J v12_icgu
#SBATCH -p day
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o v12/icgu_%j.out
# Isolated re-run of the ICGU step of round 22 (icg_ungated.py) -> compare with gds_F2-n_r22/netlist.v.
# Read-only on all sources; writes only $SCR/v12/icgu.
NPU=${NPU:-$HOME/npu}; SCR=${SCR:-/scratch/$USER}
NET=$(readlink -f $NPU/chip3)/syn/net_F2-n; ICGU=$SCR/clkpwr/icg_ungated.py; POSF=$SCR/clkpwr/ffpos.txt
REF=$SCR/gds_F2-n_r22/netlist.v; O=$SCR/v12/icgu
rm -rf $O; mkdir -p $O $SCR/v12/r22src
echo "== start $(date)  $(hostname)"
echo "== script versions (used path vs r22b.tgz copy vs jobs)"
[ -d $SCR/v12/r22src/r22b ] || { mkdir -p $SCR/v12/r22src/r22b; tar xzf $SCR/r22b.tgz -C $SCR/v12/r22src/r22b; }
ls -la --time-style=full-iso $ICGU $POSF | sed 's/^/   /'
md5sum $ICGU $SCR/v12/r22src/r22b/icg_ungated.py $NPU/jobs/step_gds_r22.sh $SCR/v12/r22src/r22b/step_gds_r22.sh 2>&1 | sed 's/^/   /'
cmp -s $ICGU $SCR/v12/r22src/r22b/icg_ungated.py && echo "   ICGU script: used == r22b copy" || echo "   ICGU script: used != r22b copy"
echo "== inputs"; md5sum $NET/netlist.v $NET/netlist_src.v $POSF $REF | sed 's/^/   /'
echo "== re-run  $(date +%H:%M)"
cp $ICGU $POSF $O/
python3 -I $ICGU $NET/netlist.v $NET/netlist_src.v $O/netlist.v 64 --pos=$POSF > $O/icgu.txt 2>&1
tail -3 $O/icgu.txt | sed 's/^/   /'
cmp -s $O/icgu.txt $SCR/gds_F2-n_r22/icgu.txt && echo "   icgu.txt log SAME as r22" || echo "   icgu.txt log differs from r22"
md5sum $O/netlist.v | sed 's/^/   /'
if cmp -s $O/netlist.v $REF; then echo "ICGU_RERUN netlist SAME (bit-identical with r22)"; else echo "ICGU_RERUN netlist DIFF"; cmp $O/netlist.v $REF | head -2; fi
echo "== end $(date)"
