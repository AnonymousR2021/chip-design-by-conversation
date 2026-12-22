#!/bin/bash
#SBATCH -J v12_lecg
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -t 4:00:00
#SBATCH -o v12/lecg_%j.out
# GEMM-block equivalence evidence (read-only on all project/run dirs; writes only $SCR/v12/lec):
#  (1) structural proof: r18 netlist (synthesis, 9a4935eb) -> r22 netlist (01ad70dc) = only tied-on ICGs added (ICGU)
#  (2) eco25: merge the ICG clones back into their originals, then Kepler (ORFS's own config) 1_synth_lec vs merged 6_final
NPU=${NPU:-$HOME/npu}
SCR=${SCR:-/scratch/$USER}; SIF=$NPU/images/orfs.sif
E=$SCR/eco25; RB=orfs/results/asap7/gemm16x16x8/base; OB=orfs/objects/asap7/gemm16x16x8/base
N0=$NPU/chip3/syn/net_F2-n/netlist.v; N22=$SCR/gds_F2-n_r22/netlist.v
O=$SCR/v12/lec; P=$SCR/v12/lecg.py
case "$O" in $SCR/v12/*) ;; *) exit 1;; esac
rm -rf $O; mkdir -p $O
echo "== start $(date)  $(hostname)"
md5sum $N0 $N22 $E/$RB/1_synth_lec.v $E/$RB/6_final_lec.v $P | sed 's/^/   /'
echo "== (1) structural diff r18 netlist -> r22 netlist  $(date +%H:%M)"
python3 -I $P netdiff $N0 $N22 2>&1 | tee $O/netdiff.txt
echo "== (2a) merge ICG clones  $(date +%H:%M)"
python3 -I $P merge $E/$RB/1_synth_lec.v $E/$RB/6_final_lec.v $O/6_final_lec_mg.v 2>&1 | tee $O/merge.txt
grep -q "^MG OK" $O/merge.txt || { echo "merge stopped -> no LEC <<<"; exit 1; }
md5sum $O/6_final_lec_mg.v | sed 's/^/   /'
sed 's#/gds/orfs/results/asap7/gemm16x16x8/base/6_final_lec\.v#/lec/6_final_lec_mg.v#; s#^log_file:.*#log_file: /lec/kepler_check.log#' $E/$OB/6_final_lec_test.yml > $O/lec_mg.yml
echo "   config (no libs):"; grep -v "\.lib" $O/lec_mg.yml | sed 's/^/     | /'
grep -q "/lec/6_final_lec_mg.v" $O/lec_mg.yml || { echo "yml edit failed <<<"; exit 1; }
echo "== (2b) Kepler: 1_synth_lec vs merged 6_final  $(date +%H:%M)"
apptainer exec --cleanenv -B $E:/gds:ro -B $O:/lec $SIF bash -c "K=\$(ls /OpenROAD-flow-scripts/tools/install/*/bin/*kepler* 2>/dev/null | head -1); echo \"   Kepler: \$K\"; \$K --config /lec/lec_mg.yml > /lec/kepler_run.log 2>&1; echo \"   exit \$?\""
echo "   unsupported $(grep -ac 'Unsupported var' $O/kepler_check.log)  skipped $(grep -ac 'skipping output' $O/kepler_check.log)"
grep -a "size of\|SAT solver\|Circuits are\|No difference" $O/kepler_check.log $O/kepler_run.log | cut -c1-160 | tail -12 | sed 's/^/   /'
echo "LECG VERDICT: $(grep -ah 'Circuits are\|No difference' $O/kepler_check.log $O/kepler_run.log | tail -1 | sed 's/.*\] //')"
echo "== end $(date)"
