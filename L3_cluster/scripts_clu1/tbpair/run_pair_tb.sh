#!/bin/bash
#SBATCH -J npu_tbpair
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o logs/npu/tbpair_%j.txt
# tbpair: functional simulation of the 2-tile (1 cluster x 2 blocks = cluster head + 2 npu_tile). npu_tile.v unchanged (same as the frozen tile);
#   npu_array.v v3b adds parameter NBT (tiles actually placed per cluster, default = NB, default behavior unchanged): 2-tile = NCL 1, NBT 2, tile NB still 16
#   (NB sets the dn width 1292; with NB 2 it would be 1278 bits and not match the frozen tile macro).
#   tb_array.v changed so NCL / NB can be passed as parameters; theoretical round trip changed to the general form 2 NCL + 2 (REP + 1) NB + 3 (8 x 16 is still 115).
#   4 simulations (in parallel):
#     pair      1 x 2, REP 2, RDW = GUARD = 192   must PASS, round trip should be 17 cycles
#     pair_bad  1 x 2, REP 2, RDW = GUARD = 12    self-test: wait shorter than the round trip, must FAIL
#     full      8 x 16, REP 2, 192 / 192          regression: after the tb change the whole array must still PASS (round trip 115)
#     full_bad  8 x 16, REP 2, GUARD 64           self-test: must FAIL
#   Yosys: flip-flop count of the 1 x 2 top level (npu_tile as a black box) = cluster head + top-level registers (for the 2-tile ORFS run).
#   Usage: cd .../npu/jobs/tbpair && sbatch run_pair_tb.sh      (ONLY=ys: Yosys only, simulations not rerun)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif
D=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$D" || { echo "cannot enter $D <<<"; exit 1; }
echo "start $(date)  node $(hostname)  dir $D"
for f in npu_tile.v npu_array.v gemm_stub.v tb_array.v; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
md5sum npu_tile.v npu_array.v gemm_stub.v tb_array.v | sed 's/^/   /'
sim() {   # sim name NCL NBT REP RDW GUARD   (tile NB is always 16)
    local n=$1 o=out_$1; rm -rf $o; mkdir -p $o
    iverilog -g2012 -o $o/tb.vvp -s tb_array -Ptb_array.NCL=$2 -Ptb_array.NBT=$3 -Ptb_array.REP=$4 -Ptb_array.RDW=$5 -Ptb_array.GUARD=$6 \
        npu_tile.v npu_array.v gemm_stub.v tb_array.v > $o/iv.txt 2>&1 || { echo "compile failed" > $o/sim.txt; return; }
    timeout 3600 vvp -n $o/tb.vvp > $o/sim.txt 2>&1 || echo "vvp exit code $? (124 = timeout)" >> $o/sim.txt
}
if [ "${ONLY:-}" != ys ]; then
echo "== 1) iverilog simulation (4 in parallel)  $(date +%H:%M)"
sim pair     1  2 2 192 192 &
sim pair_bad 1  2 2  12  12 &
sim full     8 16 2 192 192 &
sim full_bad 8 16 2 192  64 &
wait
ok=1
for n in pair pair_bad full full_bad; do
    o=out_$n; echo "--- $n  (warnings $(grep -c warning $o/iv.txt 2>/dev/null))"
    grep -v warning $o/iv.txt | grep -i "error" | head -5 | sed 's/^/   /'
    grep -a "parameters\|^[0-9])\|^1b)\|round . requests received per cluster\|ARRAY_TB\|note\|timeout\|compile failed" $o/sim.txt | sed 's/^/   /'
    grep -a "ERR\|STUB_ERROR" $o/sim.txt | head -4 | sed 's/^/   /'
    pass=$(grep -c "ARRAY_TB PASS" $o/sim.txt); stub=$(grep -c "STUB_ERROR" $o/sim.txt)
    case $n in
        pair|full) if [ "$pass" = 1 ] && [ "$stub" = 0 ]; then echo "   => $n passed"; else echo "   => $n did not pass <<<"; ok=0; fi ;;
        *_bad)     if grep -q "ARRAY_TB FAIL" $o/sim.txt; then echo "   => self-test $n FAILED as expected"; else echo "   => self-test $n did not FAIL <<<"; ok=0; fi ;;
    esac
done
rt=$(grep -a "^1b)" out_pair/sim.txt | grep -oE "= [0-9]+ cycles" | head -1 | grep -oE "[0-9]+")
# the measurement has always been 1 cycle less than the stage count (8 x 16: 114 / 115, since tbv8; counting starts at the falling edge where the block number changes); the tb itself also allows +-1 cycle
awk -v r="${rt:-x}" 'BEGIN{exit !(r+0==r && r >= 16 && r <= 18)}' && echo "   1 x 2 measured round trip $rt cycles (theory 17, within +-1 cycle)" || { echo "   1 x 2 measured round trip ${rt:-?} cycles, theory 17 <<<"; ok=0; }
else ok=1; echo "== ONLY=ys: simulations skipped"; fi

echo "== 2) Yosys: 1 x 2 top level (npu_tile black box)"
o=out_ys_pair; rm -rf $o; mkdir -p $o
awk '/^module pipe_reg/,/^endmodule/' npu_tile.v > $o/pipe_reg.v
cp npu_array.v $o/
cat > $o/ys.ys << YS
read_verilog -lib -sv bb.v
read_verilog pipe_reg.v
read_verilog npu_array.v
chparam -set NCL 1 -set NBT 2 npu_array
hierarchy -check -top npu_array
proc; flatten; opt -purge; stat
YS
# npu_tile black box: ports as in the RTL (only names and directions needed)
python3 - npu_tile.v > $o/bb.v << 'PY'
import re, sys
s = open(sys.argv[1]).read()
m = re.search(r"module\s+npu_tile\s*#\((.*?)\)\s*\((.*?)\);", s, re.S)
print("(* blackbox *) module npu_tile #(" + m.group(1) + ") (" + m.group(2) + "); endmodule")
PY
# yosys in the ORFS container (as in tbv8)
apptainer exec --cleanenv -B $PWD/$o:/w --pwd /w $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && cd /w && yosys -q -s ys.ys -l ys.txt" > $o/run.txt 2>&1 \
  || { echo "   Yosys failed:"; tail -15 $o/ys.txt $o/run.txt 2>/dev/null; ok=0; }
grep -E "Number of cells|npu_tile|DFF|dff" $o/ys.txt | head -12 | sed 's/^/   /'
[ $ok = 1 ] && echo "TBPAIR OK" || echo "TBPAIR failed <<<"
echo "end $(date)"
