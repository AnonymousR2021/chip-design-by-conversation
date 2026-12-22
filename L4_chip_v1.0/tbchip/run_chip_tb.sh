#!/bin/bash
#SBATCH -J npu_tbchip
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/npu/tbchip_%j.txt
# v3 (12-12, plan B'): glue_s2 gets a falling-edge lockup stage s3. Cycle function same as v2, round trip still 119 (judgment unchanged); chip_bad / chip_bad2 must still FAIL.
# tbchip (12-07): functional simulation of the 128-tile chip top npu_chip.v (8 frozen 16-tile cores = npu_array NCL 1 / NBT 16, plus top-level glue).
#   npu_tile.v / npu_array.v / gemm_stub.v unchanged (same copies as the frozen tile / 16-tile); tb_array.v gets `define CHIP (DUT replaced by npu_chip, same ports,
#   theoretical round trip v2 (12-10 repeater chains) = 101 in the core + 9 broadcast + 9 collect = 119; v1 was 104).
#   3 simulations (in parallel):
#     chip      CHIP, 8 x 16, REP 2, RDW = GUARD = 192   must PASS (single-block write/read of 128 blocks / round trip / broadcast write / two rounds of credit flow control + folded result)
#     chip_bad  CHIP, 8 x 16, REP 2, RDW = GUARD = 64    self-test: waiting shorter than the round trip (about 104), must FAIL
#     full      original npu_array, 8 x 16, REP 2, 192 / 192   control: the original single chain must still PASS (round trip 115)
#   Usage: cd .../npu/jobs/tbpair && sbatch run_chip_tb.sh
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
D=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$D" || { echo "cannot enter $D <<<"; exit 1; }
echo "start $(date)  node $(hostname)  dir $D"
for f in npu_tile.v npu_array.v npu_chip.v gemm_stub.v tb_array.v; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
md5sum npu_tile.v npu_array.v npu_chip.v gemm_stub.v tb_array.v | sed 's/^/   /'
which iverilog vvp > /dev/null 2>&1 || { echo "no iverilog / vvp in PATH <<<"; exit 1; }
sim() {   # sim name isCHIP NCL NBT REP RDW GUARD
    local n=$1 o=out_$1 def=""; rm -rf $o; mkdir -p $o
    [ "$2" = 1 ] && def="-DCHIP"
    iverilog -g2012 $def -o $o/tb.vvp -s tb_array -Ptb_array.NCL=$3 -Ptb_array.NBT=$4 -Ptb_array.REP=$5 -Ptb_array.RDW=$6 -Ptb_array.GUARD=$7 \
        npu_tile.v npu_array.v npu_chip.v gemm_stub.v tb_array.v > $o/iv.txt 2>&1 || { echo "compile failed" > $o/sim.txt; return; }
    timeout 5400 vvp -n $o/tb.vvp > $o/sim.txt 2>&1 || echo "vvp exit code $? (124 = timeout)" >> $o/sim.txt
}
echo "== iverilog simulation (4 in parallel)  $(date +%H:%M)"
sim chip     1 8 16 2 192 192 &
sim chip_bad 1 8 16 2  64  64 &
sim chip_bad2 1 8 16 2 112 112 &   # v2: wait 112 cycles < new round trip 119 (but > v1's 104) -> must FAIL, proving the repeater-chain cycles are really there
sim full     0 8 16 2 192 192 &
wait
echo "   simulation finished $(date +%H:%M)"
ok=1
for n in chip chip_bad chip_bad2 full; do
    o=out_$n; echo "--- $n  (warnings $(grep -c -i warning $o/iv.txt 2>/dev/null))"
    grep -v -i warning $o/iv.txt | grep -i "error" | head -5 | sed 's/^/   /'
    grep -i "width\|port" $o/iv.txt | head -5 | sed 's/^/   [iv] /'
    grep -a "DUT\|parameters\|^[0-9])\|^1b)\|round . requests received per cluster\|ARRAY_TB\|note\|timeout\|compile failed\|exit code" $o/sim.txt | sed 's/^/   /'
    grep -a "ERR\|STUB_ERROR" $o/sim.txt | head -4 | sed 's/^/   /'
    pass=$(grep -c "ARRAY_TB PASS" $o/sim.txt); stub=$(grep -c "STUB_ERROR" $o/sim.txt)
    case $n in
        chip|full) if [ "$pass" = 1 ] && [ "$stub" = 0 ]; then echo "   => $n passed"; else echo "   => $n failed <<<"; ok=0; fi ;;
        *_bad*)    if grep -q "ARRAY_TB FAIL" $o/sim.txt; then echo "   => self-test $n FAILed as expected"; else echo "   => self-test $n did not FAIL <<<"; ok=0; fi ;;
    esac
done
for n in chip full; do
  rt=$(grep -a "^1b)" out_$n/sim.txt | grep -oE "= [0-9]+ cycles" | head -1 | grep -oE "[0-9]+")
  ex=$([ $n = chip ] && echo 119 || echo 115)   # v2 (12-10): repeater chains, farthest core 101 + 9 + 9
  # measured always 1 cycle less than the stage count (counted from the falling edge where the block index changes), judged within +-1 cycle
  awk -v r="${rt:-x}" -v e=$ex 'BEGIN{exit !(r+0==r && r >= e-1 && r <= e+1)}' && echo "   $n round trip measured $rt cycles (theory $ex, within +-1 cycle)" || { echo "   $n round trip measured ${rt:-?} cycles, theory $ex <<<"; ok=0; }
done
# glue register count (by hand, v2 12-10, see the header of npu_chip.v): 24,497
echo "   glue registers (by hand, v3): about 30,633 (s1 886, broadcast repeaters 14 x 822, s2 8 x 768, s3 falling edge 8 x 767, collect next to cores 8 x 260, collect chain 14 x 258, center 267)"
[ $ok = 1 ] && echo "TBCHIP OK" || echo "TBCHIP failed <<<"
echo "end $(date)"
