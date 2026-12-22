#!/bin/bash
# Power step 1: run a real decode with dec_core (C=8, HG=2, 3 tokens), recording the toggles of every signal of the three compute units (VCD),
#   then synthesize with the same parameters under ASAP7 + SRAM macros; OpenSTA reads the toggle record and computes power (1 GHz).
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
mkdir -p pwr
grep -qxF "pwr/" .gitignore 2>/dev/null || echo "pwr/" >> .gitignore
python3 gen_rsqrt_lut.py > /dev/null
[ -f dexp_lut.hex ] || python3 -c "
from gen_exp_lut import exp_lut
open('dexp_lut.hex', 'w').write(''.join('%08x\n' % int(v) for v in exp_lut()))"
echo "== 1. simulate and record toggles (a few minutes)"
rm -rf sim_build_pdc results.xml pwr/pwr_dc.vcd pwr/pwr_dc_1ns.vcd
DC_C=8 DC_HG=2 DC_LAT=8 DC_THR=1 DC_SEED=3 DC_NOISE=0.0 DC_DM=64 DC_H=4 DC_D=16 DC_F=64 DC_QKN=1 DC_T0=9 DC_NTOK=3 DC_WSRC=-1 \
  make -f Makefile.pdc > pdc.log 2>&1
if ! grep -aq "PASS=1 FAIL=0" pdc.log || [ ! -s pwr/pwr_dc.vcd ]; then
  echo "simulation failed or no VCD:"; grep -a -E "DC C=|rror|FAIL" pdc.log | cut -c1-300 | head; tail -5 pdc.log; exit 1
fi
grep -a "DC C=" pdc.log | cut -c1-260
ls -la pwr/pwr_dc.vcd | awk '{print "VCD size", $5 / 1e6, "MB"}'
cyc=$(python3 pwr_scale.py pwr/pwr_dc.vcd pwr/pwr_dc_1ns.vcd 10 10) || exit 1
rm -f pwr/pwr_dc.vcd
tok=$(grep -a "DC C=" pdc.log | grep -o "cycles per token \[[0-9, ]*\]" | grep -o "[0-9]\+" | python3 -c "import sys; print(sum(map(int, sys.stdin.read().split())))")
printf "cycles %s\nntok 3\ntokcycles %s\n" "$cyc" "$tok" > pwr/meta.txt
echo "total cycles $cyc, of which decode cycles of the 3 tokens $tok"
echo "== 2. ASAP7 + SRAM macro synthesis (same parameters as the simulation) + power from the toggle record (about 30-60 minutes)"
./syn/run_s7.sh gemv_p dattn_p vec_p 2>&1 | grep -a -E "SYN|failed|exceeded|black box" | cut -c1-900
for m in gemv_p dattn_p vec_p; do
  [ -f syn/out_asap7/$m/sta.txt ] && cp syn/out_asap7/$m/sta.txt "${DL:-$HOME/Downloads}/sta11_$m.txt"
  [ -f syn/out_asap7/$m/annot.txt ] && { echo "-- how well the toggle record matched for $m:"; head -20 syn/out_asap7/$m/annot.txt; }
done
git add syn/run_syn.py pwr_dump.v Makefile.pdc pwr_scale.py step_w1.sh .gitignore && git commit -qm "power step 1: dec_core simulation toggle record + power from the ASAP7 synthesized netlist" && git log --oneline | head -1
echo "reports: Downloads/sta11_*.txt"
