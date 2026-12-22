#!/bin/bash
# Power step 2: in the previous step OpenSTA recognized toggles on only ~1000 pins (ports); the other hundreds of thousands of nets were "inferred", and the inference inside multipliers is far too high.
#   This step annotates the RTL simulation toggle rates onto the gate-level netlist nets by name (syn/pwr_annot.py); the netlist is not resynthesized, only placement + timing + power rerun.
cd ~/chip3 || exit 1
[ -f pwr/pwr_dc_1ns.vcd ] || { echo "no pwr/pwr_dc_1ns.vcd, run step_w1.sh first"; exit 1; }
SYN_STA_ONLY=1 ./syn/run_s7.sh gemv_p dattn_p vec_p 2>&1 | grep -a -E "SYN|annotat|failed|exceeded" | cut -c1-900
for m in gemv_p dattn_p vec_p; do
  [ -f syn/out_asap7/$m/sta.txt ] && cp syn/out_asap7/$m/sta.txt "${DL:-$HOME/Downloads}/sta12_$m.txt"
  [ -f syn/out_asap7/$m/annot.txt ] && { echo "-- $m:"; grep -v "^$" syn/out_asap7/$m/annot.txt | head -5; }
done
git add syn/run_syn.py syn/pwr_annot.py step_w2.sh && git commit -qm "power step 2: RTL toggle rates annotated onto gate-level nets by name" && git log --oneline | head -1
echo "reports: Downloads/sta12_*.txt"
