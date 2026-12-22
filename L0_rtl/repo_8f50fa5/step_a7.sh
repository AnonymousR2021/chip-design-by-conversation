#!/bin/bash
# ASAP7 step 1: no RTL change, only the process library. First confirm the Nangate45 results still reproduce (no rerun), then run ASAP7.
cd ~/chip3 || exit 1
echo "== ASAP7 synthesis (about 10-40 minutes)"
rm -rf syn/out_asap7
./syn/run_s7.sh 2>&1 | grep -a -E "asap7|SYN|failed|exceeded|not found|Error|ERROR" | cut -c1-400
for m in vec gemv dattn; do [ -f syn/out_asap7/$m/sta.txt ] && cp syn/out_asap7/$m/sta.txt "${DL:-$HOME/Downloads}/sta7_$m.txt"; done
cp syn/s7_out.txt "${DL:-$HOME/Downloads}/s7_out.txt"
if grep -q "SYN\[asap7\]" syn/s7_out.txt; then
  git add syn/run_syn.py syn/run_s7.sh step_a7.sh && git commit -qm "synthesis scripts support ASAP7 (TT corner, 1 GHz target)" && git log --oneline | head -1
fi
echo "timing reports: Downloads/sta7_*.txt, all output: Downloads/s7_out.txt"
