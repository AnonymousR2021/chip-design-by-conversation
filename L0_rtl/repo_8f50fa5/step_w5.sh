#!/bin/bash
# Power step 5: fix the toggle-rate unit. The unit of OpenSTA's set_power_activity -density is "toggles per library time unit (ps)",
# previously per-second values were written (10^12 times too large) and OpenSTA clamped them to the slew limit (about a hundred toggles per wire per ns), so steps 3 and 4 both came out around 6.5 W and deglitching changed nothing.
# Now multiplied by the unit conversion PU before annotation. The gate-level VCD left by step 4 is used, no simulation rerun.
cd ~/chip3; source ~/chip/venv/bin/activate
O=syn/out_asap7
[ -s pwr/gl.vcd ] || { echo "pwr/gl.vcd missing (step 4's gate-level VCD), run step_w4.sh first"; exit 1; }
LIBS=$(ls $O/lib/*.lib | paste -sd, -)
echo "== toggle-rate statistics again (unit fixed)"
python3 syn/pwr_annot.py pwr/gl.vcd "$LIBS" 10 \
  dec_core.gv $O/gemv_p/netlist.v $O/gemv_p/annot_pre.tcl \
  dec_core.da $O/dattn_p/netlist.v $O/dattn_p/annot_pre.tcl \
  dec_core.vu $O/vec_p/netlist.v $O/vec_p/annot_pre.tcl | tee pwr/annot.txt || exit 1
grep -c "PU" $O/gemv_p/annot_pre.tcl >/dev/null || { echo "the annotation file has no unit-conversion line"; exit 1; }
cyc=$(grep -o "duration [0-9]* cycles" pwr/annot.txt | head -1 | grep -o "[0-9]*")
printf "cycles %s\nntok 2\n" "$cyc" > pwr/meta.txt
echo "== placement + timing + power (about 30-40 minutes)"
SYN_STA_ONLY=1 ./syn/run_s7.sh gemv_p dattn_p vec_p 2>&1 | grep -a -E "SYN|failed|exceeded" | cut -c1-900
for m in gemv_p dattn_p vec_p; do
  [ -f $O/$m/sta.txt ] && cp $O/$m/sta.txt "${DL:-$HOME/Downloads}/sta15_$m.txt"
  [ -f $O/$m/sta.txt ] && grep -a "density unit conversion" $O/$m/sta.txt | head -1
done
git add syn/pwr_annot.py step_w5.sh && git commit -qm "power step 5: set_power_activity -density converted to the library time unit" && git log --oneline | head -1
