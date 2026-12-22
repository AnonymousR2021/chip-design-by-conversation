#!/bin/bash
# Power step 4: same as step 3, but the toggle statistics drop the same-time delta glitches of zero-delay simulation (step 3 counted them as toggles too, power tens of times too high). The gate-level VCD is kept for later.
# (original notes) gate-level simulation. The synthesized netlists of the three units (ASAP7 cells + SRAM macros) are put back into dec_core and run the same decode test:
#   (1) results must still be bit-identical (which also verifies the synthesized netlists are functionally correct); (2) record the toggles of every gate-level net during tokens 2 and 3;
#   (3) annotate every net's toggle rate into OpenSTA and compute power (no more inference).
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
O=syn/out_asap7
for m in gemv_p dattn_p vec_p; do [ -f $O/$m/netlist.v ] || { echo "netlist of $m missing, run step_w1.sh first"; exit 1; }; done
mkdir -p pwr
LIBS=$(ls $O/lib/*.lib | paste -sd, -)
python3 - <<'PY' || exit 1
import re
for m, nm in [("gemv_p", "gemv"), ("dattn_p", "dattn"), ("vec_p", "vec")]:
    t = open(f"syn/out_asap7/{m}/netlist.v").read()
    t = re.sub(r"^\s*\\\$scopeinfo\s.*?\);[ \t]*$", "", t, flags=re.S | re.M)
    open(f"pwr/gl_{nm}.v", "w").write(t)
d = open("dec_core.v").read()
for inst in ("vu", "gv", "da"):
    d, n = re.subn(r"\b(vec_unit|gemv_g128|decode_attn)\s*#\s*\(.*?\)\s*(%s)\s*\(" % inst, r"\1 \2 (", d, count=1, flags=re.S)
    assert n == 1, inst
open("pwr/dec_core_gl.v", "w").write(d)
print("gate-level netlist / dec_core_gl ready")
PY
python3 syn/gen_cells.py pwr/cells_asap7.v "$LIBS" pwr/gl_gemv.v pwr/gl_dattn.v pwr/gl_vec.v || exit 1
cat > pwr/pwr_dump_gl.v <<'V'
`timescale 1ns/1ps
module pwr_dump_gl;
    initial begin
        #78600;                                   // second token starts (before it: data loading and the first token)
        $dumpfile("pwr/gl.vcd");
        $dumpvars(1, dec_core.vu);                // 1 = record only the nets at this netlist level (do not descend into each cell)
        $dumpvars(1, dec_core.gv);
        $dumpvars(1, dec_core.da);
    end
endmodule
V
cat > Makefile.gdc <<'M'
SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(PWD)/mem_sys.v $(PWD)/ms_rd.v $(PWD)/kv_wr.v $(PWD)/pwr/dec_core_gl.v $(PWD)/pwr/cells_asap7.v \
                  $(PWD)/pwr/gl_gemv.v $(PWD)/pwr/gl_dattn.v $(PWD)/pwr/gl_vec.v $(PWD)/pwr/pwr_dump_gl.v
COCOTB_TOPLEVEL = dec_core
TOPLEVEL = dec_core
COCOTB_TEST_MODULES = test_dc
MODULE = test_dc
COMPILE_ARGS += -Pdec_core.C=$(DC_C) -Pdec_core.HG=$(DC_HG) -Pdec_core.LAT=$(DC_LAT) -Pdec_core.THR=$(DC_THR) -s pwr_dump_gl -I$(PWD)
SIM_BUILD = sim_build_gdc
include $(shell cocotb-config --makefiles)/Makefile.sim
M
if [ -s pwr/gl.vcd ] && grep -aq "PASS=1 FAIL=0" gdc.log 2>/dev/null; then echo "== gate-level VCD already exists, skipping simulation"; else
echo "== gate-level simulation (may take 10-40 minutes)"
rm -rf sim_build_gdc results.xml pwr/gl.vcd
t0=$(date +%s)
DC_C=8 DC_HG=2 DC_LAT=8 DC_THR=1 DC_SEED=3 DC_NOISE=0.0 DC_DM=64 DC_H=4 DC_D=16 DC_F=64 DC_QKN=1 DC_T0=9 DC_NTOK=3 DC_WSRC=-1 \
  make -f Makefile.gdc > gdc.log 2>&1
echo "took $(( $(date +%s) - t0 )) s"
if ! grep -aq "PASS=1 FAIL=0" gdc.log; then
  echo "gate-level simulation failed:"; grep -a -E "DC C=|rror|FAIL|Unknown|unknown" gdc.log | cut -c1-300 | head -15; tail -5 gdc.log
  cp gdc.log "${DL:-$HOME/Downloads}/gdc.log"; exit 1
fi
grep -a "DC C=" gdc.log | cut -c1-200
fi
ls -la pwr/gl.vcd | awk '{print "gate-level VCD", $5 / 1e6, "MB"}'
echo "== toggle-rate statistics of every net"
python3 syn/pwr_annot.py pwr/gl.vcd "$LIBS" 10 \
  dec_core.gv $O/gemv_p/netlist.v $O/gemv_p/annot_pre.tcl \
  dec_core.da $O/dattn_p/netlist.v $O/dattn_p/annot_pre.tcl \
  dec_core.vu $O/vec_p/netlist.v $O/vec_p/annot_pre.tcl | tee pwr/annot.txt || exit 1
cyc=$(grep -o "duration [0-9]* cycles" pwr/annot.txt | head -1 | grep -o "[0-9]*")
printf "cycles %s\nntok 2\n" "$cyc" > pwr/meta.txt
echo "== placement + timing + power (netlist unchanged, about 30 minutes)"
SYN_STA_ONLY=1 ./syn/run_s7.sh gemv_p dattn_p vec_p 2>&1 | grep -a -E "SYN|failed|exceeded" | cut -c1-900
for m in gemv_p dattn_p vec_p; do
  [ -f $O/$m/sta.txt ] && cp $O/$m/sta.txt "${DL:-$HOME/Downloads}/sta14_$m.txt"
  [ -f $O/$m/annot.txt ] && { echo "-- $m:"; grep -v "^$" $O/$m/annot.txt | head -5; }
done
git add syn/pwr_annot.py step_w4.sh && git commit -qm "power step 4: toggle statistics drop same-time delta glitches" && git log --oneline | head -1
