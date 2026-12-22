#!/bin/bash
# Clock gating step 1 (G1): during synthesis the "flip-flops with enable" are grouped by (clock, enable), each group uses one ASAP7 clock-gating cell ICGx2 --
#   in cycles where the enable is 0 the group gets no clock and consumes no clock power. RTL unchanged; function verified bit by bit by gate-level simulation.
# Also fixes the SRAM power model: previously every cycle was charged the energy of "the average of one read + one write"; now it counts whether re / we are actually active.
# Results in syn/out_asap7cg (the original ungated results in syn/out_asap7 are kept for comparison).
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
O=syn/out_asap7cg
mkdir -p $O pwr
[ -d syn/out_asap7/lib ] && [ ! -d $O/lib ] && cp -r syn/out_asap7/lib $O/
echo "== 1/4 synthesis (with clock gating, three modules in parallel, about 10-20 minutes)"
t0=$(date +%s)
SYN_CG=1 SYN_NOSTA=1 SYN_OUTD=$O SYN_VCD=/none ./syn/run_s7.sh gemv_p dattn_p vec_p 2>&1 | grep -a -E "SYN|failed|exceeded|Error|ERROR" | cut -c1-400
echo "took $(( $(date +%s) - t0 )) s"
for m in gemv_p dattn_p vec_p; do
  [ -f $O/$m/netlist.v ] || { echo "netlist of $m missing, see $O/$m/yosys.log"; tail -20 $O/$m/yosys.log; exit 1; }
  grep -q "ICGx2_ASAP7_75t_R" $O/$m/netlist.v || { echo "no ICG in the $m netlist, clockgate had no effect"; grep -a -i "clock_gate\|Converted" $O/$m/yosys.log | tail -3; exit 1; }
  grep -a "Converted" $O/$m/yosys.log | tail -1 | sed "s/^/$m: /"
done
LIBS=$(ls $O/lib/*.lib | paste -sd, -)
python3 - <<'PY' || exit 1
import re
O = "syn/out_asap7cg"
for m, nm in [("gemv_p", "gemv"), ("dattn_p", "dattn"), ("vec_p", "vec")]:
    t = open(f"{O}/{m}/netlist.v").read()
    t = re.sub(r"^\s*\\\$scopeinfo\s.*?\);[ \t]*$", "", t, flags=re.S | re.M)
    open(f"pwr/glcg_{nm}.v", "w").write(t)
d = open("dec_core.v").read()
for inst in ("vu", "gv", "da"):
    d, n = re.subn(r"\b(vec_unit|gemv_g128|decode_attn)\s*#\s*\(.*?\)\s*(%s)\s*\(" % inst, r"\1 \2 (", d, count=1, flags=re.S)
    assert n == 1, inst
open("pwr/dec_core_gl.v", "w").write(d)
print("gate-level netlist / dec_core_gl ready")
PY
python3 syn/gen_cells.py pwr/cellscg_asap7.v "$LIBS" pwr/glcg_gemv.v pwr/glcg_dattn.v pwr/glcg_vec.v || exit 1
cat > pwr/pwr_dump_glcg.v <<'V'
`timescale 1ns/1ps
module pwr_dump_glcg;
    initial begin
        #78600;                                   // second token starts
        $dumpfile("pwr/glcg.vcd");
        $dumpvars(1, dec_core.vu);
        $dumpvars(1, dec_core.gv);
        $dumpvars(1, dec_core.da);
    end
endmodule
V
cat > Makefile.gdcg <<'M'
SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(PWD)/mem_sys.v $(PWD)/ms_rd.v $(PWD)/kv_wr.v $(PWD)/pwr/dec_core_gl.v $(PWD)/pwr/cellscg_asap7.v \
                  $(PWD)/pwr/glcg_gemv.v $(PWD)/pwr/glcg_dattn.v $(PWD)/pwr/glcg_vec.v $(PWD)/pwr/pwr_dump_glcg.v
COCOTB_TOPLEVEL = dec_core
TOPLEVEL = dec_core
COCOTB_TEST_MODULES = test_dc
MODULE = test_dc
COMPILE_ARGS += -Pdec_core.C=$(DC_C) -Pdec_core.HG=$(DC_HG) -Pdec_core.LAT=$(DC_LAT) -Pdec_core.THR=$(DC_THR) -s pwr_dump_glcg -I$(PWD)
SIM_BUILD = sim_build_gdcg
include $(shell cocotb-config --makefiles)/Makefile.sim
M
echo "== 2/4 gate-level simulation (gated netlist, must still be bit-identical; about 15-30 minutes)"
rm -rf sim_build_gdcg results.xml pwr/glcg.vcd
t0=$(date +%s)
DC_C=8 DC_HG=2 DC_LAT=8 DC_THR=1 DC_SEED=3 DC_NOISE=0.0 DC_DM=64 DC_H=4 DC_D=16 DC_F=64 DC_QKN=1 DC_T0=9 DC_NTOK=3 DC_WSRC=-1 \
  make -f Makefile.gdcg > gdcg.log 2>&1
echo "took $(( $(date +%s) - t0 )) s"
if ! grep -aq "PASS=1 FAIL=0" gdcg.log; then
  echo "gate-level simulation failed:"; grep -a -E "DC C=|rror|FAIL|Unknown|unknown" gdcg.log | cut -c1-300 | head -15; tail -5 gdcg.log
  cp gdcg.log "${DL:-$HOME/Downloads}/gdcg.log"; exit 1
fi
grep -a "DC C=" gdcg.log | cut -c1-200
echo "== 3/4 toggle-rate statistics"
python3 syn/pwr_annot.py pwr/glcg.vcd "$LIBS" 10 \
  dec_core.gv $O/gemv_p/netlist.v $O/gemv_p/annot_pre.tcl \
  dec_core.da $O/dattn_p/netlist.v $O/dattn_p/annot_pre.tcl \
  dec_core.vu $O/vec_p/netlist.v $O/vec_p/annot_pre.tcl | tee pwr/annot_cg.txt || exit 1
cyc=$(grep -o "duration [0-9]* cycles" pwr/annot_cg.txt | head -1 | grep -o "[0-9]*")
printf "cycles %s\nntok 2\n" "$cyc" > pwr/meta.txt
echo "== 4/4 placement + timing + power (about 30-40 minutes)"
SYN_CG=1 SYN_STA_ONLY=1 SYN_OUTD=$O ./syn/run_s7.sh gemv_p dattn_p vec_p 2>&1 | grep -a -E "SYN|failed|exceeded|not found" | cut -c1-900
for m in gemv_p dattn_p vec_p; do
  [ -f $O/$m/sta.txt ] && cp $O/$m/sta.txt "${DL:-$HOME/Downloads}/sta16_$m.txt"
done
git add syn/run_syn.py syn/gen_sram.py syn/gen_cells.py syn/run_s7.sh step_g1.sh && git commit -qm "clock gating step 1: ICG inserted by enable during synthesis; SRAM power counted by re/we" && git log --oneline | head -1
