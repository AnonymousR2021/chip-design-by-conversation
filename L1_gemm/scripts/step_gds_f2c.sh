#!/bin/bash
# 16x16x8 hard block (F2-c) full GDS: our Yosys synthesis (synthesis only, SRAM renamed) -> ORFS standard flow
#   (floorplan / macro placement / power grid / placement / clock tree / global + detailed routing / parasitic extraction / signoff STA / GDS).
#   SRAM macros: gen_sram_fr.py (fakeram-format LEF, area / timing / power same as in synthesis). The repository is not changed; results in chip3/syn/gds_F2-c/.
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); cd $CH || exit 1
SIF=$NPU/images/orfs.sif; K=sg_r16c16s8
G=$CH/syn/gds_F2-c; NC=${SLURM_CPUS_PER_TASK:-16}
echo "start $(date)  node $(hostname)  git $(git log --oneline | head -1)  CPU $NC"
H=$(git log --format=%h --grep="^F2-c:" -1); [ -n "$H" ] || { echo "F2-c commit not found <<<"; exit 1; }
FILES="array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v"
rm -rf $G; mkdir -p $G/sram
W=$(mktemp -d); STG=$(mktemp -d)
awk '/^B64EOF$/{f=0} f{print} /base64 -d <<.B64EOF./{f=1}' $NPU/step_f1b_hpc.sh | base64 -d | tar xzf - -C $W || { echo "failed to extract helper scripts <<<"; exit 1; }
tar -C $CH --exclude=./.git --exclude='./sim_build*' --exclude='./syn/out*' --exclude='./syn/gds*' --exclude='*.vcd' --exclude='*.fst' -cf - . | tar -C $STG -xf -
for f in $FILES; do git show $H:$f > $STG/$f || { echo "failed to get $H:$f <<<"; exit 1; }; done
(cd $STG && python3 $W/addscale.py > /dev/null && python3 $W/addvw4.py > /dev/null) || { echo "failed to patch the temporary copy <<<"; exit 1; }

echo "== 1) Yosys synthesis (same flow as the version comparison; synthesis only, SRAM renamed)  $(date +%H:%M)"
APPTAINERENV_SYN_PDK=asap7 APPTAINERENV_SYN_CG=1 APPTAINERENV_SYN_OUTD=syn/out_p APPTAINERENV_SYN_NOSTA=1 APPTAINERENV_SYN_TLIM=36000 \
  apptainer exec --cleanenv -B $STG:/work --pwd /work $SIF bash -c "python3 syn/run_syn.py $K" > $G/1_yosys.txt 2>&1
O=$STG/syn/out_p/$K
[ -s $O/netlist.v ] && [ -s $O/macros.txt ] || { tail -20 $G/1_yosys.txt; echo "synthesis failed <<<"; exit 1; }
grep "^SYN\[" $G/1_yosys.txt | cut -c1-200
cp $O/netlist.v $O/macros.txt $G/

echo "== 2) SRAM macros (fakeram format)"
cp $STG/syn/gen_sram.py $G/sram/
cat > $G/sram/gen_sram_fr.py << 'PYEOF'
"""SRAM macro LEF in ORFS's FakeRAM 2.0 format (asap7), for full place-and-route / GDS.
Area / timing / power models are exactly those of gen_sram.py (calls its model / lib directly); only the LEF changes:
  - signal pins: M4, left edge (right edge too when they do not fit), 0.024 x 0.024, y aligned to M4 tracks (multiples of 0.048), pitch >= 2 tracks
  - power: M4 horizontal stripes alternating VSS / VDD, width 0.096, pitch 0.768 (same as fakeram7), connected by ORFS's macro power grid (M4-M5)
  - obstructions: M1-M4 over the whole macro (same as fakeram7)
If the height is not enough for the pins it is increased automatically (rounded to the 0.270 row height) and the area is updated.
Usage: python3 gen_sram_fr.py output_dir W D MW [W D MW ...]"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_sram as G

TRK, PW, PP, PWID = 0.048, 0.024, 0.768, 0.096

def pins(W, MW):
    L = []
    for pn, d, w in G.ports(W, MW):
        L += [(pn if w == 0 else f"{pn}[{i}]", d) for i in range(max(w, 1))]
    return L

def plan(W, D, MW):
    m = dict(G.model(W, D, MW)); P = pins(W, MW); n = len(P)
    # use the left edge only first; each pin gets at least 2 tracks (0.096); leave 1 track at top and bottom
    def fit(h, sides):
        per = math.ceil(n / sides); slots = int((h - 2 * TRK) / TRK)
        return per, (slots // per if per else 0)
    h, sides = m["h"], 1
    per, step = fit(h, 1)
    if step < 2:
        per, step = fit(h, 2); sides = 2
    if step < 2:                                      # does not fit on either edge: increase height
        h = math.ceil(((math.ceil(n / 2) * 2 + 2) * TRK) / G.ROW_H) * G.ROW_H; sides = 2
        per, step = fit(h, 2)
    m["h"] = round(h, 3); m["area"] = round(m["w"] * m["h"], 3)
    pos = []
    for k, (pn, d) in enumerate(P):
        side, idx = (0, k) if sides == 1 else (k % 2, k // 2)
        y = TRK * (1 + idx * step)
        x = 0.0 if side == 0 else round(m["w"] - PW, 3)
        pos.append((pn, d, round(x, 3), round(y, 3)))
    return m, pos

def lef(W, D, MW):
    m, pos = plan(W, D, MW); n = G.name(W, D, MW); w, h = m["w"], m["h"]
    L = ["VERSION 5.7 ;", 'BUSBITCHARS "[]" ;', f"MACRO {n}", f"  FOREIGN {n} 0 0 ;", "  SYMMETRY X Y R90 ;",
         f"  SIZE {w:.3f} BY {h:.3f} ;", "  CLASS BLOCK ;"]
    for pn, d, x, y in pos:
        L += [f"  PIN {pn}", f"    DIRECTION {'INPUT' if d == 'input' else 'OUTPUT'} ;", "    USE SIGNAL ;", "    SHAPE ABUTMENT ;",
              "    PORT", "      LAYER M4 ;", f"      RECT {x:.3f} {y:.3f} {x + PW:.3f} {y + PW:.3f} ;", "    END", f"  END {pn}"]
    for net, use, off in (("VSS", "GROUND", 0.0), ("VDD", "POWER", PP / 2)):
        L += [f"  PIN {net}", "    DIRECTION INOUT ;", f"    USE {use} ;", "    PORT", "      LAYER M4 ;"]
        y = off
        while y + PWID <= h + 1e-9:
            L.append(f"      RECT {2 * TRK:.3f} {y:.3f} {w - 2 * TRK:.3f} {y + PWID:.3f} ;"); y += PP
        L += ["    END", f"  END {net}"]
    L += ["  OBS"] + sum(([f"    LAYER {ly} ;", f"    RECT 0 0 {w:.3f} {h:.3f} ;"] for ly in ("M1", "M2", "M3", "M4")), []) + ["  END", f"END {n}", "", "END LIBRARY"]
    return "\n".join(L) + "\n", m

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    a = list(map(int, sys.argv[2:]))
    for i in range(0, len(a), 3):
        W, D, MW = a[i:i + 3]
        txt, m = lef(W, D, MW)
        open(f"{out}/{G.name(W, D, MW)}.lef", "w").write(txt)
        open(f"{out}/{G.name(W, D, MW)}.lib", "w").write(G.lib(W, D, MW, m).replace(f"area : {G.model(W, D, MW)['area']};", f"area : {m['area']};"))
        print(f"{G.name(W, D, MW)}: {m['w']} x {m['h']} um = {m['area']} um^2 ({len(pins(W, MW))} pins)")
PYEOF
python3 $G/sram/gen_sram_fr.py $G/sram $(awk '{print $1, $2, $3}' $G/macros.txt) || { echo "SRAM macro generation failed <<<"; exit 1; }
LEFS=$(ls $G/sram/*.lef | sed "s|$G|/gds|" | tr '\n' ' '); LIBS=$(ls $G/sram/*.lib | sed "s|$G|/gds|" | tr '\n' ' ')

echo "== 3) ORFS config"
cat > $G/constraint.sdc << 'SDCEOF'
# 1 GHz (asap7 library time unit is ps). Inputs / outputs leave 12.5% to the outside (same as the ORFS examples; all gemm_top5 inputs are registered at the boundary).
current_design gemm_top5
set clk_period 1000
create_clock -name clk -period $clk_period [get_ports clk]
create_clock -name vclk -period $clk_period
set_input_delay [expr $clk_period * 0.125] -clock vclk [all_inputs -no_clocks]
set_output_delay [expr $clk_period * 0.125] -clock vclk [all_outputs]
SDCEOF
cat > $G/config.mk << CFGEOF
# 16x16x8 GEMM hard block (F2-c). Configured after ORFS designs/asap7/riscv32i (with SRAM macros); netlist is our own synthesis result (SYNTH_NETLIST_FILES).
export DESIGN_NAME     = gemm_top5
export DESIGN_NICKNAME = gemm16x16x8
export PLATFORM        = asap7
export VERILOG_FILES        = /gds/netlist.v
export SYNTH_NETLIST_FILES  = /gds/netlist.v
export SDC_FILE        = /gds/constraint.sdc
export ADDITIONAL_LEFS = $LEFS
export ADDITIONAL_LIBS = $LIBS
export CORE_UTILIZATION = 50
export PLACE_DENSITY    = 0.62
export TNS_END_PERCENT  = 100
export ROUTING_LAYER_ADJUSTMENT = 0.25
# SRAM macros have only LEF / LIB (no layout); they are allowed to be empty when merging GDS (the fakeram approach)
export GDS_ALLOW_EMPTY = sram_.*
CFGEOF
cat $G/config.mk | sed 's/^/   /' | cut -c1-160

echo "== 4) ORFS full flow (floorplan -> GDS)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC finish" > $G/2_orfs.txt 2>&1
rc=$?
echo "   ORFS exit code $rc  $(date +%H:%M)"
R=$G/orfs/reports/asap7/gemm16x16x8/base; S=$G/orfs/results/asap7/gemm16x16x8/base; LG=$G/orfs/logs/asap7/gemm16x16x8/base
ls $LG 2>/dev/null | sed 's/^/   log: /' | tr '\n' ' '; echo
if [ $rc -ne 0 ]; then echo "!! ORFS stopped midway, last 40 lines:"; tail -40 $G/2_orfs.txt; fi

echo "== 5) results"
[ -f $S/6_final.gds ] && echo "   GDS: $(ls -la $S/6_final.gds | awk '{printf "%.0f MB", $5/1048576}')  $S/6_final.gds" || echo "   no GDS <<<"
F=$R/6_finish.rpt
if [ -f $F ]; then
  grep -A3 -i "report_wns\|report_tns\|report_worst_slack" $F | grep -iE "wns|tns|worst slack|^-?[0-9]" | head -8 | sed 's/^/   /'
  grep -iE "Design area|utilization" $F | head -3 | sed 's/^/   /'
  awk '/report_power/{p=1} p' $F | grep -E "^Total|^Sequential|^Combinational|^Clock|^Macro" | head -5 | sed 's/^/   power (toggle rate 0.1, post-route parasitics) /'
  awk '/report_clock_skew/{p=1} p' $F | grep -iE "skew|latency" | head -4 | sed 's/^/   /'
fi
grep -h -iE "Total number of violations|violation" $R/5_route_drc.rpt $LG/5_2_route.log 2>/dev/null | tail -3 | sed 's/^/   routing DRC: /'
rm -rf $W $STG
echo "end $(date)"
