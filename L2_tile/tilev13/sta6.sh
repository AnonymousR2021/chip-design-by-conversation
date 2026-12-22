echo "== 6) signoff STA: SS for setup, FF for hold (post-route SPEF, propagated clocks)  $(date +%H:%M)"
[ -s $S/6_final.spef ] || echo "   no 6_final.spef, using placement-estimated parasitics <<<"
for C in wc bc; do
  L=$WCL; [ $C = bc ] && L=$BCL
  { for l in $L; do echo "read_liberty $l"; done
    echo "read_db /gds/orfs/results/asap7/npu_tile/base/6_final.odb"; echo "read_sdc /gds/constraint_sta.sdc"
    echo 'if {[file exists /gds/orfs/results/asap7/npu_tile/base/6_final.spef]} { read_spef /gds/orfs/results/asap7/npu_tile/base/6_final.spef; puts PARA_SPEF } else { source $::env(PLATFORM_DIR)/setRC.tcl; estimate_parasitics -placement; puts PARA_EST }'
    echo "set_propagated_clock [get_clocks clk]"
    cat << 'TCL'
proc ws {dly args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
puts "STA int [ws max -from [get_clocks clk] -to [get_clocks clk]] [ws min -from [get_clocks clk] -to [get_clocks clk]]"
foreach {k o i} {dn dn_out dn_in up up_out up_in} {
  puts "STA ${k}_out [ws max -to [get_ports "${o}\[*\]"]] [ws min -to [get_ports "${o}\[*\]"]]"
  puts "STA ${k}_in [ws max -from [get_ports "${i}\[*\]"]] [ws min -from [get_ports "${i}\[*\]"]]"
}
puts "STA mr_out [ws max -to [get_ports mr_*]] [ws min -to [get_ports mr_*]]"
if {[catch {puts "STASLEW [sta::max_slew_violation_count] [sta::max_capacitance_violation_count]"}]} { puts "STASLEW none none" }
puts "==LAT=="; catch {report_clock_skew -digits 1}
puts "==WORST=="; catch {report_checks -path_delay max -from [get_clocks clk] -to [get_clocks clk] -digits 1}; catch {report_checks -path_delay min -digits 1}
TCL
  } > $G/sta_$C.tcl
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && export PLATFORM_DIR=/OpenROAD-flow-scripts/flow/platforms/asap7 && openroad -no_splash -exit /gds/sta_$C.tcl" > $G/sta_$C.txt 2>&1 &
done
wait
python3 - $G/sta_wc.txt $G/sta_bc.txt $PER $EXTMAX << 'PY'
import sys, re
P = float(sys.argv[3]); E = float(sys.argv[4])
def rd(f):
    t = open(f, errors="replace").read(); return t, {k: (a, b) for k, a, b in re.findall(r"^STA (\w+) (\S+) (\S+)$", t, re.M)}
tw, w = rd(sys.argv[1]); tb, b = rd(sys.argv[2])
num = lambda x: None if x in (None, "none") else float(x)
print(f"   period {P:.0f} ps ({1e6 / P:.0f} MHz); setup at SS, hold at FF. 800 MHz estimate: internal = setup - {P - 1250:.0f}; I/O (external split at half period 625) = setup - {P - 1250 - (E - 625):.0f}")
print(f"   {'path':10s} {'SS setup':>9s} {'@800MHz':>9s} {'FF hold':>9s}")
bad = 0
for k in ["int", "dn_out", "dn_in", "up_out", "up_in", "mr_out"]:
    s = num(w.get(k, (None, None))[0]); h = num(b.get(k, (None, None))[1])
    if k == "int":   # v11g: internal hold takes the worse of the SS / FF corners (tilev11e: FF -22.8; SS -89 was not checked then)
        hs = num(w.get(k, (None, None))[1])
        if hs is not None and (h is None or hs < h): h = hs
        print(f"   (internal hold: SS {hs if hs is None else round(hs, 1)}, FF {num(b.get(k, (None, None))[1])}; the table takes the worse)")
    f = lambda x: "none" if x is None else f"{x:9.1f}"
    s8 = None if s is None else (s - (P - 1250) if k == "int" else s - (P - 1250) + (E - 625))
    flag = "" if (s is None or s >= 0) and (h is None or h >= 0) else ("  <<<" if k == "int" else "  (one-sided, with the TLAT assumption; see pairs)")
    bad += (k == "int" and bool(flag))
    print(f"   {k:10s} {f(s):>9s} {f(s8):>9s} {f(h):>9s}{flag}")
for k in ["dn", "up"]:
    a = num(w.get(f"{k}_out", (None, None))[0]); c = num(w.get(f"{k}_in", (None, None))[0])
    ha = num(b.get(f"{k}_out", (None, None))[1]); hc = num(b.get(f"{k}_in", (None, None))[1])
    sa = num(w.get(f"{k}_out", (None, None))[1]); sc = num(w.get(f"{k}_in", (None, None))[1])   # v11g: SS-corner pair hold
    if None not in (a, c, ha, hc, sa, sc):
        pf = "" if a + c >= 0 and ha + hc >= 0 and sa + sc >= 0 else "  <<<"; bad += bool(pf)
        print(f"   {k} cross-tile pair (output + input): SS setup {a + c:.1f}, hold FF {ha + hc:.1f} / SS {sa + sc:.1f} ps  (the real tile-to-tile margin, independent of TLAT in the constraints){pf}")
    else: bad += 1; print(f"   {k} cross-tile pair: not read <<<")
for nm_, f_ in (("SS", tw), ("FF", tb)):
    m = re.search(r"^STASLEW (\S+) (\S+)$", f_, re.M)
    a_, c_ = (m.group(1), m.group(2)) if m else ("none", "none")
    flag = "" if a_ == "0" and c_ == "0" else "  <<<"; bad += bool(flag)
    print(f"   {nm_} max transition violations {a_}, max capacitance violations {c_}{flag}")
s = num(w.get("int", (None,))[0])
if s is not None: print(f"   tile internal (SS) max about {1e6 / (P - s):.0f} MHz")
print("   PARA: " + ("SPEF" if "PARA_SPEF" in tw else "estimated"))
print("TILEH " + ("OK: setup / hold all >= 0 at 700 MHz, no transition / capacitance violations" if bad == 0 else f"{bad} items failed"))
PY
awk '/==LAT==/{p=1;next} /==WORST==/{p=0} p' $G/sta_wc.txt | grep -E "latency|skew" | head -4 | sed 's/^/   SS clock /'
awk '/==WORST==/{p=1} p' $G/sta_wc.txt | grep -E "^Startpoint|^Endpoint|slack" | head -6 | sed 's/^/   SS worst /'
