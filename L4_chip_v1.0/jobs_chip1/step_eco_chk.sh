#!/bin/bash
# step_eco_chk.sh -- read-only check before 5b (ECO), design unchanged. Reads the RCX spef of 5a and the slew table of diag5a.
#   A) history: how much slew each stage (placement / clock tree / global routing) repaired (ORFS logs), and how many slew violations the estimate showed then
#   B) tools: which ECO commands this OpenROAD has, which delay / buffer cells exist
#   C) the 1114 slew violations: count per core, driver cell, fanout, wire length, driver-to-receiver distance, local congestion, worst setup slack through it
#   D) the 22 hold violations: what the startpoint net fans out to, wire length, congestion near the receiver; full clock-expanded reports of the worst two
#   E) the current worst setup path at +18.1: does it have any slew over 320 ps
#   F) with estimated parasitics instead (estimate_parasitics -placement): slew violations / worst slack -> how far the estimate is from RCX
#   Usage: sbatch ... --wrap "OUT=\$SCR/chip4 bash .../chip1/step_eco_chk.sh";  output $G/ecochk.txt
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "== pre-5b check (read-only)  $(date)  node $(hostname)"
for f in 5_2_route_rcx.spef open_nohr.tcl diag5a_slew.txt; do [ -s $G/$f ] || { echo "missing $G/$f <<<"; exit 1; }; done
grep -q "grt::have_routes" $G/open_nohr.tcl && { echo "open_nohr.tcl still contains have_routes <<<"; exit 1; }

echo "== A) history: repair records per stage (ORFS logs) and slew violation counts under the estimate at that time"
L=$G/orfs/logs/asap7/npu_chip/base
ls $L/*.log > /dev/null 2>&1 || echo "   no log directory $L"
for f in $L/3_*.log $L/4_*.log $L/5_*.log; do
  [ -f "$f" ] || continue
  r=$(grep -aiE "slew violation|cap(acitance)? violation|long wire|inserted [0-9]+ |resized [0-9]+ |repair_design|repair_timing|max slew|buffers? inserted" "$f" | head -8)
  [ -n "$r" ] && { echo "   -- $(basename $f)"; echo "$r" | cut -c1-150 | sed 's/^/      /'; }
done
for f in $G/ckdiag.txt $G/grtchk.txt $G/2_orfs.txt; do
  [ -f "$f" ] && grep -aH "^SLEW " "$f" | tail -3 | sed "s#^$G/#   #"
done
echo "   (SLEW lines = max_slew violations / max_cap violations at that time, estimated parasitics)"

cat > $G/ecochk.tcl << 'TCL'
puts "E6_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsall {dly c} { set w none; foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $p slack]] }; return $w }
proc nv {dly c} { return [llength [find_timing_paths -path_delay $dly -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max 0.0]] }
proc sc {} { if {[catch {set v [sta::max_slew_violation_count]}]} { set v "?" }; return $v }
puts "E6_RCX setup_wc [wsall max wc] hold_wc [wsall min wc] hold_bc [wsall min bc] nhold_wc [nv min wc] nhold_bc [nv min bc] slew [sc]"

# ---- B) tools ----
catch {puts "E6_VER [ord::openroad_version]"}
catch {puts "E6_VER [ord::openroad_git_describe]"}
foreach cmd {insert_buffer repair_design repair_timing remove_buffers detailed_placement check_placement global_route detailed_route
             estimate_parasitics set_dont_touch place_inst set_placement_padding rsz::insert_buffer_cmd rsz::repair_net_cmd} {
  puts "E6_CMD $cmd [expr {[llength [info commands $cmd]] ? "yes" : "no"}]"
}
puts "E6_RSZ [lsort [info commands rsz::*]]"
foreach cmd {repair_timing repair_design insert_buffer global_route detailed_route detailed_placement} {
  puts "E6_HELP_BEGIN $cmd"; catch {help $cmd}; puts "E6_HELP_END"
}
set db [ord::get_db]
foreach lib [$db getLibs] {
  foreach m [$lib getMasters] {
    set n [$m getName]
    if {[regexp {^(HB[0-9]|BUFx|DLY|DLL)} $n]} { puts "E6_CELL $n [expr {[$m getWidth]/1000.0}] [expr {[$m getHeight]/1000.0}]" }
  }
}

# ---- crowding: 20 um bins, standard-cell area per bin (macros = cluster abstracts, recorded separately) ----
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]; set BIN [expr {20 * $u}]
set MAC {}; set nstd 0; set nspecial 0; array set PS {}; array set MT {}; set SAMP {}
foreach i [$blk getInsts] {
  set m [$i getMaster]
  if {![info exists MT($m)]} { set MT($m) [list [$m getType] [$m getName]] }
  lassign $MT($m) ty mname
  set bb [$i getBBox]; set x0 [$bb xMin]; set y0 [$bb yMin]; set x1 [$bb xMax]; set y1 [$bb yMax]
  if {$ty eq "BLOCK"} { lappend MAC [list [$i getName] $x0 $y0 $x1 $y1]; continue }
  incr nstd
  set st [$i getPlacementStatus]; if {[info exists PS($st)]} { incr PS($st) } else { set PS($st) 1 }
  if {[regexp {TAP|FILL|DECAP} $mname]} { incr nspecial }
  set k "[expr {(($x0 + $x1) / 2) / $BIN}],[expr {(($y0 + $y1) / 2) / $BIN}]"
  set a [expr {($x1 - $x0) * ($y1 - $y0)}]
  if {[info exists A($k)]} { incr A($k) $a } else { set A($k) $a }
  if {[llength $SAMP] < 6 && ([string match *place141155* [$i getName]] || [string match *s2_bc*9*DFF_N* [$i getName]])} { lappend SAMP [$i getName] }
}
puts "E6_INSTS std $nstd tap/fill/decap $nspecial macros [llength $MAC]"
foreach st [array names PS] { puts "E6_PLACESTATUS $st $PS($st)" }
foreach s $SAMP { puts "E6_NAMESAMPLE {$s}" }
foreach mc $MAC { lassign $mc n x0 y0 x1 y1; puts [format "E6_MACRO %s %.0f %.0f %.0f %.0f" $n [expr {$x0/double($u)}] [expr {$y0/double($u)}] [expr {$x1/double($u)}] [expr {$y1/double($u)}]] }
# bins covered by a macro (bin center inside a macro) are marked blocked
array set BLK {}
foreach mc $MAC {
  lassign $mc n x0 y0 x1 y1
  for {set ix [expr {$x0 / $BIN}]} {$ix <= $x1 / $BIN} {incr ix} {
    for {set iy [expr {$y0 / $BIN}]} {$iy <= $y1 / $BIN} {incr iy} {
      set cx [expr {$ix * $BIN + $BIN / 2}]; set cy [expr {$iy * $BIN + $BIN / 2}]
      if {$cx >= $x0 && $cx <= $x1 && $cy >= $y0 && $cy <= $y1} { set BLK($ix,$iy) 1 }
    }
  }
}
set da [$blk getDieArea]; set NX [expr {[$da xMax] / $BIN}]; set NY [expr {[$da yMax] / $BIN}]
set B2 [expr {double($BIN) * $BIN}]; array set HIST {}; set nb 0; set tot 0
for {set ix 0} {$ix <= $NX} {incr ix} {
  for {set iy 0} {$iy <= $NY} {incr iy} {
    if {[info exists BLK($ix,$iy)]} continue
    incr nb; set a [expr {[info exists A($ix,$iy)] ? $A($ix,$iy) : 0}]; set tot [expr {$tot + $a}]
    set f [expr {$a / $B2}]
    set h [expr {$f >= 0.95 ? "ge95" : ($f >= 0.85 ? "85_95" : ($f >= 0.70 ? "70_85" : ($f > 0.0 ? "lt70" : "empty")))}]
    if {[info exists HIST($h)]} { incr HIST($h) } else { set HIST($h) 1 }
  }
}
puts [format "E6_DENS bins %d (excluding macros) average standard-cell occupancy %.3f" $nb [expr {$tot / ($nb * $B2)}]]
foreach h {ge95 85_95 70_85 lt70 empty} { puts "E6_DHIST $h [expr {[info exists HIST($h)] ? $HIST($h) : 0}]" }
proc util3 {x y} {
  # average occupancy of the 3x3 bins (60 um square, excluding macro bins) centered on the bin containing (x,y)
  global A BLK BIN B2
  set cx [expr {$x / $BIN}]; set cy [expr {$y / $BIN}]; set s 0.0; set n 0
  for {set i -1} {$i <= 1} {incr i} { for {set j -1} {$j <= 1} {incr j} {
    set k "[expr {$cx + $i}],[expr {$cy + $j}]"
    if {[info exists BLK($k)]} continue
    incr n; if {[info exists A($k)]} { set s [expr {$s + $A($k) / $B2}] }
  } }
  return [expr {$n ? [format %.2f [expr {$s / $n}]] : "macro"}]
}
proc findit {pn} {
  set b [ord::get_db_block]
  foreach cand [list $pn [string map [list {[} {\[} {]} {\]}] $pn]] {
    set it [$b findITerm $cand]; if {$it ne "" && $it ne "NULL"} { return $it }
  }
  return ""
}
proc ctr {bb} { return [list [expr {([$bb xMin] + [$bb xMax]) / 2}] [expr {([$bb yMin] + [$bb yMax]) / 2}]] }
proc wlen {net} {
  # half perimeter of the net bounding box (um), using the centers of the cells at each end; dbWire::getLength returns a pointer in Tcl (v1 crashed here), so it is not used
  global u
  set x0 ""; foreach t [$net getITerms] { lassign [ctr [[$t getInst] getBBox]] x y
    if {$x0 eq ""} { set x0 $x; set x1 $x; set y0 $y; set y1 $y } else { if {$x < $x0} {set x0 $x}; if {$x > $x1} {set x1 $x}; if {$y < $y0} {set y0 $y}; if {$y > $y1} {set y1 $y} } }
  if {$x0 eq ""} { return 0 }
  return [format %.1f [expr {(($x1 - $x0) + ($y1 - $y0)) / double($u)}]]
}

# ---- C) slew violations one by one ----
if {[catch {
set fh [open /gds/diag5a_slew.txt]; set miss 0; set ns 0
while {[gets $fh ln] >= 0} {
  if {![regexp {^\s*(\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)} $ln -> p lim sl sk]} continue
  if {$sk >= 0} continue
  incr ns
  set it [findit $p]
  if {$it eq ""} { incr miss; if {$miss <= 3} { puts "E6_MISS {$p}" }; continue }
  set net [$it getNet]; lassign [ctr [[$it getInst] getBBox]] sx sy
  set drv "?"; set dx $sx; set dy $sy; set fo 0
  foreach t [$net getITerms] {
    if {[$t isOutputSignal]} { set drv [[[$t getInst] getMaster] getName]; lassign [ctr [[$t getInst] getBBox]] dx dy } elseif {[$t isInputSignal]} { incr fo }
  }
  incr fo [llength [$net getBTerms]]
  set dist [expr {(abs($sx - $dx) + abs($sy - $dy)) / double($u)}]
  set slk "?"; if {![catch {set pp [lindex [get_pins -quiet $p] 0]}] && $pp ne ""} { catch {set slk [format %.1f [get_property $pp slack_max]]} }
  puts "E6_SLEW|$p|$lim|$sl|$sk|$drv|$fo|[format %.1f $dist]|[wlen $net]|[$net getSigType]|[util3 $sx $sy]|$slk|[$net getName]"
}
close $fh
puts "E6_SLEWN $ns miss $miss"
} e]} { puts "E6_ERR C: $e" }

# ---- D) hold violations ----
if {[catch {
set H {}
foreach c {wc bc} {
  foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 1000 -endpoint_path_count 1 -slack_max 0.0] {
    lappend H [list $c [get_property $p startpoint] [get_property $p endpoint] [format %.1f [get_property $p slack]]]
  }
}
foreach h $H {
  lassign $h c sp ep hs
  set fo "?"; set sinks {}
  if {![catch {set n [get_nets -quiet -of_objects $sp]}] && $n ne ""} {
    set ps [get_pins -quiet -of_objects $n]; set fo [expr {[llength $ps] - 1}]
    foreach q $ps { if {[pn $q] ne [pn $sp] && [llength $sinks] < 3} { lappend sinks [pn $q] } }
  }
  set si [findit [pn $sp]]; set ei [findit [pn $ep]]; set wl "?"; set d "?"; set ue "?"
  if {$si ne "" && $ei ne ""} {
    lassign [ctr [[$si getInst] getBBox]] ax ay
    if {[catch {lassign [ctr [$ei getBBox]] bx by}]} { lassign [ctr [[$ei getInst] getBBox]] bx by }
    set d [format %.1f [expr {(abs($ax - $bx) + abs($ay - $by)) / double($u)}]]; set wl [wlen [$si getNet]]; set ue [util3 $bx $by]
  }
  puts "E6_HOLD|$c|[pn $sp]|[pn $ep]|$hs|$fo|[join $sinks ,]|$d|$wl|$ue"
}
foreach c {wc bc} {
  set first ""; foreach h $H { if {[lindex $h 0] eq $c && $first eq ""} { set first [lindex $h 2] } }
  if {$first eq ""} continue
  puts "E6_PATH_BEGIN hold $c"
  catch {report_checks -path_delay min -corner $c -to $first -format full_clock_expanded -fields {slew cap fanout input_pins} -digits 1}
  puts "E6_PATH_END"
}
} e]} { puts "E6_ERR D: $e" }
# ---- E) worst setup path (+18.1) ----
puts "E6_PATH_BEGIN setup wc"
catch {report_checks -path_delay max -corner wc -group_path_count 1 -format full_clock_expanded -fields {slew cap fanout input_pins} -digits 1}
puts "E6_PATH_END"

# ---- F) switch to estimated parasitics (done last: it replaces the SPEF parasitics) ----
# after CTS (estimated) there are 0 slew violations, under RCX 1114 -> repair_design cannot see them under the estimate.
# tighten the limit step by step (set_max_transition), count violations under the estimate, and write the violation table to a file; python checks how many of the 1114 RCX pins are covered
# -> decides how large repair_design -slew_margin must be (margin = 1 - T / 320).
if {[catch {
  estimate_parasitics -placement
  puts "E6_EST setup_wc [wsall max wc] hold_wc [wsall min wc] hold_bc [wsall min bc] nhold_wc [nv min wc] nhold_bc [nv min bc] slew [sc]"
  foreach T {320 280 240 200 160} {
    set_max_transition $T [current_design]
    set f /gds/ecochk_est_$T.txt
    if {[catch {sta::redirect_file_begin $f; report_check_types -max_slew -violators; sta::redirect_file_end} e2]} { catch {sta::redirect_file_end}; puts "E6_ESTT_ERR $T $e2" }
    puts "E6_ESTT $T [sc] $f"
  }
} e]} { puts "E6_EST_ERR $e" }
puts "E6_DONE [clock seconds]"
TCL

echo "   start $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/ecochk.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/ecochk.txt 2>&1
echo "   end $(date +%H:%M)"
grep -a "Peak memory" $G/ecochk.txt | tail -1 | sed 's/^/   /'
grep -aq "^E6_DONE" $G/ecochk.txt || { echo "!! not finished, last 30 lines:"; tail -30 $G/ecochk.txt | sed 's/^/      /'; }

python3 - $G/ecochk.txt $G/diag5a_slew.txt $G << 'PY'
import re, sys, collections, statistics as st
t = open(sys.argv[1], errors="replace").read()
L = lambda tag: re.findall(r"^%s(.*)$" % tag, t, re.M)
def med(v): return f"{st.median(v):.1f}" if v else "-"
print("== B) tools")
for x in L("E6_VER "): print("   version", x)
print("   commands: " + "  ".join(x.strip() for x in L("E6_CMD ")))
r = L("E6_RSZ "); print("   rsz:: " + (r[0][:400] if r else "?"))
c = L("E6_CELL "); print("   delay / buffer cells (name width height um): " + ", ".join(x.strip() for x in c[:40]))
for blk in re.findall(r"^E6_HELP_BEGIN (\S+)\n(.*?)^E6_HELP_END", t, re.M | re.S):
    s = " ".join(blk[1].split())[:300]; print(f"   usage {blk[0]}: {s if s else '(no help)'}")
print("== timing (RCX, should match 5a: setup_wc 18.1, hold_wc -33.4, hold_bc -16.6, 20 / 2 violations, slew 1114)")
for x in L("E6_RCX "): print("   " + x)
print("== layout")
for tag in ("E6_INSTS ", "E6_DENS "): [print("   " + x) for x in L(tag)]
print("   placement status: " + ", ".join(x.strip() for x in L("E6_PLACESTATUS ")))
print("   20 um bin occupancy distribution (macros excluded): " + ", ".join(x.strip() for x in L("E6_DHIST ")))
print(f"   macros {len(L('E6_MACRO '))}: " + "; ".join(x.strip() for x in L("E6_MACRO ")[:10]))
for x in L("E6_NAMESAMPLE "): print("   name sample " + x)
print("== C) slew violations")
for x in L("E6_SLEWN "): print("   read / not found: " + x)
for x in L("E6_MISS "): print("   not-found example: " + x)
F = "p lim sl sk drv fo dist wl sig ut slk net".split()
rows = []
for r in re.findall(r"^E6_SLEW\|(.*)$", t, re.M):
    v = r.split("|")
    if len(v) >= len(F): rows.append(dict(zip(F, v[:len(F) - 1] + ["|".join(v[len(F) - 1:])])))
if rows:
    def k(p):
        m = re.match(r"K\[(\d+)\]", p); return f"K{m.group(1)}" if m else "top"
    def grp(p):
        if "/" not in p: return "port"
        s = p.split("/"); return re.sub(r"^K\[\d+\]\.", "", "/".join(s[:-2]) if len(s) > 2 else s[0])
    print("   per core: " + ", ".join(f"{a} {b}" for a, b in sorted(collections.Counter(k(r["p"]) for r in rows).items())))
    byk = collections.defaultdict(collections.Counter)
    for r in rows: byk[k(r["p"])][grp(r["p"])] += 1
    for kk in sorted(byk): print(f"      {kk}: " + ", ".join(f"{g} {n}" for g, n in byk[kk].most_common(6)))
    nets = collections.defaultdict(list)
    for r in rows: nets[r["net"]].append(r)
    print(f"   distinct nets {len(nets)} (at most {max(len(v) for v in nets.values())} violating receivers on one net)")
    print("   driver cells: " + ", ".join(f"{a} {b}" for a, b in collections.Counter(r["drv"] for r in rows).most_common(10)))
    print("   net types: " + ", ".join(f"{a} {b}" for a, b in collections.Counter(r["sig"] for r in rows).most_common()))
    fo = [int(r["fo"]) for r in rows]; ds = [float(r["dist"]) for r in rows]; wl = [float(r["wl"]) for r in rows if r["wl"] != "?"]
    print(f"   fanout: median {med(fo)}, max {max(fo)};  fanout 1: {sum(1 for x in fo if x == 1)}")
    print(f"   driver -> receiver distance um: median {med(ds)}, max {max(ds):.0f};  >200 um {sum(1 for x in ds if x > 200)}, >500 um {sum(1 for x in ds if x > 500)}")
    if wl: print(f"   net bounding-box half perimeter um: median {med(wl)}, max {max(wl):.0f}")
    ut = [float(r["ut"]) for r in rows if r["ut"] not in ("macro", "?")]
    if ut: print(f"   mean occupancy within 60 um of the receiver: median {med(ut)}, >=0.9: {sum(1 for x in ut if x >= 0.9)}, <0.7: {sum(1 for x in ut if x < 0.7)}")
    sl = [float(r["slk"]) for r in rows if r["slk"] != "?"]
    print(f"   worst setup slack through these pins: got {len(sl)}; " + (f"median {med(sl)}, worst {min(sl):.1f}, <100 ps: {sum(1 for x in sl if x < 100)}" if sl else ""))
    print("   worst 12 (pin / actual slew / driver / fanout / distance / wire length / occupancy / setup slack):")
    for r in sorted(rows, key=lambda r: float(r["sk"]))[:12]:
        print(f"      {r['p']:44s} {float(r['sl']):6.0f}  {r['drv']:22s} {r['fo']:>3s} {r['dist']:>7s} {r['wl']:>8s} {r['ut']:>5s} {r['slk']:>8s}")
print("== D) hold violations (start / end / slack / fanout / fans out to / distance um / net bbox half perimeter um / occupancy near endpoint)")
for x in re.findall(r"^E6_HOLD\|(.*)$", t, re.M):
    c, sp, ep, hs, fo, sk, d, wl, ue = x.split("|")
    print(f"   {c} {ep:30s} {hs:>6s} fanout {fo:>2s} distance {d:>7s} length {wl:>7s} occupancy {ue:>5s}  start {sp}" + (f"  fans out to {sk}" if fo not in ("1", "?") else ""))
for kind, body in re.findall(r"^E6_PATH_BEGIN (.*?)\n(.*?)^E6_PATH_END", t, re.M | re.S):
    print(f"== path {kind}")
    for ln in body.splitlines():
        if ln.strip(): print("   " + ln[:150])
print("== F) with estimated parasitics (-placement) instead (compare with the RCX line above)")
for x in L("E6_EST "): print("   " + x)
for x in L("E6_EST_ERR "): print("   error: " + x)
for x in L("E6_ERR "): print("   error in a part: " + x)
def vpins(f):
    out = {}
    try:
        for ln in open(f, errors="replace"):
            m = re.match(r"^\s*(\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", ln)
            if m and float(m.group(4)) < 0: out[m.group(1)] = float(m.group(3))
    except FileNotFoundError: pass
    return out
rcx = vpins(sys.argv[2]) if len(sys.argv) > 2 else {}
if rcx and L("E6_ESTT "):
    print(f"   tightening the limit to T under the estimate, how many of the {len(rcx)} RCX violating pins it can 'see' (repair_design -slew_margin about = 1 - T/320):")
    for x in L("E6_ESTT "):
        T, n, f = x.split()[:3]; e = vpins(f.replace("/gds", sys.argv[3])) if len(sys.argv) > 3 else {}
        cov = sum(1 for p in rcx if p in e)
        print(f"      T {T:>3s} ps (margin {100 - 100 * float(T) / 320:4.0f}%): estimated violations {n:>6s}, covering {cov} of RCX ({100 * cov / len(rcx):.0f}%)")
    r = [rcx[p] / v for p, v in vpins(L("E6_ESTT ")[-1].split()[2].replace("/gds", sys.argv[3])).items() if p in rcx and v > 0] if len(sys.argv) > 3 else []
    if r: print(f"      RCX slew / estimated slew (same pin): median {st.median(r):.2f}, max {max(r):.2f}  (only pins in both tables at T=160)")
PY
echo "== check done (read-only, design untouched).  $(date)"
