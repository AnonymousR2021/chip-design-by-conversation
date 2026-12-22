#!/bin/bash
# step_eco_dry.sh -- 5b ECO dry run (changes only in memory, no odb written): per the RCX violation table
#   hold: insert HB4xp67 next to the receiver pin for the 22 endpoints (at most 4 each), target hold slack SS / FF both >= HOLDT (30 ps)
#   slew: repeaters (BUFx5) on 1053 nets, one per SEG (100 um) segment, from the receiver toward the driver; ones landing inside a macro (core) moved to the nearby gap
#   then detailed_placement + check_placement, report timing after insertion (new wires have no RCX parasitics, only a first estimate)
#   Also: full usage of the incremental routing commands, incremental usage in ORFS scripts, whether the 4_cts and 5_2 netlists match
#   Output $G/ecodry.txt, replayable commands $G/eco_cmds.tcl
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}; HOLDT=${HOLDT:-30}; SEG=${SEG:-100}
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "== 5b ECO dry run (no odb written)  $(date)  node $(hostname)  HOLDT=$HOLDT SEG=$SEG"
for f in 5_2_route_rcx.spef open_nohr.tcl diag5a_slew.txt; do [ -s $G/$f ] || { echo "missing $G/$f <<<"; exit 1; }; done
grep -q "grt::have_routes" $G/open_nohr.tcl && { echo "open_nohr.tcl still contains have_routes <<<"; exit 1; }

echo "== R) ways to reroute"
echo "   -- incremental / eco usage in ORFS scripts"
apptainer exec --cleanenv $SIF bash -c "cd /OpenROAD-flow-scripts/flow/scripts && ls *.tcl | tr '\n' ' ' | cut -c1-600; echo; grep -n 'incremental\|-eco\|ECO' *.tcl | head -40" 2>&1 | sed 's/^/      /'
L=$G/orfs/logs/asap7/npu_chip/base
echo "   -- did the netlist change after 4_cts (antenna diodes / cells inserted by repairs)"
for f in $L/5_1_grt.log $L/5_2_route.log; do
  [ -f "$f" ] && { echo "      $(basename $f):"; grep -aiE "inserted|diode|repair_antennas|instances|repair_timing|repair_design" "$f" | head -6 | cut -c1-140 | sed 's/^/         /'; }
done
ls -la $G/orfs/results/asap7/npu_chip/base/4_cts.odb $G/orfs/results/asap7/npu_chip/base/5_1_grt.odb $G/orfs/results/asap7/npu_chip/base/5_2_route.odb 2>&1 | awk '{print "      " $5, $6, $7, $8, $9}'

cat > $G/ecodry.tcl << TCL
set HOLDT $HOLDT; set SEG $SEG
TCL
cat >> $G/ecodry.tcl << 'TCL'
puts "E7_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsall {dly c} { set w none; foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $p slack]] }; return $w }
proc nv {dly c} { return [llength [find_timing_paths -path_delay $dly -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max 0.0]] }
proc sc {} { if {[catch {set v [sta::max_slew_violation_count]}]} { set v "?" }; return $v }
proc wsl {dly c to} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -to $to -group_path_count 1 -endpoint_path_count 1] { set w [get_property $q slack] }; return $w }
proc stat {tag} { puts "E7_$tag setup_wc [wsall max wc] setup_bc [wsall max bc] hold_wc [wsall min wc] hold_bc [wsall min bc] nsetup_wc [nv max wc] nhold_wc [nv min wc] nhold_bc [nv min bc] slew [sc]" }

# ---- full usage (not truncated) ----
foreach cmd {global_route detailed_route insert_buffer detailed_placement} { puts "E7_HELP_BEGIN $cmd"; catch {help $cmd}; puts "E7_HELP_END" }

set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]
set da [$blk getDieArea]; set DX [expr {[$da xMax] / double($u)}]; set DY [expr {[$da yMax] / double($u)}]
set MAC {}
foreach i [$blk getInsts] { if {[[$i getMaster] getType] eq "BLOCK"} { set b [$i getBBox]; lappend MAC [list [expr {[$b xMin]/double($u)}] [expr {[$b yMin]/double($u)}] [expr {[$b xMax]/double($u)}] [expr {[$b yMax]/double($u)}]] } }
puts "E7_MACROS [llength $MAC]"
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
proc ctr {bb} { global u; return [list [expr {([$bb xMin] + [$bb xMax]) / 2.0 / $u}] [expr {([$bb yMin] + [$bb yMax]) / 2.0 / $u}]] }
proc ploc {pin} {
  # pin / port coordinates (um); macro pins use the pin's own shape, ordinary cells use the cell center
  set n [pn $pin]; set b [ord::get_db_block]
  if {[string first "/" $n] < 0} {
    foreach c [list $n [esc $n]] { set t [$b findBTerm $c]; if {$t ne "" && $t ne "NULL"} { return [ctr [$t getBBox]] } }
    return ""
  }
  set k [string last "/" $n]; set iname [string range $n 0 [expr {$k - 1}]]; set term [string range $n [expr {$k + 1}] end]
  set i [odbinst $iname]; if {$i eq ""} { return "" }
  if {[[$i getMaster] getType] eq "BLOCK"} {
    foreach c [list $term [esc $term]] { if {![catch {set it [$i findITerm $c]}] && $it ne "" && $it ne "NULL"} { return [ctr [$it getBBox]] } }
    return ""
  }
  return [ctr [$i getBBox]]
}
proc snap {x y} {
  # point inside a macro (core) -> moved to 3 um outside the nearest top / bottom edge of the macro (cores are separated by 40 um gaps); then clamped into the die
  global MAC DX DY
  foreach m $MAC { lassign $m x0 y0 x1 y1
    if {$x > $x0 - 2 && $x < $x1 + 2 && $y > $y0 - 2 && $y < $y1 + 2} {
      if {$y - $y0 < $y1 - $y} { set y [expr {$y0 - 3.0}] } else { set y [expr {$y1 + 3.0}] }
    } }
  set x [expr {max(1.0, min($DX - 1.0, $x))}]; set y [expr {max(1.0, min($DY - 1.0, $y))}]
  return [list [format %.2f $x] [format %.2f $y]]
}
proc netdrv {net} {
  foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return $q } }
  foreach q [get_ports -quiet -of_objects $net] { if {[get_property $q direction] eq "input"} { return $q } }
  return ""
}
set CMDS [open /gds/eco_cmds.tcl w]; set NINS 0; set NERR 0; array set CELLN {}
proc ins {cell net loads loc name} {
  # insert one buffer; on success, record a replayable command in eco_cmds.tcl (all by name)
  global CMDS NINS NERR CELLN
  set lc [lindex [get_lib_cells -quiet */$cell] 0]; if {$lc eq ""} { set lc $cell }
  set e1 ""; set ok 0
  foreach netarg [list $net [pn $net]] {
    if {![catch {insert_buffer -buffer_cell $lc -net $netarg -load_pins $loads -location $loc -buffer_name $name} e]} { set ok 1; break } else { set e1 $e }
  }
  if {!$ok} { incr NERR; if {$NERR <= 5} { puts "E7_INSERR $name: $e1" }; return 0 }
  incr NINS; if {[info exists CELLN($cell)]} { incr CELLN($cell) } else { set CELLN($cell) 1 }
  set ln {}; foreach l $loads { lappend ln [pn $l] }
  puts $CMDS "insert_buffer -buffer_cell \[lindex \[get_lib_cells */$cell\] 0\] -net {[pn $net]} -load_pins \[get_pins [list $ln]\] -location {$loc} -buffer_name $name"
  return 1
}

stat BASE

# ---- hold ----
if {[catch {
  set EPS {}
  foreach c {wc bc} { foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 1000 -endpoint_path_count 1 -slack_max 0.0] { set e [get_property $p endpoint]; if {[lsearch -exact $EPS $e] < 0} { lappend EPS $e } } }
  puts "E7_HOLDN [llength $EPS]"
  set hid 0; set first 1
  foreach ep $EPS {
    set net [get_nets -quiet -of_objects $ep]; set l0 [ploc $ep]
    if {$net eq "" || $l0 eq ""} { puts "E7_HOLDSKIP [pn $ep] net/loc"; continue }
    set loc [snap {*}$l0]; set load $ep; set k 0
    set before [format %.1f [expr {min([wsl min wc $ep], [wsl min bc $ep])}]]
    while {$k < 4} {
      set s [expr {min([wsl min wc $ep], [wsl min bc $ep])}]
      if {$s >= $HOLDT} break
      incr hid; set nm eco_hold_$hid
      if {![ins HB4xp67_ASAP7_75t_R $net $load $loc $nm]} break
      if {$first} { set first 0; set ni [odbinst $nm]; if {$ni ne ""} { puts "E7_LOCCHK requested $loc actual [ctr [$ni getBBox]]" } }
      set load [get_pins $nm/A]; incr k
    }
    puts "E7_HOLDFIX [pn $ep] before $before inserted $k after wc [format %.1f [wsl min wc $ep]] bc [format %.1f [wsl min bc $ep]] setup_wc [format %.1f [wsl max wc $ep]] location $loc"
  }
} e]} { puts "E7_ERR hold: $e" }

# ---- slew ----
if {[catch {
  set fh [open /gds/diag5a_slew.txt]; array set NETS {}; set nmiss 0; set np 0
  while {[gets $fh ln] >= 0} {
    if {![regexp {^\s*(\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)} $ln -> p lim sl sk]} continue
    if {$sk >= 0} continue
    incr np
    set pin [lindex [get_pins -quiet $p] 0]
    if {$pin eq ""} { set pin [lindex [get_pins -quiet [esc $p]] 0] }
    if {$pin eq ""} { incr nmiss; if {$nmiss <= 5} { puts "E7_SLEWMISS {$p}" }; continue }
    set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { incr nmiss; continue }
    lappend NETS([pn $net]) [list $pin $net]
  }
  close $fh
  puts "E7_SLEWPINS $np not found $nmiss nets [array size NETS]"
  set sid 0; set nb 0; set nskip 0; set hist {}
  foreach nn [array names NETS] {
    set items $NETS($nn); set net [lindex [lindex $items 0] 1]; set loads {}; set sx 0.0; set sy 0.0; set okl 1
    foreach it $items { set pin [lindex $it 0]; set l [ploc $pin]; if {$l eq ""} { set okl 0; break }; lappend loads $pin; set sx [expr {$sx + [lindex $l 0]}]; set sy [expr {$sy + [lindex $l 1]}] }
    set drv [netdrv $net]; set dl ""; if {$drv ne ""} { set dl [ploc $drv] }
    if {!$okl || $dl eq ""} { incr nskip; if {$nskip <= 5} { puts "E7_SLEWSKIP $nn" }; continue }
    set n [llength $loads]; set sx [expr {$sx / $n}]; set sy [expr {$sy / $n}]; lassign $dl dx dy
    set dist [expr {abs($dx - $sx) + abs($dy - $sy)}]
    set nseg [expr {max(2, int(ceil($dist / $SEG)))}]
    lappend hist [expr {$nseg - 1}]
    set cur $loads
    for {set k 1} {$k < $nseg} {incr k} {
      set f [expr {double($k) / $nseg}]
      set loc [snap [expr {$sx + ($dx - $sx) * $f}] [expr {$sy + ($dy - $sy) * $f}]]
      incr sid; set nm eco_slew_$sid
      if {![ins BUFx5_ASAP7_75t_R $net $cur $loc $nm]} break
      set cur [get_pins $nm/A]; incr nb
    }
  }
  set h1 0; set h2 0; set hm 0; foreach x $hist { if {$x == 1} { incr h1 } elseif {$x <= 5} { incr h2 } else { incr hm } }
  puts "E7_SLEWFIX nets [llength $hist] skipped $nskip repeaters inserted $nb (per net: 1 on $h1 nets, 2~5 on $h2 nets, >5 on $hm nets)"
} e]} { puts "E7_ERR slew: $e" }
close $CMDS
set ar 0.0; foreach c [array names CELLN] { puts "E7_CELLS $c $CELLN($c)" }
puts "E7_INS succeeded $NINS failed $NERR"
stat AFTER_INS

# ---- legalization ----
if {[catch {
  set t0 [clock seconds]
  detailed_placement
  puts "E7_DPL ok [expr {[clock seconds] - $t0}] s"
  if {[catch {check_placement -verbose} e2]} { puts "E7_CHKPL failed: $e2" } else { puts "E7_CHKPL ok" }
} e]} { puts "E7_ERR dpl: $e" }
# how far the new cells are from the requested positions (how much legalization moved them)
set mv {}
foreach line [split [read [set fh [open /gds/eco_cmds.tcl]]] "\n"] {
  if {[regexp {\-location \{([\d.]+) ([\d.]+)\} -buffer_name (\S+)} $line -> x y nm]} {
    set i [odbinst $nm]; if {$i ne ""} { lassign [ctr [$i getBBox]] ax ay; lappend mv [expr {abs($ax - $x) + abs($ay - $y)}] }
  }
}
close $fh
if {[llength $mv]} { set mv [lsort -real $mv]; puts [format "E7_MOVE n %d median %.1f um max %.1f um" [llength $mv] [lindex $mv [expr {[llength $mv] / 2}]] [lindex $mv end]] }
stat AFTER_DPL
puts "E7_DONE [clock seconds]"
TCL

echo "   start $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/ecodry.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/ecodry.txt 2>&1
echo "   end $(date +%H:%M)"
grep -a "Peak memory" $G/ecodry.txt | tail -1 | sed 's/^/   /'
grep -aq "^E7_DONE" $G/ecodry.txt || { echo "!! not finished, last 30 lines:"; tail -30 $G/ecodry.txt | sed 's/^/      /'; }
echo "   5_2_route.odb untouched: $(date -r $G/orfs/results/asap7/npu_chip/base/5_2_route.odb +%m-%d_%H:%M)"

python3 - $G/ecodry.txt $HOLDT << 'PY'
import re, sys
t = open(sys.argv[1], errors="replace").read(); HT = float(sys.argv[2])
L = lambda tag: re.findall(r"^%s(.*)$" % tag, t, re.M)
for blk in re.findall(r"^E7_HELP_BEGIN (\S+)\n(.*?)^E7_HELP_END", t, re.M | re.S):
    print(f"== usage {blk[0]}:\n   " + (" ".join(blk[1].split()) or "(no help)"))
print("== timing (BASE = current RCX; after insertion the new wires have no RCX parasitics, first estimate only)")
for tag in ("BASE", "AFTER_INS", "AFTER_DPL"):
    for x in L(f"E7_{tag} "): print(f"   {tag:10s} {x}")
print("== hold")
for x in L("E7_HOLDN "): print("   violating endpoints", x)
for x in L("E7_LOCCHK "): print("   location unit check:", x)
bad = 0
for x in L("E7_HOLDFIX "):
    print("   " + x)
    m = re.search(r"after wc (\S+) bc (\S+)", x)
    if m and min(float(m.group(1)), float(m.group(2))) < HT: bad += 1
print(f"   still below {HT:.0f} ps after the (dry-run) fix: {bad}")
for x in L("E7_HOLDSKIP "): print("   skipped", x)
print("== slew")
for tag in ("E7_SLEWPINS ", "E7_SLEWFIX ", "E7_SLEWMISS ", "E7_SLEWSKIP "): [print("   " + tag[3:].strip(), x) for x in L(tag)]
print("== insertion / legalization")
for tag in ("E7_CELLS ", "E7_INS ", "E7_INSERR ", "E7_DPL ", "E7_CHKPL ", "E7_MOVE ", "E7_ERR "): [print("   " + tag[3:].strip(), x) for x in L(tag)]
PY
echo "   replayable commands: $G/eco_cmds.tcl ($(wc -l < $G/eco_cmds.tcl 2>/dev/null) lines)"
echo "== dry run done (no odb written).  $(date)"
