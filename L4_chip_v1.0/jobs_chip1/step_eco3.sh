#!/bin/bash
# step_eco3.sh -- 5b third ECO round (one bigmem job), on top of the second round (setup 0 / SS hold 0 / FF hold 2):
#   A) selection (5_2_route.odb + RCX, read-only):
#      hold : endpoints with SS slack < HTSS (40) or FF slack < HTFF (60) (FF target raised to 60: last round showed clock reroute variation ~40 ps)
#      setup: endpoints with SS setup slack < SUT (120) -> weak cells on the worst path (INVx1 / BUFx2 / DFFHQNx1 / OR2x2 ...) upsized one step in place
#             (replace_cell, same ports); paths whose endpoint FF hold slack < HOLDG (100) are not changed (upsizing speeds them up and could hurt hold)
#      slew : untouched this round (reported only, does not block finishing; touching it would change the speed of many paths)
#   B) on 4_cts.odb (second-round version): cells replaced first, then hold insertion (driver -> [n HB4] -> BUFx4 -> endpoint, all next to the driver; walking back via circuit objects)
#      -> detailed_placement -> write to disk -> check_placement
#   C) swap 4_cts.odb -> step_chip RESUME=grt DRY=6 (gate 5 glue->core SS setup limit GATE5IS) -> step_rcx
#   Backup: the first time, the current 4_cts.odb is saved as keep_pre_eco/4_cts_eco3src.odb and every rerun starts from it; the current 5_2 / spef are moved to keep_eco2_route/
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
J=${JOBS:-$NPU/jobs/chip1}; G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}
HTSS=${HTSS:-40}; HTFF=${HTFF:-60}; HBSS=${HBSS:-90}; HBFF=${HBFF:-8}; NMAX=${NMAX:-10}; SUMARGIN=${SUMARGIN:-150}; SUT=${SUT:-120}; HOLDG=${HOLDG:-100}
GATE5IS=${GATE5IS:--900}
S=$G/orfs/results/asap7/npu_chip/base; K=$G/keep_pre_eco; R1=$G/keep_eco2_route
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
VARS='GPL_ROUTABILITY_DRIVEN=0 SKIP_ANTENNA_REPAIR=1 SKIP_INCREMENTAL_REPAIR=1 SETUP_SLACK_MARGIN=-650'
echo "== 5b third ECO round  $(date)  node $(hostname)  CPU $NC  hold target SS $HTSS / FF $HTFF  setup cell swap < $SUT ps (hold guard $HOLDG)"
[ -s $K/4_cts.odb ] && [ -s $K/5_2_route.odb ] || { echo "no originals in keep_pre_eco <<<"; exit 1; }
for f in $J/step_chip.sh $J/step_rcx.sh; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done

# ---------------- A) selection ----------------
if [ -s $G/eco3_sel.txt ] && [ ! -s $S/5_2_route.odb ]; then
  echo "== A) selection: eco3_sel.txt already exists (selected last time, 5_2 already moved away), using it directly"
else
  echo "== A) selection (5_2_route.odb + RCX)  $(date +%H:%M)"
  for f in $S/5_2_route.odb $G/5_2_route_rcx.spef $G/open_nohr.tcl; do [ -s $f ] || { echo "   missing $f <<<"; exit 1; }; done
  [ $G/5_2_route_rcx.spef -nt $S/5_2_route.odb ] || { echo "   spef is older than 5_2_route.odb (not the RCX of this routing) <<<"; exit 1; }
  cat > $G/eco3sel.tcl << TCL
set HTSS $HTSS; set HTFF $HTFF; set SUT $SUT
TCL
  cat >> $G/eco3sel.tcl << 'TCL'
puts "S2_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsl {dly c to} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -to $to -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
set out [open /gds/eco3_sel.txt w]
# hold: collect endpoint names only first (path objects are freed at the next find_timing_paths)
set EP {}
foreach {c th} [list wc $HTSS bc $HTFF] {
  foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max $th] {
    set e [pn [get_property $p endpoint]]; if {[lsearch -exact $EP $e] < 0} { lappend EP $e }
  }
}
set nh 0
foreach e $EP {
  set p [lindex [get_pins -quiet $e] 0]; if {$p eq ""} { puts "S2_SKIP hold is not a pin: $e"; continue }
  set d [drv $p]; set dn [expr {$d eq "" ? "-" : [pn $d]}]; set dr [expr {$d eq "" ? "-" : [get_property $d ref_name]}]
  puts $out "H|$e|[wsl min wc $p]|[wsl min bc $p]|[wsl max wc $p]|$dn|$dr"; incr nh
}
puts "S2_HOLD $nh"
# setup: endpoints with slack < SUT -> take each stage's driver cell (instance / type) from the report text of the worst path, together with the endpoint's SS setup and FF hold
close $out
set out [open /gds/eco3_sel.txt a]
set SE {}; foreach p [find_timing_paths -path_delay max -corner wc -group_path_count 100000 -endpoint_path_count 1 -slack_max $SUT] { lappend SE [pn [get_property $p endpoint]] }
set nu 0
foreach e $SE {
  set p [lindex [get_pins -quiet $e] 0]; if {$p eq ""} continue
  set su [wsl max wc $p]; set hb [wsl min bc $p]
  set txt ""
  if {[catch {sta::redirect_string_begin; report_checks -path_delay max -corner wc -to $p -fields {fanout} -digits 1; set txt [sta::redirect_string_end]}]} { catch {sta::redirect_string_end}; continue }
  foreach ln [split $txt "\n"] {
    # the line of the driver's output pin (has a fanout count): "  fanout  delay  time ^/v instance/pin (type)"
    if {[regexp {^\s+\d+\s+[-\d.]+\s+[-\d.]+\s+[\^v]\s+(\S+)/(\S+)\s+\((\S+)\)} $ln -> inst pin ref]} { puts $out "U|$inst|$ref|$e|$su|$hb"; incr nu }
  }
}
close $out
puts "S2_SETUP endpoints [llength $SE] cell lines $nu"
puts "S2_DONE [clock seconds]"
TCL
  apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco3sel.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/eco3sel.out 2>&1
  grep -aE "^S2_" $G/eco3sel.out | grep -v S2_START | head -12 | sed 's/^S2_/   /'
  grep -aq "^S2_DONE" $G/eco3sel.out && [ -s $G/eco3_sel.txt ] || { echo "   selection not finished, last 20 lines: <<<"; tail -20 $G/eco3sel.out | sed 's/^/      /'; exit 1; }
fi
python3 - $G/eco3_sel.txt $HTSS $HTFF $HOLDG << 'PY'
import sys, collections
L = [l.rstrip("\n").split("|") for l in open(sys.argv[1])]
H = [l for l in L if l[0] == "H"]; U = [l for l in L if l[0] == "U"]
ht, hf, hg = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
if H: print(f"   hold endpoints {len(H)} (SS < {ht:.0f}: {sum(1 for h in H if float(h[2]) < ht)}, FF < {hf:.0f}: {sum(1 for h in H if float(h[3]) < hf)}); worst SS {min(float(h[2]) for h in H):.1f}, FF {min(float(h[3]) for h in H):.1f}; min setup {min(float(h[4]) for h in H):.1f}")
else: print("   hold endpoints 0")
print("   hold by core:", dict(collections.Counter(h[1].split("/")[0].split(".")[0] if "/" in h[1] else "top" for h in H).most_common(9)))
ep = {u[3]: (float(u[4]), float(u[5])) for u in U}
print(f"   setup endpoints {len(ep)}: worst {min((v[0] for v in ep.values()), default=0):.1f}; of which FF hold < {hg:.0f} (not changed) {sum(1 for v in ep.values() if v[1] < hg)}")
print("   cell types on the paths:", dict(collections.Counter(u[2] for u in U).most_common(10)))
PY

# ---------------- B) insert on 4_cts ----------------
echo "== B) insert on 4_cts + legalize  $(date +%H:%M)"
if [ -s $K/4_cts_eco3src.odb ]; then echo "   starting point $K/4_cts_eco3src.odb (saved last time)"; cp -p $K/4_cts_eco3src.odb $S/4_cts.odb
else cp -p $S/4_cts.odb $K/4_cts_eco3src.odb; echo "   current 4_cts.odb saved as $K/4_cts_eco3src.odb"; fi
cat > $G/eco3apply.tcl << TCL
set HTSS $HTSS; set HTFF $HTFF; set HBSS $HBSS; set HBFF $HBFF; set NMAX $NMAX; set SUMARGIN $SUMARGIN; set HOLDG $HOLDG
TCL
cat >> $G/eco3apply.tcl << 'TCL'
puts "B2_START [clock seconds]"
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]; set n0 [llength [$blk getInsts]]
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
proc inpin {cell} { foreach q [get_pins -quiet -of_objects $cell] { if {[get_property $q direction] eq "input"} { return $q } }; return "" }
proc ref {cell} { return [get_property $cell ref_name] }
proc ismacro {cell} { set i [odbinst [pn $cell]]; if {$i eq ""} { return 0 }; return [expr {[[$i getMaster] getType] eq "BLOCK"}] }
proc cloc {cell} {
  # center of an ordinary cell (um); macro / not found -> ""
  global u; set i [odbinst [pn $cell]]; if {$i eq "" || [[$i getMaster] getType] eq "BLOCK"} { return "" }
  set b [$i getBBox]; return [list [expr {([$b xMin] + [$b xMax]) / 2.0 / $u}] [expr {([$b yMin] + [$b yMax]) / 2.0 / $u}]]
}
set MAC {}; foreach i [$blk getInsts] { if {[[$i getMaster] getType] eq "BLOCK"} { set b [$i getBBox]; lappend MAC [list [expr {[$b xMin]/double($u)}] [expr {[$b yMin]/double($u)}] [expr {[$b xMax]/double($u)}] [expr {[$b yMax]/double($u)}]] } }
set da [$blk getDieArea]; set DX [expr {[$da xMax] / double($u)}]; set DY [expr {[$da yMax] / double($u)}]
proc snap {x y} {
  global MAC DX DY
  foreach m $MAC { lassign $m x0 y0 x1 y1; if {$x > $x0 - 2 && $x < $x1 + 2 && $y > $y0 - 2 && $y < $y1 + 2} { if {$y - $y0 < $y1 - $y} { set y [expr {$y0 - 3.0}] } else { set y [expr {$y1 + 3.0}] } } }
  return [list [format %.2f [expr {max(1.0, min($DX - 1.0, $x))}]] [format %.2f [expr {max(1.0, min($DY - 1.0, $y))}]]]
}
set LC(HB) [lindex [get_lib_cells */HB4xp67_ASAP7_75t_R] 0]; set LC(B4) [lindex [get_lib_cells */BUFx4_ASAP7_75t_R] 0]
set LC(B5) [lindex [get_lib_cells */BUFx5_ASAP7_75t_R] 0]; set LC(B8) [lindex [get_lib_cells */BUFx8_ASAP7_75t_R] 0]
set ID 0; set NERR 0; array set CNT {}
proc ins {t net loads loc} {
  global LC ID NERR CNT
  incr ID
  if {[catch {insert_buffer -buffer_cell $LC($t) -net $net -load_pins $loads -location $loc -buffer_name eco3_$ID} e]} { incr NERR; if {$NERR <= 8} { puts "B2_ERR $t [pn [lindex $loads 0]]: $e" }; return "" }
  if {[info exists CNT($t)]} { incr CNT($t) } else { set CNT($t) 1 }
  return [drv [lindex $loads 0]]
}
set fh [open /gds/eco3_sel.txt]; set HL {}; set UL {}
while {[gets $fh ln] >= 0} { set f [split $ln "|"]; if {[lindex $f 0] eq "H"} { lappend HL $f } elseif {[lindex $f 0] eq "U"} { lappend UL $f } }
close $fh
puts "B2_READ hold [llength $HL] setup cell lines [llength $UL]"
# ---- hold: driver -> [n HB4] -> BUFx4 -> endpoint, all next to the driver ----
array set DONE {}; set nh 0; set nhskip 0; set hist {}
foreach h $HL {
  lassign $h - ep ss ff su - -
  set p [lindex [get_pins -quiet $ep] 0]; if {$p eq ""} { incr nhskip; puts "B2_HSKIP not found $ep"; continue }
  set d [drv $p]; if {$d eq ""} { incr nhskip; puts "B2_HSKIP no driver $ep"; continue }
  set loc [cloc $d]; if {$loc eq ""} { incr nhskip; puts "B2_HSKIP driver is a macro $ep ([pn $d])"; continue }
  set loc [snap {*}$loc]
  set nss [expr {$ss < $HTSS ? int(ceil(($HTSS - $ss) / double($HBSS))) : 0}]
  set nff [expr {$ff < $HTFF ? int(ceil(($HTFF - $ff) / double($HBFF))) : 0}]
  set n [expr {max(1, $nss, $nff)}]
  set ncap [expr {int(floor(($su - $SUMARGIN) / double($HBSS + 15)))}]
  if {$n > $ncap} { puts "B2_HCAP $ep needs $n, setup $su allows only $ncap"; set n $ncap }
  if {$n > $NMAX} { set n $NMAX }
  if {$n < 1} { incr nhskip; continue }
  set b [ins B4 [get_nets -of_objects $p] $p $loc]; if {$b eq ""} continue
  set last $b
  for {set k 0} {$k < $n} {incr k} { set a [inpin $last]; set nb [ins HB [get_nets -of_objects $a] $a $loc]; if {$nb eq ""} break; set last $nb }
  set DONE($ep) 1; incr nh; lappend hist $n
}
set h1 0; set h2 0; set h3 0; foreach x $hist { if {$x == 1} { incr h1 } elseif {$x <= 3} { incr h2 } else { incr h3 } }
puts "B2_HOLD fixed $nh endpoints (1 HB: $h1, 2~3: $h2, 4 or more: $h3), skipped $nhskip"
# ---- setup (after hold: doing replace_cell first makes the later insert_buffer report EST-0104): weak cells swapped in place to one size stronger (same ports); paths whose endpoint FF hold < HOLDG are not swapped ----
array set UP {INVx1_ASAP7_75t_R INVx4_ASAP7_75t_R INVxp33_ASAP7_75t_R INVx4_ASAP7_75t_R INVxp67_ASAP7_75t_R INVx4_ASAP7_75t_R INVx2_ASAP7_75t_R INVx4_ASAP7_75t_R
  BUFx2_ASAP7_75t_R BUFx4_ASAP7_75t_R BUFx3_ASAP7_75t_R BUFx4_ASAP7_75t_R DFFHQNx1_ASAP7_75t_R DFFHQNx2_ASAP7_75t_R
  OR2x2_ASAP7_75t_R OR2x4_ASAP7_75t_R AND2x2_ASAP7_75t_R AND2x4_ASAP7_75t_R AO21x1_ASAP7_75t_R AO21x2_ASAP7_75t_R
  NAND2xp33_ASAP7_75t_R NAND2x2_ASAP7_75t_R NAND2xp5_ASAP7_75t_R NAND2x2_ASAP7_75t_R NAND2xp67_ASAP7_75t_R NAND2x2_ASAP7_75t_R NAND2x1_ASAP7_75t_R NAND2x2_ASAP7_75t_R
  NOR2xp33_ASAP7_75t_R NOR2x2_ASAP7_75t_R NOR2xp67_ASAP7_75t_R NOR2x2_ASAP7_75t_R NOR2x1_ASAP7_75t_R NOR2x2_ASAP7_75t_R
  XOR2xp5_ASAP7_75t_R XOR2x2_ASAP7_75t_R XNOR2xp5_ASAP7_75t_R XNOR2x2_ASAP7_75t_R}
array set SWAPPED {}; set nsw 0; set nguard 0; set nkeep 0; set nserr 0; array set SWC {}
foreach uline $UL {
  lassign $uline - inst ref ep su hb
  if {[info exists SWAPPED($inst)]} continue
  if {$hb < $HOLDG} { incr nguard; continue }
  if {![info exists UP($ref)]} { incr nkeep; continue }
  set c [lindex [get_cells -quiet $inst] 0]; if {$c eq ""} { incr nserr; if {$nserr <= 5} { puts "B2_ERR cell not found $inst" }; continue }
  if {[get_property $c ref_name] ne $ref} { set SWAPPED($inst) 1; continue }
  set lc [lindex [get_lib_cells */$UP($ref)] 0]
  if {[catch {replace_cell $c $lc} e]} { incr nserr; if {$nserr <= 5} { puts "B2_ERR replace_cell $inst $ref: $e" }; continue }
  set SWAPPED($inst) 1; incr nsw; set k "$ref->$UP($ref)"; if {[info exists SWC($k)]} { incr SWC($k) } else { set SWC($k) 1 }
}
puts "B2_SWAP swapped $nsw cells (lines skipped by the hold guard $nguard, already strong / not in the table $nkeep, errors $nserr)"
foreach k [lsort [array names SWC]] { puts "B2_SWAPC $k $SWC($k)" }
incr NERR $nserr
foreach t [lsort [array names CNT]] { puts "B2_CELLS $t $CNT($t)" }
puts "B2_ADDED [expr {[llength [$blk getInsts]] - $n0}] (cells $n0 -> [llength [$blk getInsts]]) errors $NERR"
if {$NERR > 0} { puts "B2_STOP errors present, odb not written"; exit 1 }
set t0 [clock seconds]
if {[catch {detailed_placement} e]} { puts "B2_STOP detailed_placement failed: $e"; exit 1 }
puts "B2_DPL [expr {[clock seconds] - $t0}] s"
write_db /gds/orfs/results/asap7/npu_chip/base/4_cts_eco3.odb
puts "B2_WRITTEN"
if {[catch {check_placement -verbose} e]} { puts "B2_STOP check_placement failed: $e"; exit 1 }
puts "B2_CHKPL ok"
puts "B2_DONE [clock seconds]"
TCL
rm -f $S/4_cts_eco3.odb
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco3apply.tcl; exit' | $MK open_cts" > $G/eco3apply.out 2>&1
grep -aE "^B2_" $G/eco3apply.out | grep -vE "^B2_(START|HSKIP)" | head -30 | sed 's/^B2_/   /'
n=$(grep -ac "^B2_HSKIP" $G/eco3apply.out); [ "$n" != 0 ] && { echo "   hold skipped $n, first 5:"; grep -a "^B2_HSKIP" $G/eco3apply.out | head -5 | sed 's/^B2_HSKIP/      /'; }
grep -a "Peak memory" $G/eco3apply.out | tail -1 | sed 's/^/   /'
if ! grep -aq "^B2_DONE" $G/eco3apply.out || [ ! -s $S/4_cts_eco3.odb ]; then
  echo "!! insertion / legalization not finished, last 25 lines:"; tail -25 $G/eco3apply.out | sed 's/^/      /'; echo "   4_cts.odb not swapped <<<"; exit 1
fi

# ---------------- C) swap files -> routing -> RCX ----------------
echo "== C) swap files  $(date +%H:%M)"
mv $S/4_cts_eco3.odb $S/4_cts.odb && echo "   4_cts.odb = third-round ECO version"
mkdir -p $R1
for f in $S/5_2_route.odb $S/5_2_route.sdc $G/5_2_route_rcx.spef $G/rcx5a.txt; do [ -e $f ] && mv $f $R1/ && echo "   $(basename $f) -> $R1/"; done
echo "== global routing + detailed routing (gate 5 glue->core SS setup limit $GATE5IS)  $(date +%H:%M)"
OUT=$G RESUME=grt DRY=6 CHIP_DIAG=1 GATE5=-300 GATE5IS=$GATE5IS ORFSVARS="$VARS" bash $J/step_chip.sh || { echo "step_chip stopped (see above) <<<"; exit 1; }
echo "== RCX  $(date +%H:%M)"
OUT=$G bash $J/step_rcx.sh || { echo "RCX not finished <<<"; exit 1; }
echo "== 5b third round all done.  $(date)"
