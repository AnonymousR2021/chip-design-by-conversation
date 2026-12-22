#!/bin/bash
# step_chk3.sh -- read-only check before the third ECO round (5_2_route.odb + RCX spef, design unchanged):
#   1) full paths of the 2 FF hold violations (which cells, any repeaters inserted by eco2)
#   2) how many endpoints have tight setup slack (< 10 / 30 / 50 ps), paths of the worst 8 (which weak cells)
#   3) how many endpoints have tight hold slack (SS < 30 / FF < 30 / FF < 50)
#   4) tools: does replace_cell exist / its usage; which stronger cells of the same kind are in the library (DFFHQN / INV / BUF / AND / OR ...)
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
S=$G/orfs/results/asap7/npu_chip/base
echo "== pre-third-round check (read-only)  $(date)  node $(hostname)"
for f in $S/5_2_route.odb $G/5_2_route_rcx.spef $G/open_nohr.tcl; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
[ $G/5_2_route_rcx.spef -nt $S/5_2_route.odb ] || { echo "spef is older than 5_2_route.odb <<<"; exit 1; }
cat > $G/chk3.tcl << 'TCL'
puts "C3_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc nv {dly c th} { return [llength [find_timing_paths -path_delay $dly -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max $th]] }
# 3) endpoints with tight margin
foreach {dly c th} {max wc 10 max wc 30 max wc 50 max wc 100 max bc 50 min wc 30 min bc 0 min bc 30 min bc 50} { puts "C3_N $dly $c < $th : [nv $dly $c $th]" }
# 4) tools
puts "C3_CMD replace_cell [expr {[llength [info commands replace_cell]] ? "yes" : "no"}]"
puts "C3_HELP_BEGIN"; catch {help replace_cell}; puts "C3_HELP_END"
foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] { set n [$m getName]
  if {[regexp {^(DFFHQN|DFFHQ|DFFLQN|INVx|BUFx|AND2x|OR2x|NAND2x|NOR2x|AO21x|OA21x|XOR2x|XNOR2x)} $n]} { puts "C3_CELL $n [expr {[$m getWidth]/1000.0}]" } } }
# 1) FF hold violating paths (collect endpoint names first)
set EP {}; foreach p [find_timing_paths -path_delay min -corner bc -group_path_count 100 -endpoint_path_count 1 -slack_max 0.0] { lappend EP [get_full_name [get_property $p endpoint]] }
foreach e $EP { puts "C3_PATH_BEGIN hold bc $e"; catch {report_checks -path_delay min -corner bc -to [get_pins $e] -fields {slew cap fanout} -digits 1}; puts "C3_PATH_END" }
# 2) worst 8 setup endpoints
set EP {}; foreach p [find_timing_paths -path_delay max -corner wc -group_path_count 8 -endpoint_path_count 1] { lappend EP [get_full_name [get_property $p endpoint]] }
foreach e $EP { puts "C3_PATH_BEGIN setup wc $e"; catch {report_checks -path_delay max -corner wc -to [get_pins $e] -fields {slew cap fanout} -digits 1}; puts "C3_PATH_END" }
puts "C3_DONE [clock seconds]"
TCL
apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/chk3.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/chk3.out 2>&1
grep -a "Peak memory" $G/chk3.out | tail -1 | sed 's/^/   /'
grep -aq "^C3_DONE" $G/chk3.out || { echo "!! not finished, last 25 lines:"; tail -25 $G/chk3.out | sed 's/^/      /'; }
echo "== endpoints with tight slack"; grep -a "^C3_N " $G/chk3.out | sed 's/^C3_N /   /'
echo "== tools"; grep -a "^C3_CMD" $G/chk3.out | sed 's/^C3_CMD /   /'
awk '/^C3_HELP_BEGIN/{p=1;next} /^C3_HELP_END/{p=0} p' $G/chk3.out | tr -s ' \n' ' ' | cut -c1-300 | sed 's/^/   usage: /'; echo
echo "   cells in the library (name width um):"; grep -a "^C3_CELL" $G/chk3.out | awk '{printf "%s(%s) ", $2, $3} END{print ""}' | fold -w 160 | sed 's/^/      /'
echo "== paths"
awk '/^C3_PATH_BEGIN/{print "   ---- " substr($0, 15); p=1; next} /^C3_PATH_END/{p=0} p && NF' $G/chk3.out | cut -c1-140 | sed 's/^/   /'
echo "== check done (read-only).  $(date)"
