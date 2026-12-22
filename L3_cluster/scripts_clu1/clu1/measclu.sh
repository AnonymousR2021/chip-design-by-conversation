#!/bin/bash
#SBATCH -J measclu
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=100G
#SBATCH -t 2:00:00
#SBATCH -o logs/npu/measclu_%j.txt
# 16-tile post-CTS measurement (read-only, changes nothing in clu1). Measured from 4_cts.odb (estimated parasitics, same as gate 4):
#   1) clock latency distribution of register groups (SS / FF): those driving output ports / receiving input ports / cluster head (Hh) / FIFO (F) / tile clk pins -> sets HLAT
#      (clu1 35880685: the SDC's HLAT 1400 was the 2-tile value; the cluster head is actually about 6 ns -> output-port setup -3870 ~ -4087, the repairs of CTS and 5_1 were wasted, 5_1 used 210 GB and was killed)
#   2) on which paths are the 3345 hold buffers inserted by the CTS step (start group -> end group)
#   3) h2t (cluster head -> tile0) worst setup path (-224 estimated) and the full clock expansion of the worst I/O path
#   Usage: OUT=$SCR/clu1 sbatch -p scavenge --no-requeue measclu.sh
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-4}; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/clu1}; NICK=npu_clu; S=$G/orfs/results/asap7/$NICK/base
NS=${NS:-150}   # max registers sampled per group for latency
echo "start $(date)  node $(hostname)  dir $G"
for f in $S/4_cts.odb $G/rccal.tcl $G/config.mk; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
echo "   4_cts.odb time $(date -r $S/4_cts.odb +%m-%d_%H:%M); in the SDC: $(grep -a "set_clock_latency\|set_output_delay -max" $G/constraint.sdc | tr '\n' ' ')"
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"

cat > $G/measclu.tcl << TCL
set NS $NS
TCL
cat >> $G/measclu.tcl << 'TCL'
source /gds/rccal.tcl
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
set blk [ord::get_db_block]
# ---- grouping
set H {}; foreach c [all_registers -cells] { if {[get_property $c ref_name] ne "npu_tile"} { lappend H $c } }
set F {}; set Hh {}; foreach c $H { set fn [get_full_name $c]; if {[regexp {\.(fq|fcnt|fwp|frp)\[} $fn] || [regexp {\.k_cr\$} $fn]} { lappend F $c } else { lappend Hh $c } }
set T {}; foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_tile"} { regexp {BK\\?\[(\d+)\\?\]} [$i getName] -> k; lappend T [list $k [$i getName]] } }
set TC {}; foreach t [lsort -integer -index 0 $T] { lappend TC [get_cells [lindex $t 1]] }
set OR {}; catch {set OR [all_fanin -to [all_outputs] -startpoints_only -only_cells]}
set IR {}; catch {set IR [all_fanout -from [all_inputs -no_clocks] -endpoints_only -only_cells]}
set OR2 {}; foreach c $OR { if {[get_property $c ref_name] ne "npu_tile"} { lappend OR2 $c } }
set IR2 {}; foreach c $IR { if {[get_property $c ref_name] ne "npu_tile"} { lappend IR2 $c } }
puts "NGRP Hh [llength $Hh] F [llength $F] tile [llength $TC] out_reg [llength $OR2] in_reg [llength $IR2]"
# ---- 1) clock latency: for a path starting at the register, the arrival at the first point (clock pin) = clock latency (clock edge 0). Converted to a string immediately each time (lesson from the pdiag segfault)
proc lat {c corner} {
  set v none
  foreach p [find_timing_paths -from $c -path_delay max -corner $corner -group_path_count 1 -endpoint_path_count 1] {
    if {[catch {set pts [get_property $p points]; if {[llength $pts]} { set v [format %.1f [get_property [lindex $pts 0] arrival]] }} e]} { if {![info exists ::LATERR]} { set ::LATERR 1; puts "LATERR $e" } }
  }
  return $v
}
proc sample {lst n} { set m [llength $lst]; if {$m <= $n} { return $lst }; set out {}; for {set i 0} {$i < $n} {incr i} { lappend out [lindex $lst [expr {int($i * $m / $n)}]] }; return $out }
foreach corner {wc bc} {
  foreach {g lst} [list out_reg $OR2 in_reg $IR2 Hh $Hh F $F tile $TC] {
    foreach c [sample $lst $NS] { set v [lat $c $corner]; if {$v ne "none"} { puts "LAT $corner $g $v [get_full_name $c]" } }
  }
}
# ---- 2) hold buffers: instances whose names start with hold; walk the buffer chain forward / backward to non-buffer cells, record start group -> end group
proc isbuf {i} { set m [[$i getMaster] getName]; return [expr {[regexp {^(BUF|HB)} $m] || [string match hold* [$i getName]]}] }
proc cls {x} {
  # x: {inst iterm} or {bterm name}
  if {[lindex $x 0] eq "port"} { regsub -all {\[\d+\]} [lindex $x 1] "" n; return "port:$n" }
  set i [lindex $x 0]; set n [$i getName]
  if {[[$i getMaster] getName] eq "npu_tile"} { regexp {BK\\?\[(\d+)\\?\]} $n -> k; regsub -all {\[\d+\]} [[[lindex $x 1] getMTerm] getName] "" p; return "tile$k.$p" }
  regsub -all {\\?\[\d+\\?\]} $n "" n; regsub {\$_.*$} $n "" n; regsub {^CL\.} $n "" n
  return $n
}
proc walk {net dir depth} {
  if {$net eq "NULL" || $depth > 40} { return {{port ?}} }
  set out {}
  if {$dir eq "fwd"} {
    foreach it [$net getITerms] { if {[$it isInputSignal]} { set i [$it getInst]; if {[isbuf $i]} { foreach o [$i getITerms] { if {[$o isOutputSignal]} { lappend out {*}[walk [$o getNet] fwd [expr {$depth + 1}]] } } } else { lappend out [list $i $it] } } }
    foreach b [$net getBTerms] { lappend out [list port [$b getName]] }
  } else {
    foreach it [$net getITerms] { if {[$it isOutputSignal]} { set i [$it getInst]; if {[isbuf $i]} { foreach o [$i getITerms] { if {[$o isInputSignal]} { lappend out {*}[walk [$o getNet] bwd [expr {$depth + 1}]] } } } else { lappend out [list $i $it] } } }
    foreach b [$net getBTerms] { lappend out [list port [$b getName]] }
  }
  return $out
}
set nh 0; array set PAIR {}
foreach i [$blk getInsts] {
  if {![string match hold* [$i getName]]} { continue }
  incr nh
  # count only from the first hold buffer of a chain (its input is not driven by a hold buffer)
  set inn NULL; set outn NULL
  foreach it [$i getITerms] { if {[$it isInputSignal]} { set inn [$it getNet] }; if {[$it isOutputSignal]} { set outn [$it getNet] } }
  set first 1; if {$inn ne "NULL"} { foreach it [$inn getITerms] { if {[$it isOutputSignal] && [string match hold* [[$it getInst] getName]]} { set first 0 } } }
  if {!$first} { continue }
  set s [lindex [walk $inn bwd 0] 0]; set sc [expr {$s eq "" ? "?" : [cls $s]}]
  foreach e [walk $outn fwd 0] { set k "$sc -> [cls $e]"; if {[info exists PAIR($k)]} { incr PAIR($k) } else { set PAIR($k) 1 } }
}
puts "NHOLD $nh"
foreach k [array names PAIR] { puts "HPAIR $PAIR($k) $k" }
# per buffer type (to see roughly what was inserted)
array set MS {}; foreach i [$blk getInsts] { if {[string match hold* [$i getName]]} { set m [[$i getMaster] getName]; if {[info exists MS($m)]} { incr MS($m) } else { set MS($m) 1 } } }
foreach m [array names MS] { puts "HMASTER $MS($m) $m" }
# ---- 3) worst paths (full clock expansion)
set t0 [lindex $TC 0]
puts "==H2T=="; catch {report_checks -path_delay max -corner wc -from $H -to $t0 -format full_clock_expanded -digits 1}
puts "==OUT=="; catch {report_checks -path_delay max -corner wc -to [all_outputs] -format full_clock_expanded -digits 1}
puts "==IN=="; catch {report_checks -path_delay max -corner wc -from [all_inputs -no_clocks] -format full_clock_expanded -digits 1}
puts "==HOLDW=="; catch {report_checks -path_delay min -corner bc -from [get_clocks clk] -to [get_clocks clk] -format full_clock_expanded -digits 1}
puts "==END=="
TCL
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/measclu.tcl; exit' | $MK open_cts" > $G/measclu.txt 2>&1
echo "== openroad ended $(date)  peak memory: $(grep -aoE 'Peak memory: [0-9]+KB' $G/measclu.txt | tail -1)"
grep -aE "^NGRP|^NHOLD|^LATERR|Error|ERROR|Signal" $G/measclu.txt | head -8 | sed 's/^/   /'
python3 - $G/measclu.txt << 'PY'
import sys, re, collections, statistics as st
t = open(sys.argv[1], errors="replace").read()
d = collections.defaultdict(list)
for c, g, v, n in re.findall(r"^LAT (\w+) (\w+) (\S+) (\S+)$", t, re.M): d[(c, g)].append((float(v), n))
print("== 1) clock latency (ps; estimated parasitics; sampled per group)")
print(f"   {'group':8s} {'cnr':3s} {'count':>5s} {'min':>8s} {'median':>8s} {'max':>8s}   min / max register")
for g in ("out_reg", "in_reg", "Hh", "F", "tile"):
    for c in ("wc", "bc"):
        v = sorted(d[(c, g)])
        if not v: print(f"   {g:8s} {c:3s}     0"); continue
        x = [a for a, _ in v]
        print(f"   {g:8s} {c:3s} {len(x):5d} {x[0]:8.1f} {st.median(x):8.1f} {x[-1]:8.1f}   {v[0][1][:45]} / {v[-1][1][:45]}")
def pre(n): return re.sub(r"[\[\\$].*", "", re.sub(r"^CL\[0\]\.", "", n))
for g in ("out_reg", "in_reg"):
    grp = collections.defaultdict(list)
    for a, n in d[("wc", g)]: grp[pre(n)].append(a)
    if grp: print(f"   {g} SS by register-name prefix:")
    for k, y in sorted(grp.items()): print(f"     {k:16s} {len(y):4d}  median {st.median(y):8.1f}  {min(y):8.1f} ~ {max(y):8.1f}")
m = re.search(r"^NHOLD (\d+)", t, re.M); print(f"== 2) hold buffers (instance name hold*): {m.group(1) if m else 'not read'}")
hp = sorted(((int(a), b) for a, b in re.findall(r"^HPAIR (\d+) (.*)$", t, re.M)), reverse=True)
print(f"   start group -> end group (per chain, top 25 / {len(hp)} kinds in total):"); [print(f"     {a:5d}  {b}") for a, b in hp[:25]]
for a, b in re.findall(r"^HMASTER (\d+) (\S+)$", t, re.M): print(f"   type {b}: {a}")
PY
echo "== 3) worst paths (summary; full text in the ==H2T== / ==OUT== / ==IN== / ==HOLDW== sections of $G/measclu.txt)"
for s in H2T OUT IN HOLDW; do
  echo "   -- $s"; awk -v s="==$s==" '$0==s{p=1;next} /^==[A-Z0-9]+==$/{p=0} p' $G/measclu.txt | grep -aE "^Startpoint|^Endpoint|slack|clock network delay|data arrival time|data required time" | head -8 | sed 's/^/     /'
done
echo "end $(date)"
