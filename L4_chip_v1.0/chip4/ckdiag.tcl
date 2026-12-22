estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
proc wmin {a b} { if {$a eq "none"} { return $b }; if {$b eq "none"} { return $a }; return [expr {min($a, $b)}] }
set CO {}; foreach i [[ord::get_db_block] getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { regexp {K\\?\[(\d+)\\?\]} [$i getName] -> k; lappend CO [list $k [$i getName]] } }
set CC {}; foreach c [lsort -integer -index 0 $CO] { lappend CC [get_cells [lindex $c 1]] }
# v2 grouping: G(k) = glue registers with K[k]. in the name (u_s2 / u_loc / u_r / u_m / u_cr / u_cm), GM = the rest (s1 / center). S2(k) = the u_s2 driving the core.
array set G {}; array set S2 {}; set GM {}; set ALLG {}
foreach c [all_registers -cells] {
  if {[get_property $c ref_name] eq "npu_array"} continue
  set fn [get_full_name $c]; lappend ALLG $c
  if {[regexp {K\\?\[(\d+)\\?\]\.} $fn -> k]} { lappend G($k) $c; if {[regexp {\.u_s2/} $fn]} { lappend S2($k) $c } } else { lappend GM $c }
}
puts "NGRP cores [llength $CC] glue [llength $ALLG] ([join [lmap k [lsort -integer [array names G]] {set x "G$k [llength $G($k)]"}] {, }], GM [llength $GM])"
foreach c {wc bc} { for {set k 0} {$k < [llength $CC]} {incr k} { puts "==ARR $c core$k=="; catch {report_checks -path_delay min -corner $c -from [lindex $CC $k] -format full_clock_expanded -digits 1} } }
foreach c {wc bc} {
  puts "GRP $c int [wsc max $c -from [get_clocks clk] -to [get_clocks clk]] [wsc min $c -from [get_clocks clk] -to [get_clocks clk]]"
  puts "GRP $c g2g [wsc max $c -from $ALLG -to $ALLG] [wsc min $c -from $ALLG -to $ALLG]"
  set s none; set h none; set s2 none; set h2 none
  for {set k 0} {$k < [llength $CC]} {incr k} {
    set a [wsc max $c -from $S2($k) -to [lindex $CC $k]]; set b [wsc min $c -from $S2($k) -to [lindex $CC $k]]
    puts "GRPK $c i2c $k $a $b"
    set s [wmin $s $a]; set h [wmin $h $b]
    set s2 [wmin $s2 [wsc max $c -from [lindex $CC $k] -to $G($k)]]; set h2 [wmin $h2 [wsc min $c -from [lindex $CC $k] -to $G($k)]]
  }
  puts "GRP $c i2c $s $h"; puts "GRP $c c2o $s2 $h2"
}
if {[catch {puts "SLEW [sta::max_slew_violation_count] [sta::max_capacitance_violation_count]"}]} { puts "SLEW none none" }
set nc 0; foreach i [[ord::get_db_block] getInsts] { if {[regexp {^clone.*(ctrunk|gtrunk)} [$i getName]]} { incr nc } }; puts "CLONETRUNK $nc"
set nd 0; set ndc 0; foreach n [[ord::get_db_block] getNets] { set r [$n getNonDefaultRule]; if {$r ne "NULL" && $r ne ""} { incr nd; if {[$n getSigType] eq "CLOCK"} { incr ndc } } }; puts "NDRNETS $nd $ndc"
puts "==CELLUSE=="; catch {report_cell_usage}; puts "==CELLEND=="
puts "==WORST=="
foreach c {wc bc} { catch {report_checks -path_delay [expr {$c eq "wc" ? "max" : "min"}] -corner $c -from [get_clocks clk] -to [get_clocks clk] -format full_clock_expanded -digits 1} }
puts "==END=="
