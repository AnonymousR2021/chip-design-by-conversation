# read-only: setup (SS) / hold (FF) of every path class in the tile -- grouped by endpoint: violation count, worst slack, start point of the worst one.
#   After CTS, estimated parasitics (setRC + clock on M8); after routing (6_final.spef present), SPEF. See all classes at once instead of one path at a time.
if {[info exists ::env(GSTA_SPEF)] && [file exists $::env(GSTA_SPEF)]} { read_spef $::env(GSTA_SPEF); puts "PARA SPEF" } else {
  source $::env(PLATFORM_DIR)/setRC.tcl; set_wire_rc -clock -layer M8; estimate_parasitics -placement; puts "PARA estimated" }
set_propagated_clock [get_clocks clk]
proc grp {n} {
  if {[regexp {^u/} $n]} { return "hb_input" }
  if {![regexp {/} $n]} { regexp {^([a-z_]+)} $n -> g; return "port $g" }
  regexp {^([A-Za-z_.]+)} $n -> g; return "register $g"
}
foreach {dly c} {max wc min bc} {
  set ps [find_timing_paths -path_delay $dly -corner $c -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]
  array unset N; array unset W; array unset S; array set N {}
  foreach p $ps {
    set e [get_full_name [get_property $p endpoint]]; set s [get_property $p slack]; set k [grp $e]
    if {![info exists N($k)]} { set N($k) 0; set W($k) $s; set S($k) "[get_full_name [get_property $p startpoint]] -> $e" }
    incr N($k); if {$s < $W($k)} { set W($k) $s; set S($k) "[get_full_name [get_property $p startpoint]] -> $e" }
  }
  puts "GSTA $dly $c violating endpoints total [llength $ps]"
  foreach k [lsort [array names N]] { puts "GSTA $dly $c | $k | $N($k) paths | worst [format %.1f $W($k)] | $S($k)" }
}
puts "==END=="
