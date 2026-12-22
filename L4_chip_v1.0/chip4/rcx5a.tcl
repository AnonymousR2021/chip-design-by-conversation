puts "RCX5A_START [clock seconds]"
proc nviol {dly c} {
  # violating endpoint count / TNS / worst (only the worst path per endpoint)
  set n 0; set tns 0.0; set w none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 200000 -endpoint_path_count 1 -slack_max 0.0] {
    set s [get_property $p slack]; incr n; set tns [expr {$tns + $s}]; if {$w eq "none" || $s < $w} { set w $s }
  }
  return [list $n [format %.1f $tns] $w]
}
if {![info exists ::env(RCX_RULES)] || ![file exists $::env(RCX_RULES)]} { puts "RCX5A_ERR no RCX_RULES"; exit 1 }
proc wsall {dly c} { set w none; foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1] { set w [get_property $p slack] }; return $w }
# worst slack before extraction (the estimated parasitics from open), to confirm RCX is really attached to timing (it should change after extraction)
puts "RCX5A_SANITY before [wsall max wc] [wsall min bc]"
set t0 [clock seconds]
# same as ORFS final_report.tcl: define process corners -> extract -> write spef -> read spef back (extraction by itself does not hand the parasitics to STA)
catch {define_process_corner -ext_model_index 0 X}
extract_parasitics -ext_model_file $::env(RCX_RULES)
puts "RCX5A_EXTRACT [expr {[clock seconds] - $t0}] s rules $::env(RCX_RULES)"
write_spef /gds/5_2_route_rcx.spef
read_spef /gds/5_2_route_rcx.spef
puts "RCX5A_SPEF /gds/5_2_route_rcx.spef ([expr {[file size /gds/5_2_route_rcx.spef] / 1000000}] MB, read back)"
puts "RCX5A_SANITY after [wsall max wc] [wsall min bc]"
source /gds/tchk.tcl
tchk RCXCHK
if {[catch {source /gds/gdiag.tcl; gdiag GDIAG} e]} { puts "GDIAG_ERR top level: $e" }
foreach c {wc bc} {
  lassign [nviol max $c] n t w; puts "RCX5A_VIOL $c setup $n $t $w"
  lassign [nviol min $c] n t w; puts "RCX5A_VIOL $c hold $n $t $w"
}
foreach k {max_slew max_capacitance max_fanout} {
  if {[catch {set v [sta::${k}_violation_count]} e]} { set v "none" }
  puts "RCX5A_DRV $k $v"
}
foreach c {wc bc} {
  puts "RCX5A_PWRC $c"
  if {[catch {report_power -corner $c} e]} { puts "RCX5A_PWR $c not measured: $e" }
}
puts "RCX5A_PWRC end"
catch {report_design_area}
puts "RCX5A_DONE [clock seconds]"
