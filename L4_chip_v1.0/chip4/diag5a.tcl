puts "D5_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
puts "D5_SPEF ok"
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]
set d [$blk getDieArea]; set c [$blk getCoreArea]
puts [format "D5_AREA die %.1f x %.1f um  core %.1f x %.1f um" [expr {([$d xMax]-[$d xMin])/double($u)}] [expr {([$d yMax]-[$d yMin])/double($u)}] [expr {([$c xMax]-[$c xMin])/double($u)}] [expr {([$c yMax]-[$c yMin])/double($u)}]]
# full table of max_slew violations written to a file (grouped later in python); same method as gd_rep in gdiag.tcl (sta::redirect_file_*)
if {[catch {sta::redirect_file_begin /gds/diag5a_slew.txt; report_check_types -max_slew -violators; sta::redirect_file_end} e]} {
  catch {sta::redirect_file_end}; puts "D5_SLEW_ERR $e"
} else { puts "D5_SLEW_FILE /gds/diag5a_slew.txt" }
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsl {dly c to} {
  set w none
  foreach q [find_timing_paths -path_delay $dly -corner $c -to $to -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }
  return $w
}
# Note: path objects returned by find_timing_paths are freed at the next find_timing_paths (v1 hit Signal 11 here).
# So first copy the start/end (pin objects, not freed) and slack of every hold violation into plain lists, then query setup one by one.
set H {}
foreach c {wc bc} {
  foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 1000 -endpoint_path_count 1 -slack_max 0.0] {
    lappend H [list $c [get_property $p startpoint] [get_property $p endpoint] [format %.1f [get_property $p slack]]]
  }
}
puts "D5_NHOLD [llength $H]"
foreach h $H {
  lassign $h c sp ep hs
  puts "D5_HOLD $c [pn $sp] [pn $ep] hold $hs setup_wc [wsl max wc $ep] setup_bc [wsl max bc $ep] hold_wc [wsl min wc $ep] hold_bc [wsl min bc $ep]"
}
puts "D5_DONE [clock seconds]"
