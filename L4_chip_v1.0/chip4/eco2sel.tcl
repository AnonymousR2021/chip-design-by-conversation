set HTSS 40; set HTFF 30; set SLEWT 300
puts "S2_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsl {dly c to} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -to $to -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
set out [open /gds/eco2_sel.txt w]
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
# slew: limit tightened to SLEWT, violation table written to a file
set_max_transition $SLEWT [current_design]
if {[catch {sta::redirect_file_begin /gds/eco2_slew.txt; report_check_types -max_slew -violators; sta::redirect_file_end} e]} { catch {sta::redirect_file_end}; puts "S2_ERR slew table: $e" }
set fh [open /gds/eco2_slew.txt]; set ns 0
while {[gets $fh ln] >= 0} {
  if {![regexp {^\s*(\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)} $ln -> pnm lim sl sk]} continue
  if {$sk >= 0} continue
  set p [lindex [get_pins -quiet $pnm] 0]; if {$p eq ""} { puts "S2_SKIP slew not found: $pnm"; continue }
  set net [get_nets -quiet -of_objects $p]; set d [drv $p]
  puts $out "S|$pnm|$sl|[get_property $p direction]|[expr {$net eq "" ? "-" : [pn $net]}]|[expr {$d eq "" ? "-" : [pn $d]}]|[expr {$d eq "" ? "-" : [get_property $d ref_name]}]"; incr ns
}
close $fh; close $out
puts "S2_SLEW $ns"
puts "S2_DONE [clock seconds]"
