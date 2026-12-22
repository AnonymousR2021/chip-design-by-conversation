set HTSS 40; set HTFF 80; set SUT 150; set SUTO 250
puts "S4_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsl {dly c to} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -to $to -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
proc wth {dly c th} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -through $th -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
proc rtxt {dly c args} { set t ""; if {[catch {sta::redirect_string_begin; report_checks -path_delay $dly -corner $c {*}$args -fields {fanout} -digits 1; set t [sta::redirect_string_end]}]} { catch {sta::redirect_string_end} }; return $t }
set out [open /gds/eco4_sel.txt w]
# 0) measured HB4 delay: the eco3_ HB4 inserted in round 3 (first 6); measure the delay of each HB4 stage on the paths through them
set hbs {}
foreach i [[ord::get_db_block] getInsts] {
  if {[[$i getMaster] getName] eq "HB4xp67_ASAP7_75t_R" && [string match *eco3_* [$i getName]]} { lappend hbs [string map {\\ ""} [$i getName]]; if {[llength $hbs] >= 6} break }
}
puts "S4_HBN [llength $hbs]"
foreach {dly c tag} {max wc HBSS min wc HBSSMIN min bc HBFF} {
  set sum 0.0; set n 0
  foreach h $hbs {
    set p [lindex [get_pins -quiet $h/Y] 0]; if {$p eq ""} continue
    foreach ln [split [rtxt $dly $c -through $p] "\n"] { if {[regexp {^\s+\d+\s+([-\d.]+)\s+[-\d.]+\s+[\^v]\s+\S+\s+\(HB4xp67} $ln -> dl]} { set sum [expr {$sum + $dl}]; incr n } }
  }
  if {$n > 0} { puts $out "M|$tag|[format %.1f [expr {$sum / $n}]]|$n"; puts "S4_HBD $tag [format %.1f [expr {$sum / $n}]] ps ($n stages)" } else { puts "S4_HBD $tag not measured" }
}
# 1) hold: collect endpoint names only first (path objects are freed at the next find_timing_paths)
set EP {}
foreach {c th} [list wc $HTSS bc $HTFF] {
  foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max $th] {
    set e [pn [get_property $p endpoint]]; if {[lsearch -exact $EP $e] < 0} { lappend EP $e }
  }
}
set nh 0
foreach e $EP {
  set p [lindex [get_pins -quiet $e] 0]; if {$p eq ""} { puts "S4_SKIP hold is not a pin: $e"; continue }
  set d [drv $p]; set dn [expr {$d eq "" ? "-" : [pn $d]}]; set dr [expr {$d eq "" ? "-" : [get_property $d ref_name]}]
  puts $out "H|$e|[wsl min wc $p]|[wsl min bc $p]|[wsl max wc $p]|$dn|$dr"; incr nh
}
puts "S4_HOLD $nh"
# 2) setup: endpoints < SUT, plus o_rdata endpoints < SUTO
set SE {}
foreach p [find_timing_paths -path_delay max -corner wc -group_path_count 100000 -endpoint_path_count 1 -slack_max $SUT] { lappend SE [pn [get_property $p endpoint]] }
foreach p [find_timing_paths -path_delay max -corner wc -group_path_count 100000 -endpoint_path_count 1 -slack_max $SUTO] { set e [pn [get_property $p endpoint]]; if {[string match o_rdata* $e] && [lsearch -exact $SE $e] < 0} { lappend SE $e } }
array set TH {}; set nu 0; set nx 0
foreach e $SE {
  set p [lindex [get_pins -quiet $e] 0]; if {$p eq ""} continue
  set su [wsl max wc $p]; set hb [wsl min bc $p]
  foreach ln [split [rtxt max wc -to $p] "\n"] {
    if {![regexp {^\s+\d+\s+[-\d.]+\s+[-\d.]+\s+[\^v]\s+(\S+)/(\S+)\s+\((\S+)\)} $ln -> inst pin ref]} continue
    if {$ref eq "HB4xp67_ASAP7_75t_R"} { puts $out "X|$inst|$e|$su|$hb"; incr nx; continue }
    if {![info exists TH($inst)]} {
      set op [lindex [get_pins -quiet $inst/$pin] 0]
      if {$op eq ""} { set TH($inst) "99999|99999" } else { set TH($inst) "[wth min bc $op]|[wth min wc $op]" }
    }
    puts $out "U|$inst|$ref|$e|$su|$TH($inst)"; incr nu
  }
}
close $out
puts "S4_SETUP endpoints [llength $SE] cell lines $nu HB4 lines $nx"
puts "S4_DONE [clock seconds]"
