puts "SL_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
proc ctr {cell} { global u; set i [odbinst [pn $cell]]; if {$i eq ""} { return "" }; set b [$i getBBox]; return [list [expr {([$b xMin] + [$b xMax]) / 2.0 / $u}] [expr {([$b yMin] + [$b yMax]) / 2.0 / $u}]] }
sta::redirect_file_begin /gds/slew6_raw.txt
report_check_types -max_slew -violators
sta::redirect_file_end
set fh [open /gds/slew6_raw.txt]; set V {}
while {[gets $fh ln] >= 0} { if {[regexp {^\s*(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\(VIOLATED\)} $ln -> pin lim sl sk]} { lappend V [list $pin $lim $sl $sk] } }
close $fh
puts "SL_N [llength $V]"
set out [open /gds/slew6.txt w]; array set NETI {}
foreach v $V {
  lassign $v pin lim sl sk
  set p [lindex [get_pins -quiet $pin] 0]; if {$p eq ""} { puts $out "V|$pin|$lim|$sl|$sk|?|?|?|0|?|0"; continue }
  set c [get_cells -of_objects $p]; set mac [expr {[get_property $c ref_name] eq "npu_array" ? 1 : 0}]
  set net [get_nets -quiet -of_objects $p]; set nn [expr {$net eq "" ? "?" : [pn $net]}]
  if {![info exists NETI($nn)]} {
    set dn "-"; set dr "-"; set nl 0; set xs {}; set ys {}
    if {$net ne ""} {
      foreach q [get_pins -quiet -of_objects $net] {
        set qc [get_cells -of_objects $q]
        if {[get_property $q direction] eq "output"} { set dn [pn $qc]; set dr [get_property $qc ref_name] } else { incr nl }
        set xy [ctr $qc]; if {$xy ne ""} { lappend xs [lindex $xy 0]; lappend ys [lindex $xy 1] }
      }
    }
    set span 0; if {[llength $xs] > 1} { set span [format %.0f [expr {[tcl::mathfunc::max {*}$xs] - [tcl::mathfunc::min {*}$xs] + [tcl::mathfunc::max {*}$ys] - [tcl::mathfunc::min {*}$ys]}]] }
    set NETI($nn) [list $dn $dr $nl $span]
  }
  lassign $NETI($nn) dn dr nl span
  puts $out "V|$pin|$lim|$sl|$sk|$nn|$dn|$dr|$nl|$span|$mac"
}
close $out
puts "SL_DONE [clock seconds]"
