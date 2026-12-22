if {[catch {source /gds/gdiag.tcl} e]} { puts "TCHK_ERR gdiag.tcl: $e" }
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
proc wmin {a b} { if {$a eq "none"} { return $b }; if {$b eq "none"} { return $a }; return [expr {min($a, $b)}] }
proc tchk {tag} {
  set CO {}; foreach i [[ord::get_db_block] getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { regexp {K\\?\[(\d+)\\?\]} [$i getName] -> k; lappend CO [list $k [$i getName]] } }
  set CC {}; foreach c [lsort -integer -index 0 $CO] { lappend CC [get_cells [lindex $c 1]] }
  array set G {}; array set S2 {}; set ALLG {}
  foreach c [all_registers -cells] {
    if {[get_property $c ref_name] eq "npu_array"} continue
    set fn [get_full_name $c]; lappend ALLG $c
    if {[regexp {K\\?\[(\d+)\\?\]\.} $fn -> k]} { lappend G($k) $c; if {[regexp {\.u_s2/} $fn]} { lappend S2($k) $c } }
  }
  foreach c {wc bc} {
    puts "$tag $c int [wsc max $c -from [get_clocks clk] -to [get_clocks clk]] [wsc min $c -from [get_clocks clk] -to [get_clocks clk]]"
    puts "$tag $c g2g [wsc max $c -from $ALLG -to $ALLG] [wsc min $c -from $ALLG -to $ALLG]"
    set s none; set h none; set s2 none; set h2 none
    for {set k 0} {$k < [llength $CC]} {incr k} {
      set s [wmin $s [wsc max $c -from $S2($k) -to [lindex $CC $k]]]; set h [wmin $h [wsc min $c -from $S2($k) -to [lindex $CC $k]]]
      set s2 [wmin $s2 [wsc max $c -from [lindex $CC $k] -to $G($k)]]; set h2 [wmin $h2 [wsc min $c -from [lindex $CC $k] -to $G($k)]]
    }
    puts "$tag $c i2c $s $h"; puts "$tag $c c2o $s2 $h2"
  }
  # v4: glue duty-cycle distortion (per group): clock arrival of the falling-edge s3 (DFFLQN) - half a cycle - clock arrival of the rising-edge s2 (p_*) in the same group
  foreach c {wc bc} {
    set out {}
    for {set k 0} {$k < [llength $CC]} {incr k} {
      set pr ""; set nr ""
      foreach r $S2($k) { set rn [get_property $r ref_name]; set fn [get_full_name $r]
        if {$pr eq "" && [string match "DFFH*" $rn] && [regexp {/p_} $fn]} { set pr $r }
        if {$nr eq "" && [string match "DFFL*" $rn]} { set nr $r } }
      if {$pr eq "" || $nr eq ""} { lappend out "$k none"; continue }
      # v7: read the launch clock-pin arrival from the full clock report (gd_rep / gd_parse of gdiag.tcl; measured readable in 37116155)
      set ar ""; set af ""
      catch {
        lassign [gd_parse [gd_rep -path_delay max -corner $c -from $pr -format full_clock_expanded -digits 1]] - - le1 - la1
        lassign [gd_parse [gd_rep -path_delay max -corner $c -from $nr -format full_clock_expanded -digits 1]] - - le2 - la2
        if {"none" ni [list $le1 $la1 $le2 $la2]} { set ar [expr {$la1 - $le1}]; set af [expr {$la2 - $le2}] }
      }
      if {$ar eq "" || $af eq ""} { lappend out "$k none"; continue }
      lappend out "$k [format %.1f [expr {$af - $ar}]]"
    }
    puts "$tag $c dcd [join $out {;}]"
  }
  puts "${tag}_WORST"
  foreach c {wc bc} { catch {report_checks -path_delay [expr {$c eq "wc" ? "max" : "min"}] -corner $c -from [get_clocks clk] -to [get_clocks clk] -format full_clock_expanded -digits 1} }
  puts "${tag}_END"
}
