puts "E6_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsall {dly c} { set w none; foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $p slack]] }; return $w }
proc nv {dly c} { return [llength [find_timing_paths -path_delay $dly -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max 0.0]] }
proc sc {} { if {[catch {set v [sta::max_slew_violation_count]}]} { set v "?" }; return $v }
puts "E6_RCX setup_wc [wsall max wc] hold_wc [wsall min wc] hold_bc [wsall min bc] nhold_wc [nv min wc] nhold_bc [nv min bc] slew [sc]"

# ---- B) tools ----
catch {puts "E6_VER [ord::openroad_version]"}
catch {puts "E6_VER [ord::openroad_git_describe]"}
foreach cmd {insert_buffer repair_design repair_timing remove_buffers detailed_placement check_placement global_route detailed_route
             estimate_parasitics set_dont_touch place_inst set_placement_padding rsz::insert_buffer_cmd rsz::repair_net_cmd} {
  puts "E6_CMD $cmd [expr {[llength [info commands $cmd]] ? "yes" : "no"}]"
}
puts "E6_RSZ [lsort [info commands rsz::*]]"
foreach cmd {repair_timing repair_design insert_buffer global_route detailed_route detailed_placement} {
  puts "E6_HELP_BEGIN $cmd"; catch {help $cmd}; puts "E6_HELP_END"
}
set db [ord::get_db]
foreach lib [$db getLibs] {
  foreach m [$lib getMasters] {
    set n [$m getName]
    if {[regexp {^(HB[0-9]|BUFx|DLY|DLL)} $n]} { puts "E6_CELL $n [expr {[$m getWidth]/1000.0}] [expr {[$m getHeight]/1000.0}]" }
  }
}

# ---- crowding: 20 um bins, standard-cell area per bin (macros = cluster abstracts, recorded separately) ----
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]; set BIN [expr {20 * $u}]
set MAC {}; set nstd 0; set nspecial 0; array set PS {}; array set MT {}; set SAMP {}
foreach i [$blk getInsts] {
  set m [$i getMaster]
  if {![info exists MT($m)]} { set MT($m) [list [$m getType] [$m getName]] }
  lassign $MT($m) ty mname
  set bb [$i getBBox]; set x0 [$bb xMin]; set y0 [$bb yMin]; set x1 [$bb xMax]; set y1 [$bb yMax]
  if {$ty eq "BLOCK"} { lappend MAC [list [$i getName] $x0 $y0 $x1 $y1]; continue }
  incr nstd
  set st [$i getPlacementStatus]; if {[info exists PS($st)]} { incr PS($st) } else { set PS($st) 1 }
  if {[regexp {TAP|FILL|DECAP} $mname]} { incr nspecial }
  set k "[expr {(($x0 + $x1) / 2) / $BIN}],[expr {(($y0 + $y1) / 2) / $BIN}]"
  set a [expr {($x1 - $x0) * ($y1 - $y0)}]
  if {[info exists A($k)]} { incr A($k) $a } else { set A($k) $a }
  if {[llength $SAMP] < 6 && ([string match *place141155* [$i getName]] || [string match *s2_bc*9*DFF_N* [$i getName]])} { lappend SAMP [$i getName] }
}
puts "E6_INSTS std $nstd tap/fill/decap $nspecial macros [llength $MAC]"
foreach st [array names PS] { puts "E6_PLACESTATUS $st $PS($st)" }
foreach s $SAMP { puts "E6_NAMESAMPLE {$s}" }
foreach mc $MAC { lassign $mc n x0 y0 x1 y1; puts [format "E6_MACRO %s %.0f %.0f %.0f %.0f" $n [expr {$x0/double($u)}] [expr {$y0/double($u)}] [expr {$x1/double($u)}] [expr {$y1/double($u)}]] }
# bins covered by a macro (bin center inside a macro) are marked blocked
array set BLK {}
foreach mc $MAC {
  lassign $mc n x0 y0 x1 y1
  for {set ix [expr {$x0 / $BIN}]} {$ix <= $x1 / $BIN} {incr ix} {
    for {set iy [expr {$y0 / $BIN}]} {$iy <= $y1 / $BIN} {incr iy} {
      set cx [expr {$ix * $BIN + $BIN / 2}]; set cy [expr {$iy * $BIN + $BIN / 2}]
      if {$cx >= $x0 && $cx <= $x1 && $cy >= $y0 && $cy <= $y1} { set BLK($ix,$iy) 1 }
    }
  }
}
set da [$blk getDieArea]; set NX [expr {[$da xMax] / $BIN}]; set NY [expr {[$da yMax] / $BIN}]
set B2 [expr {double($BIN) * $BIN}]; array set HIST {}; set nb 0; set tot 0
for {set ix 0} {$ix <= $NX} {incr ix} {
  for {set iy 0} {$iy <= $NY} {incr iy} {
    if {[info exists BLK($ix,$iy)]} continue
    incr nb; set a [expr {[info exists A($ix,$iy)] ? $A($ix,$iy) : 0}]; set tot [expr {$tot + $a}]
    set f [expr {$a / $B2}]
    set h [expr {$f >= 0.95 ? "ge95" : ($f >= 0.85 ? "85_95" : ($f >= 0.70 ? "70_85" : ($f > 0.0 ? "lt70" : "empty")))}]
    if {[info exists HIST($h)]} { incr HIST($h) } else { set HIST($h) 1 }
  }
}
puts [format "E6_DENS bins %d (excluding macros) average standard-cell occupancy %.3f" $nb [expr {$tot / ($nb * $B2)}]]
foreach h {ge95 85_95 70_85 lt70 empty} { puts "E6_DHIST $h [expr {[info exists HIST($h)] ? $HIST($h) : 0}]" }
proc util3 {x y} {
  # average occupancy of the 3x3 bins (60 um square, excluding macro bins) centered on the bin containing (x,y)
  global A BLK BIN B2
  set cx [expr {$x / $BIN}]; set cy [expr {$y / $BIN}]; set s 0.0; set n 0
  for {set i -1} {$i <= 1} {incr i} { for {set j -1} {$j <= 1} {incr j} {
    set k "[expr {$cx + $i}],[expr {$cy + $j}]"
    if {[info exists BLK($k)]} continue
    incr n; if {[info exists A($k)]} { set s [expr {$s + $A($k) / $B2}] }
  } }
  return [expr {$n ? [format %.2f [expr {$s / $n}]] : "macro"}]
}
proc findit {pn} {
  set b [ord::get_db_block]
  foreach cand [list $pn [string map [list {[} {\[} {]} {\]}] $pn]] {
    set it [$b findITerm $cand]; if {$it ne "" && $it ne "NULL"} { return $it }
  }
  return ""
}
proc ctr {bb} { return [list [expr {([$bb xMin] + [$bb xMax]) / 2}] [expr {([$bb yMin] + [$bb yMax]) / 2}]] }
proc wlen {net} {
  # half perimeter of the net bounding box (um), using the centers of the cells at each end; dbWire::getLength returns a pointer in Tcl (v1 crashed here), so it is not used
  global u
  set x0 ""; foreach t [$net getITerms] { lassign [ctr [[$t getInst] getBBox]] x y
    if {$x0 eq ""} { set x0 $x; set x1 $x; set y0 $y; set y1 $y } else { if {$x < $x0} {set x0 $x}; if {$x > $x1} {set x1 $x}; if {$y < $y0} {set y0 $y}; if {$y > $y1} {set y1 $y} } }
  if {$x0 eq ""} { return 0 }
  return [format %.1f [expr {(($x1 - $x0) + ($y1 - $y0)) / double($u)}]]
}

# ---- C) slew violations one by one ----
if {[catch {
set fh [open /gds/diag5a_slew.txt]; set miss 0; set ns 0
while {[gets $fh ln] >= 0} {
  if {![regexp {^\s*(\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)} $ln -> p lim sl sk]} continue
  if {$sk >= 0} continue
  incr ns
  set it [findit $p]
  if {$it eq ""} { incr miss; if {$miss <= 3} { puts "E6_MISS {$p}" }; continue }
  set net [$it getNet]; lassign [ctr [[$it getInst] getBBox]] sx sy
  set drv "?"; set dx $sx; set dy $sy; set fo 0
  foreach t [$net getITerms] {
    if {[$t isOutputSignal]} { set drv [[[$t getInst] getMaster] getName]; lassign [ctr [[$t getInst] getBBox]] dx dy } elseif {[$t isInputSignal]} { incr fo }
  }
  incr fo [llength [$net getBTerms]]
  set dist [expr {(abs($sx - $dx) + abs($sy - $dy)) / double($u)}]
  set slk "?"; if {![catch {set pp [lindex [get_pins -quiet $p] 0]}] && $pp ne ""} { catch {set slk [format %.1f [get_property $pp slack_max]]} }
  puts "E6_SLEW|$p|$lim|$sl|$sk|$drv|$fo|[format %.1f $dist]|[wlen $net]|[$net getSigType]|[util3 $sx $sy]|$slk|[$net getName]"
}
close $fh
puts "E6_SLEWN $ns miss $miss"
} e]} { puts "E6_ERR C: $e" }

# ---- D) hold violations ----
if {[catch {
set H {}
foreach c {wc bc} {
  foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 1000 -endpoint_path_count 1 -slack_max 0.0] {
    lappend H [list $c [get_property $p startpoint] [get_property $p endpoint] [format %.1f [get_property $p slack]]]
  }
}
foreach h $H {
  lassign $h c sp ep hs
  set fo "?"; set sinks {}
  if {![catch {set n [get_nets -quiet -of_objects $sp]}] && $n ne ""} {
    set ps [get_pins -quiet -of_objects $n]; set fo [expr {[llength $ps] - 1}]
    foreach q $ps { if {[pn $q] ne [pn $sp] && [llength $sinks] < 3} { lappend sinks [pn $q] } }
  }
  set si [findit [pn $sp]]; set ei [findit [pn $ep]]; set wl "?"; set d "?"; set ue "?"
  if {$si ne "" && $ei ne ""} {
    lassign [ctr [[$si getInst] getBBox]] ax ay
    if {[catch {lassign [ctr [$ei getBBox]] bx by}]} { lassign [ctr [[$ei getInst] getBBox]] bx by }
    set d [format %.1f [expr {(abs($ax - $bx) + abs($ay - $by)) / double($u)}]]; set wl [wlen [$si getNet]]; set ue [util3 $bx $by]
  }
  puts "E6_HOLD|$c|[pn $sp]|[pn $ep]|$hs|$fo|[join $sinks ,]|$d|$wl|$ue"
}
foreach c {wc bc} {
  set first ""; foreach h $H { if {[lindex $h 0] eq $c && $first eq ""} { set first [lindex $h 2] } }
  if {$first eq ""} continue
  puts "E6_PATH_BEGIN hold $c"
  catch {report_checks -path_delay min -corner $c -to $first -format full_clock_expanded -fields {slew cap fanout input_pins} -digits 1}
  puts "E6_PATH_END"
}
} e]} { puts "E6_ERR D: $e" }
# ---- E) worst setup path (+18.1) ----
puts "E6_PATH_BEGIN setup wc"
catch {report_checks -path_delay max -corner wc -group_path_count 1 -format full_clock_expanded -fields {slew cap fanout input_pins} -digits 1}
puts "E6_PATH_END"

# ---- F) switch to estimated parasitics (done last: it replaces the SPEF parasitics) ----
# after CTS (estimated) there are 0 slew violations, under RCX 1114 -> repair_design cannot see them under the estimate.
# tighten the limit step by step (set_max_transition), count violations under the estimate, and write the violation table to a file; python checks how many of the 1114 RCX pins are covered
# -> decides how large repair_design -slew_margin must be (margin = 1 - T / 320).
if {[catch {
  estimate_parasitics -placement
  puts "E6_EST setup_wc [wsall max wc] hold_wc [wsall min wc] hold_bc [wsall min bc] nhold_wc [nv min wc] nhold_bc [nv min bc] slew [sc]"
  foreach T {320 280 240 200 160} {
    set_max_transition $T [current_design]
    set f /gds/ecochk_est_$T.txt
    if {[catch {sta::redirect_file_begin $f; report_check_types -max_slew -violators; sta::redirect_file_end} e2]} { catch {sta::redirect_file_end}; puts "E6_ESTT_ERR $T $e2" }
    puts "E6_ESTT $T [sc] $f"
  }
} e]} { puts "E6_EST_ERR $e" }
puts "E6_DONE [clock seconds]"
