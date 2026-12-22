source $::env(SCRIPTS_DIR)/load.tcl
load_design eco_in/5_1_grt_src.odb eco_in/5_1_grt_src.sdc
puts "HAVE_ROUTES [grt::have_routes]"
set blk [ord::get_db_block]; set die [$blk getDieArea]
# power-net statistics: stripes per net per layer (not vias); vias by lower/upper layer
proc pstat {tag} {
  global blk die
  foreach n {VDD VSS} {
    array unset L; array set L {}; array unset V; array set V {}; set full 0
    foreach sw [[$blk findNet $n] getSWires] { foreach w [$sw getWires] {
      if {[$w isVia]} {
        set k "?"
        catch { set v [$w getBlockVia]; if {$v ne "NULL" && $v ne ""} { set k "[[$v getBottomLayer] getName]-[[$v getTopLayer] getName]" } }
        if {$k eq "?"} { catch { set v [$w getTechVia]; if {$v ne "NULL" && $v ne ""} { set k "[[$v getBottomLayer] getName]-[[$v getTopLayer] getName]" } } }
        if {[info exists V($k)]} { incr V($k) } else { set V($k) 1 }
        continue }
      set l [[$w getTechLayer] getName]; if {[info exists L($l)]} { incr L($l) } else { set L($l) 1 }
      if {$l eq "M9" && [$w yMin] <= [$die yMin] && [$w yMax] >= [$die yMax]} { incr full }
    } }
    set pm9 0; foreach bp [[$blk findBTerm $n] getBPins] { foreach b [$bp getBoxes] { if {[[$b getTechLayer] getName] eq "M9"} { incr pm9 } } }
    puts "PSTAT $tag $n stripes [join [lmap k [lsort [array names L]] {format "%s:%d" $k $L($k)}] { }] | vias [join [lmap k [lsort [array names V]] {format "%s:%d" $k $V($k)}] { }] | M9 reaching top and bottom edges $full | pin M9 shapes $pm9"
  }
}
pstat PRE
# v13: the u_dl copies (u_dlc_*) that cp10 creates during placement are built after the floorplan's global_connect, so their power pins are not connected (DRY: PDN-0189).
#   Redefine the same power-connection rules as the tile and run global_connect once more (no change to positions / wiring, no effect on timing).
proc nsup {} {
  set n 0
  foreach i [[ord::get_db_block] getInsts] { foreach it [$i getITerms] {
    set t [[$it getMTerm] getSigType]; if {($t eq "POWER" || $t eq "GROUND") && [$it getNet] eq "NULL"} { incr n } } }
  return $n
}
set ns0 [nsup]
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDD$} -power
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDPE$}
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDCE$}
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSS$} -ground
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSSE$}
global_connect
puts "SUPPLY supply pins not connected to a power net: before $ns0, after [nsup]"
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
if {[catch {define_pdn_grid -name {ex} -existing} e]} { puts "PDNERR existing $e" }
if {[catch {define_pdn_grid -name {m9} -voltage_domains {CORE} -pins {M9}} e]} { puts "PDNERR m9grid $e" }
if {[catch {add_pdn_stripe -grid {m9} -layer {M9} -width {0.48} -spacing {0.096} -pitch {43.2} -offset {10.8} -extend_to_boundary} e]} { puts "PDNERR stripe $e" }
if {[catch {add_pdn_connect -grid {m9} -layers {M8 M9}} e]} { puts "PDNERR connect_m9 $e" }
if {[catch {add_pdn_connect -grid {ex} -layers {M8 M9}} e]} { puts "PDNWARN connect_ex (reported when the existing grid has no M9; not an error) $e" }
if {[catch {pdngen} e]} { puts "PDNERR pdngen $e" } else { puts "STEP pdngen" }
pstat POST
foreach n {VDD VSS} { if {[catch {check_power_grid -net $n} e]} { puts "PGCHECK_FAIL $n $e" } else { puts "PGCHECK_OK $n" } }
if {[info exists ::env(ECO_DRY)] && $::env(ECO_DRY) == 1} { puts "STEP dry"; exit 0 }
orfs_write_db $::env(RESULTS_DIR)/5_1_grt.odb
orfs_write_sdc $::env(RESULTS_DIR)/5_1_grt.sdc
puts "STEP written"
