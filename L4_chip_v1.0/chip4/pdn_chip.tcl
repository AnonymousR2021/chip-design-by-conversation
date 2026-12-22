# chip power grid: M1 / M2 along rows (standard cells in the glue area and channels) + vertical M9 stripes (same x as the cores' M9 power pins), vias straight from M2 to M9. No M5 ~ M8.
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDD$} -power
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDPE$}
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDCE$}
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSS$} -ground
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSSE$}
global_connect
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
# M9 offset as in the 16-tile: pdngen's offset = (snapped) left edge of the core area to the center of the first stripe (VSS); computed from the leftmost center of the cores' VSS M9 pins
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
set core [$blk getCoreArea]; set P9P 43.2; set xv ""
foreach i [$blk getInsts] {
  if {[[$i getMaster] getName] ne "npu_array"} continue
  lassign [$i getLocation] lx ly
  foreach mp [[[$i getMaster] findMTerm VSS] getMPins] { foreach g [$mp getGeometry] {
    if {[[$g getTechLayer] getName] ne "M9"} continue
    set x [expr {$lx + ([$g xMin] + [$g xMax]) / 2.0}]; if {$xv eq "" || $x < $xv} { set xv $x } } }
  break
}
if {$xv eq ""} { puts "PDNCHIP the cores have no M9 power pins"; error "cores have no M9 power pins" }
set OFF9 [format %.3f [expr {fmod(($xv - [$core xMin]) / $u, $P9P)}]]
puts "PDNCHIP leftmost core VSS M9 pin center x = [expr {$xv / $u}] um, core-area left [expr {[$core xMin] / $u}] -> top-level M9 offset $OFF9 um"
define_pdn_grid -name {top} -voltage_domains {CORE} -pins {M9}
add_pdn_stripe -grid {top} -layer {M1} -width {0.018} -pitch {0.54} -offset {0} -followpins
add_pdn_stripe -grid {top} -layer {M2} -width {0.018} -pitch {0.54} -offset {0} -followpins
add_pdn_stripe -grid {top} -layer {M9} -width {0.48} -spacing {0.096} -pitch $P9P -offset $OFF9 -extend_to_boundary
add_pdn_connect -grid {top} -layers {M1 M2}
add_pdn_connect -grid {top} -layers {M2 M9}
