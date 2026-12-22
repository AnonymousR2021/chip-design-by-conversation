source $::env(SCRIPTS_DIR)/load.tcl
load_design 4_cts.odb 4_cts.sdc
set blk [ord::get_db_block]
proc lay {tag} {
  global blk
  foreach n {VDD VSS} {
    set net [$blk findNet $n]; set L {}
    foreach sw [$net getSWires] { foreach w [$sw getWires] { if {[$w isVia]} continue; lappend L [[$w getTechLayer] getName] } }
    set c {}; foreach l [lsort -unique $L] { lappend c "$l x[llength [lsearch -all $L $l]]" }
    set P {}; foreach t [$net getBTerms] { foreach bp [$t getBPins] { foreach b [$bp getBoxes] { lappend P [[$b getTechLayer] getName] } } }
    set pc {}; foreach l [lsort -unique $P] { lappend pc "$l x[llength [lsearch -all $P $l]]" }
    puts "$tag $n power stripes: [join $c {, }] | pins: [join $pc {, }]"
  }
}
lay OLD
# remove the old power grid (stripes + pins), then rebuild with the new script
set nsw 0; set nbp 0
foreach n {VDD VSS} {
  set net [$blk findNet $n]
  foreach sw [$net getSWires] { odb::dbSWire_destroy $sw; incr nsw }
  foreach t [$net getBTerms] { foreach bp [$t getBPins] { odb::dbBPin_destroy $bp; incr nbp } }
}
puts "RIPPED swires $nsw bpins $nbp"
source /gds/pdn25.tcl
if {[catch {pdngen} e]} { puts "PDNGEN_FAIL $e"; exit 1 }
puts "PDNGEN_OK"
lay NEW
foreach n {VDD VSS} { if {[catch {check_power_grid -net $n} e]} { puts "PGCHECK_FAIL $n $e" } else { puts "PGCHECK_OK $n" } }
if {[catch {write_abstract_lef /gds/pdn25_test.lef} e]} { puts "LEF_FAIL $e" } else { puts "LEF_OK" }
write_db $::env(RESULTS_DIR)/4_cts_pdn25.odb
puts "STEP written"
