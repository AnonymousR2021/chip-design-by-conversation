# glue_exc.tcl -- timing exceptions of the glue (npu_chip v2, 12-10 plan A+, confirmed by user). Sourced in the post-floorplan hook POST_FLOORPLAN_TCL;
#   ORFS then writes 2_1_floorplan.sdc and the exceptions are carried in the SDC through placement / CTS / routing; signoff STA must source this file too.
#   1) core o_rdata -> K[k].u_loc/l_rd: multicycle setup 4 / hold 3. Basis: the readback protocol -- the host sets o_blk / o_raddr and holds them RDW = 192 cycles before reading;
#      the core's o_rdata changes only with the read address (farthest block round trip 119 cycles < 192), so the data in front of l_rd is stable for many cycles before it is used. (tbchip 36780588 PASS)
#   2) core busy / done -> K[k].u_loc/b1 / d1: false path (first stage of a two-stage synchronizer, treated as asynchronous; everything after b2 / d2 is single-cycle).
#   Prints "GLUEEXC multicycle N sync M" (for the gate: 8 cores x 256 = 2048, 8 x 2 = 16).
set L {}; set S {}
foreach c [all_registers -cells] {
  set n [get_full_name $c]
  if {[regexp {\.u_loc/l_rd} $n]} { lappend L $c } elseif {[regexp {\.u_loc/(b1|d1)\$} $n]} { lappend S $c }
}
if {[llength $L] > 0} {
  set_multicycle_path -setup 4 -to $L
  set_multicycle_path -hold 3 -to $L
}
if {[llength $S] > 0} { set_false_path -to $S }
puts "GLUEEXC multicycle [llength $L] sync [llength $S]"
