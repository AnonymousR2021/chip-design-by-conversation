# 16x16x8 GEMM hard block (F2-c). Configured after ORFS designs/asap7/riscv32i (with SRAM macros); netlist is our own synthesis result (SYNTH_NETLIST_FILES).
export DESIGN_NAME     = gemm_top5
export DESIGN_NICKNAME = gemm16x16x8
export PLATFORM        = asap7
export VERILOG_FILES        = /gds/netlist.v
export SYNTH_NETLIST_FILES  = /gds/netlist.v
export SDC_FILE        = /gds/constraint.sdc
export ADDITIONAL_LEFS = /gds/sram/sram_128x512_m8.lef /gds/sram/sram_16x1024_m16.lef /gds/sram/sram_256x1024_m256.lef /gds/sram/sram_256x256_m256.lef /gds/sram/sram_384x1024_m384.lef /gds/sram/sram_4x1024_m4.lef /gds/sram/sram_5x1024_m5.lef 
export ADDITIONAL_LIBS = /gds/sram/sram_128x512_m8.lib /gds/sram/sram_16x1024_m16.lib /gds/sram/sram_256x1024_m256.lib /gds/sram/sram_256x256_m256.lib /gds/sram/sram_384x1024_m384.lib /gds/sram/sram_4x1024_m4.lib /gds/sram/sram_5x1024_m5.lib 
export CORE_UTILIZATION = 50
export PLACE_DENSITY    = 0.62
export TNS_END_PERCENT  = 100
export ROUTING_LAYER_ADJUSTMENT = 0.25
# SRAM macros have only LEF / LIB (no layout); they are allowed to be empty when merging GDS (the fakeram approach)
export GDS_ALLOW_EMPTY = sram_.*
# round 2: I/O pins spread out (in round 1 the pins were crowded and caused local congestion)
export PLACE_PINS_ARGS   = -min_distance 12 -min_distance_in_tracks
export GLOBAL_ROUTE_ARGS = -congestion_iterations 30 -congestion_report_iter_step 5 -verbose -allow_congestion
# round 3: gating-aware clock tree (branches through ICGs and branches without are balanced in stage count); other parameters are ORFS defaults
# round 4: tighter clock grouping of SRAM macros (at most 2 per group, diameter <= 50 um)
export CTS_ARGS = -sink_clustering_enable -repair_clock_nets -macro_clustering_size 2 -macro_clustering_max_diameter 50 -buf_list {BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R BUFx12f_ASAP7_75t_R} -dont_use_dummy_load
# round 6: P&R uses the TT corner (same corner as signoff; asap7 default BC = FF fast corner)
export CORNER = WC
# rounds 21 / 22: multi-corner repair (SS setup + FF hold), hold repair margin 30 ps
export HOLD_SLACK_MARGIN = 30
export CORNERS = wc bc
export WC_LIB_FILES = $(WC_NLDM_LIB_FILES) $(ADDITIONAL_LIBS)
export BC_LIB_FILES = $(BC_NLDM_LIB_FILES) $(filter-out %_SS_nldm_FAKE.lib,$(ADDITIONAL_LIBS)) $(subst _SS_nldm_FAKE,_FF_nldm_FAKE,$(filter %_SS_nldm_FAKE.lib,$(ADDITIONAL_LIBS)))
export MACRO_PLACEMENT_TCL = /gds/macro_place.tcl
# round 25: power grid adds M7 (pins are on M7); the power grid is already built in 4_cts.odb
export PDN_TCL = /gds/pdn25.tcl
