# chip: 8 16-tile cores (abstracts) + top-level glue. Multi-corner SS + FF.
export DESIGN_NAME     = npu_chip
export DESIGN_NICKNAME = npu_chip
export PLATFORM        = asap7
export VERILOG_FILES   = /gds/npu_chip.v
export SDC_FILE        = /gds/constraint.sdc
# v2 (12-10): glue timing exceptions (readback multicycle / synchronizer false paths), added after floorplan and carried forward in 2_1_floorplan.sdc
export POST_FLOORPLAN_TCL = /gds/glue_exc.tcl
export ADDITIONAL_LEFS = /gds/macro/npu_array.lef
export ADDITIONAL_LIBS = /gds/macro/npu_array_ss.lib
export CORNER  = WC
export CORNERS = wc bc
export WC_LIB_FILES = $(WC_NLDM_LIB_FILES) /gds/macro/npu_array_ss.lib
export BC_LIB_FILES = $(BC_NLDM_LIB_FILES) /gds/macro/npu_array_ff.lib
export DIE_AREA  = 0 0 15577.920 8035.200
export CORE_AREA = 2.16 2.16 15575.76 8033.04
export MACRO_PLACEMENT_TCL = /gds/macro_place.tcl
export IO_CONSTRAINTS = /gds/io_pins.tcl
export PDN_TCL = /gds/pdn_chip.tcl
export MAX_ROUTING_LAYER = M9
export PLACE_DENSITY   = 0.50
export TNS_END_PERCENT = 100
export ROUTING_LAYER_ADJUSTMENT = 0.25
export GDS_ALLOW_EMPTY = npu_array
export LEC_CHECK = 0
export SKIP_GATE_CLONING = 1
export POST_PDN_TCL = /gds/chip_stitch.tcl
