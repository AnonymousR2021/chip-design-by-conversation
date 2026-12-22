SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(PWD)/array_ov3.v $(PWD)/array_sk3.v $(PWD)/outfuse3.v $(PWD)/tile5.v $(PWD)/gemm_top5.v $(PWD)/mem_sys.v $(PWD)/rmsnorm.v $(PWD)/rowquant.v $(PWD)/vec_misc.v $(PWD)/softmax.v $(PWD)/attn_top.v $(PWD)/kv_prep.v $(PWD)/attn_block.v $(PWD)/nq_top.v $(PWD)/pj_top.v $(PWD)/mlp_top.v \
                  $(PWD)/ms_rd.v $(PWD)/vec_unit.v $(PWD)/gemv_g128.v $(PWD)/decode_attn.v $(PWD)/kv_wr.v $(PWD)/dec_core.v $(PWD)/layer_loop.v
COCOTB_TOPLEVEL = layer_loop
TOPLEVEL = layer_loop
COCOTB_TEST_MODULES = test_ld
MODULE = test_ld
COMPILE_ARGS += -Player_loop.R=4 -Player_loop.C=$(LD_C) -Player_loop.S=2 -Player_loop.LAT=$(LD_LAT) -Player_loop.THR=$(LD_THR) -Player_loop.NBUF=3 -Player_loop.DHG=$(LD_HG) -Player_loop.DDEPTH=262144 -Player_loop.SDEPTH=65536
SIM_BUILD = sim_build_ld
include $(shell cocotb-config --makefiles)/Makefile.sim
