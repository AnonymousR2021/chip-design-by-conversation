SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(PWD)/array_ov3.v $(PWD)/array_sk3.v $(PWD)/outfuse3.v $(PWD)/tile5.v $(PWD)/gemm_top5.v $(PWD)/mem_sys.v $(PWD)/rmsnorm.v $(PWD)/rowquant.v $(PWD)/vec_misc.v $(PWD)/softmax.v $(PWD)/attn_top.v $(PWD)/kv_prep.v $(PWD)/attn_block.v $(PWD)/nq_top.v $(PWD)/pj_top.v $(PWD)/mlp_top.v $(PWD)/layer_seq.v
COCOTB_TOPLEVEL = layer_seq
TOPLEVEL = layer_seq
COCOTB_TEST_MODULES = test_ls
MODULE = test_ls
COMPILE_ARGS += -Player_seq.R=$(LC_R) -Player_seq.C=$(LC_C) -Player_seq.S=$(LC_S) -Player_seq.LAT=$(LC_LAT) -Player_seq.THR=$(LC_THR) -Player_seq.NBUF=$(LC_NBUF)
SIM_BUILD = sim_build_ls
include $(shell cocotb-config --makefiles)/Makefile.sim
