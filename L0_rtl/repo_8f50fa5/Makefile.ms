SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(PWD)/mem_sys.v
COCOTB_TOPLEVEL = mem_sys
TOPLEVEL = mem_sys
COCOTB_TEST_MODULES = test_ms
MODULE = test_ms
COMPILE_ARGS += -Pmem_sys.NCH=$(MS_NCH) -Pmem_sys.LAT=$(MS_LAT) -Pmem_sys.THR=$(MS_THR) -Pmem_sys.SLAT=$(MS_SLAT)
SIM_BUILD = sim_build_ms
include $(shell cocotb-config --makefiles)/Makefile.sim
