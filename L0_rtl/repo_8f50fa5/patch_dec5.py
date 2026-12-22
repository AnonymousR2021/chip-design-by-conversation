"""Decode step 5: adds another section to mk_loop.py -- prefill's KV export (kv_prep -> decode KV-cache layout) connected into layer_loop.
  The export enable and addresses come from dec_core parameters A[32] / A24 / A25 / A26 (written by DARG / DARGP); the write port is merged with dec_core's KV write port into mem_sys's DRAM write port.
  With export off (after reset) the original prefill flow is cycle-identical. Can be rerun."""
s = open("mk_loop.py").read()
if "dc_kvx" in s:
    print("mk_loop.py: already patched (step 5), skipping")
    raise SystemExit
END = 'open("layer_loop.v", "w").write(s)'
assert s.count(END) == 1 and "dec_core #(" in s, "the step 4 changes are needed first"
add = r'''# ================= decode step 5: prefill KV export (added by patch_dec5.py) =================
rep("    attn_block #(", "    wire dc_kvx; wire [31:0] dc_kxk, dc_kxs, dc_kxv;         // KV export parameters (from dec_core)\n"
    "    wire at_kx_we; wire [31:0] at_kx_addr; wire [S*C*4-1:0] at_kx_data;\n    attn_block #(")
rep(".cfg_wbase1(32'd0), .cfg_wbase2(cfg_nb1 * cfg_ks1),",
    ".cfg_kvx(dc_kvx), .cfg_kxk(dc_kxk), .cfg_kxs(dc_kxs), .cfg_kxv(dc_kxv), .kx_we(at_kx_we), .kx_addr(at_kx_addr), .kx_data(at_kx_data),\n"
    "        .cfg_wbase1(32'd0), .cfg_wbase2(cfg_nb1 * cfg_ks1),")
rep(".dw_we(gem_d_we | dc_dw_we), .dw_addr(dc_dw_we ? dc_dw_addr : gem_d_waddr), .dw_data(dc_dw_we ? dc_dw_data : gem_d_wdata),",
    ".dw_we(gem_d_we | dc_dw_we | at_kx_we), .dw_addr(dc_dw_we ? dc_dw_addr : at_kx_we ? at_kx_addr : gem_d_waddr),\n"
    "        .dw_data(dc_dw_we ? dc_dw_data : at_kx_we ? at_kx_data : gem_d_wdata),")
rep(".x_dw_we(dc_dw_we), .x_dw_addr(dc_dw_addr), .x_dw_data(dc_dw_data));",
    ".x_dw_we(dc_dw_we), .x_dw_addr(dc_dw_addr), .x_dw_data(dc_dw_data),\n"
    "            .kvx_en(dc_kvx), .kvx_kb(dc_kxk), .kvx_ksb(dc_kxs), .kvx_vb(dc_kxv));")
rep("        assign dc_busy = 1'b0; assign dc_done = 1'b1; assign dv_rdata = {C*16{1'b0}};",
    "        assign dc_busy = 1'b0; assign dc_done = 1'b1; assign dv_rdata = {C*16{1'b0}};\n"
    "        assign dc_kvx = 1'b0; assign dc_kxk = 32'd0; assign dc_kxs = 32'd0; assign dc_kxv = 32'd0;")
'''
s = s.replace(END, add + END)
open("mk_loop.py", "w").write(s)
print("mk_loop.py: patched (step 5)")
