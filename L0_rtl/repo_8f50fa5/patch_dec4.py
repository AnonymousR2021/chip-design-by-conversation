"""Decode step 4: adds a section to mk_loop.py so that the generated layer_loop.v includes the decode engine dec_core (sharing mem_sys) and 5 decode instructions.
Can be rerun (skipped if already patched). New instructions ([63:56] op, [55:48] arg8, [47:32] arg16, [31:0] val32):
  13 DARG  (idx=arg16, val32)          dec_core parameter A[idx] <= val32
  14 DCMD  (op=arg8)                   dec_core executes one command (1 VEC 2 GEMV 3 KVW 4 DATTN), waits for completion
  15 DARGP (idx=arg16, val32=ptab offset) A[idx] <= ptab[val32 + cfg_poff][31:0]   (per-layer parameter)
  16 DARGT (idx=arg16, val32)          A[idx] <= dtok + val32                     (parameters depending on the token position: t, length t+1)
  17 DTOK  (arg8=0 set / 1 add, val32) dtok <= val32 / dtok + val32
New host-bus targets: 17 decode vmem, 18 decode parameter table pmem, 19 cos, 20 sin, 21 activation table (h_data[7:0]); read port dv_raddr / dv_rdata (vmem, synchronous read).
mem_sys channels: 0 GEMM (unchanged), 1..6 dec_core. When the decode engine is idle these channels have no requests, so the existing prefill flow is cycle-identical.
The first dec_core version requires S = 2; when S != 2 it is not instantiated (decode instructions complete immediately)."""
s = open("mk_loop.py").read()
if "dec_core #(" in s:
    print("mk_loop.py: already patched, skipping")
    raise SystemExit
END = 'open("layer_loop.v", "w").write(s)'
assert s.count(END) == 1
add = r'''# ================= decode step 4: dec_core + decode instructions (added by patch_dec4.py) =================
rep("parameter PTD = 1024,", "parameter PTD = 1024, parameter DHG = 2, parameter DVD = 4096,")
rep("    input [15:0] o_raddr, output [C*16-1:0] o_rdata\n);",
    "    input [15:0] o_raddr, output [C*16-1:0] o_rdata,\n    input [15:0] dv_raddr, output [C*16-1:0] dv_rdata\n);")
rep("""    wire ms_rq_v, ms_rq_src, ms_rq_ready, ms_rs_v; wire [31:0] ms_rq_addr; wire [S*C*4-1:0] ms_rs_d;
    mem_sys #(.BW(S*C*4), .NCH(1), .LAT(LAT), .THR(THR), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH)) msys (
        .clk(clk), .rst(rst),
        .dw_we(gem_d_we), .dw_addr(gem_d_waddr), .dw_data(gem_d_wdata),
        .sw_we(gem_s_we), .sw_addr(gem_s_waddr), .sw_data(gem_s_wdata),
        .rq_v(ms_rq_v), .rq_src(ms_rq_src), .rq_addr(ms_rq_addr), .rq_ready(ms_rq_ready),
        .rs_v(ms_rs_v), .rs_d(ms_rs_d)
    );
""", """    // channel 0 = shared GEMM core, 1..6 = decode engine dec_core (GEMV weights / mult, K / K scale / V, read-modify-write for KV writes)
    wire ms_rq_v, ms_rq_src, ms_rq_ready, ms_rs_v; wire [31:0] ms_rq_addr; wire [S*C*4-1:0] ms_rs_d;
    wire [5:0] dc_rq_v, dc_rq_src; wire [6*32-1:0] dc_rq_addr;
    wire [6:0] all_rdy, all_rsv; wire [7*S*C*4-1:0] all_rsd;
    wire dc_dw_we; wire [31:0] dc_dw_addr; wire [S*C*4-1:0] dc_dw_data;
    assign ms_rq_ready = all_rdy[0];
    assign ms_rs_v = all_rsv[0];
    assign ms_rs_d = all_rsd[S*C*4-1:0];
    mem_sys #(.BW(S*C*4), .NCH(7), .LAT(LAT), .THR(THR), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH)) msys (
        .clk(clk), .rst(rst),
        .dw_we(gem_d_we | dc_dw_we), .dw_addr(dc_dw_we ? dc_dw_addr : gem_d_waddr), .dw_data(dc_dw_we ? dc_dw_data : gem_d_wdata),
        .sw_we(gem_s_we), .sw_addr(gem_s_waddr), .sw_data(gem_s_wdata),
        .rq_v({dc_rq_v, ms_rq_v}), .rq_src({dc_rq_src, ms_rq_src}), .rq_addr({dc_rq_addr, ms_rq_addr}), .rq_ready(all_rdy),
        .rs_v(all_rsv), .rs_d(all_rsd)
    );
""")
rep("    task start_copy(input [2:0] k);", """    // ---------------- decode engine dec_core ----------------
    localparam D_P1 = 24, D_W = 25;
    reg [15:0] dtok;                                  // current token position (set / incremented by the DTOK instruction, reset to 0, kept between programs)
    wire dc_busy, dc_done;
    wire dc_a_we = (dec_v && (iop == 8'd13 || iop == 8'd16)) || (state == D_P1);
    wire [31:0] dc_a_data = (state == D_P1) ? pt_rd[31:0] : (iop == 8'd16) ? ({16'd0, dtok} + insn[31:0]) : insn[31:0];
    wire dc_cmd_v = dec_v && (iop == 8'd14);
    generate if (S == 2) begin : G_DC
        dec_core #(.C(C), .S(S), .HG(DHG), .LAT(LAT), .THR(THR), .VD(DVD), .RNLUT(RNLUT), .EXT_MEM(1)) dc (
            .clk(clk), .rst(rst),
            .dw_we(1'b0), .dw_addr(32'd0), .dw_data({S*C*4{1'b0}}), .sw_we(1'b0), .sw_addr(32'd0), .sw_data({S*C*4{1'b0}}),
            .n_v(1'b0), .n_src(1'b0), .n_addr(32'd0), .n_ready(), .n_rs_v(),
            .hv_we(h_we && h_sel == 5'd17), .hv_waddr(ha), .hv_wdata(hd16), .hv_raddr(dv_raddr), .hv_rdata(dv_rdata),
            .pm_we(h_we && h_sel == 5'd18), .pm_waddr(ha), .pm_wdata(hd16),
            .cs_we(h_we && h_sel == 5'd19), .cs_waddr(ha), .cs_wdata(hd16),
            .sn_we(h_we && h_sel == 5'd20), .sn_waddr(ha), .sn_wdata(hd16),
            .lut_we(h_we && h_sel == 5'd21), .lut_waddr(ha[7:0]), .lut_wdata(h_data[7:0]),
            .hs_raddr(16'd0), .hs_rdata(),
            .a_we(dc_a_we), .a_idx(ridx[5:0]), .a_data(dc_a_data), .cmd_v(dc_cmd_v), .cmd_op(insn[50:48]),
            .busy(dc_busy), .done(dc_done),
            .x_rq_v(dc_rq_v), .x_rq_src(dc_rq_src), .x_rq_addr(dc_rq_addr), .x_rq_ready(all_rdy[6:1]),
            .x_rs_v(all_rsv[6:1]), .x_rs_d(all_rsd[7*S*C*4-1:S*C*4]),
            .x_dw_we(dc_dw_we), .x_dw_addr(dc_dw_addr), .x_dw_data(dc_dw_data));
    end else begin : G_NODC
        assign dc_rq_v = 6'd0; assign dc_rq_src = 6'd0; assign dc_rq_addr = {6*32{1'b0}};
        assign dc_dw_we = 1'b0; assign dc_dw_addr = 32'd0; assign dc_dw_data = {S*C*4{1'b0}};
        assign dc_busy = 1'b0; assign dc_done = 1'b1; assign dv_rdata = {C*16{1'b0}};
    end endgenerate

    task start_copy(input [2:0] k);""")
rep("            pl_dst <= 0; pl_cnt <= 0; pl_src <= 0; pl_off <= 0; pk <= 0; pc <= 0;\n",
    "            pl_dst <= 0; pl_cnt <= 0; pl_src <= 0; pl_off <= 0; pk <= 0; pc <= 0; dtok <= 0;\n")
rep("                        8'd7: begin busy <= 0; done <= 1; state <= Y_IDLE; end        // HALT\n",
    "                        8'd13, 8'd16: state <= F_F0;                                  // DARG / DARGT (write dec_core parameters)\n"
    "                        8'd14: state <= D_W;                                          // DCMD\n"
    "                        8'd15: state <= D_P1;                                         // DARGP\n"
    "                        8'd17: begin dtok <= insn[48] ? (dtok + insn[15:0]) : insn[15:0]; state <= F_F0; end   // DTOK\n"
    "                        8'd7: begin busy <= 0; done <= 1; state <= Y_IDLE; end        // HALT\n")
rep("                L_PD: state <= F_F0;\n",
    "                L_PD: state <= F_F0;\n"
    "                D_P1: state <= F_F0;\n"
    "                D_W: if (dc_done) state <= F_F0;\n")
'''
s = s.replace(END, add + END)
open("mk_loop.py", "w").write(s)
print("mk_loop.py: patched")
