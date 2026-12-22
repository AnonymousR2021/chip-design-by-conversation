"""Generates layer_loop.v (M2) from layer_seq.v (M1): hardware loops + multiple layers.
New instructions: 8 ADDREG(idx=arg16, val32: register += val32) | 9 LOOP(count=val32) | 10 ENDLOOP | 11 LDREG(idx=arg16, val32=parameter table address: register <= ptab[val32+poff][31:0])
          | 12 LDPAR(dst=arg8, count=arg16, val32={dst_off[31:16], src[15:0]}: ptab[src+poff+k] -> private table[dst_off+k], 0 nq.g 1 nq.b 2 mlp.g 3 mlp.b 4 attn V static mult)
COPY with hh=0xFFFF means use the innermost loop index; new copy type 6: MLP output (omem) -> next layer's nq.x and pj residual.
New config registers: cfg_woff_nq(47) cfg_moff_nq(48) cfg_poff(49). Parameter table ptab: written by the host with h_sel=16.
Loops nest at most 2 deep, loop count >= 1."""
s = open("layer_seq.v").read()
assert "layer_loop" not in s
exec(open("lseq_regs.py").read())
REGS0 = list(REGS)
NEW = [("cfg_woff_nq", 32), ("cfg_moff_nq", 16), ("cfg_poff", 16)]
NEW_SEQ = [("cfg_fbn", 16), ("cfg_ks_fb", 16), ("cfg_vm", 16)]   # R3: 50 / 51, R3b: 52 (already declared in layer_seq.v, only read/write added here)
ALL = REGS0 + NEW + NEW_SEQ


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)


rep("module layer_seq #(", "module layer_loop #(")
rep("parameter QSD = 4096, parameter MAXNB = 256,", "parameter QSD = 4096, parameter MAXNB = 256, parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter PTD = 1024,")
rep(".NBUF(NBUF), .MAXNB(MAXNB)) gem (", ".NBUF(NBUF), .MAXNB(MAXNB), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH)) gem (")
rep(".NCH(1), .LAT(LAT), .THR(THR)) msys (", ".NCH(1), .LAT(LAT), .THR(THR), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH)) msys (")

# ---- front end: new registers + unified register write (SETREG / ADDREG / LDREG)
i0 = s.index("    wire dec_v = (state == 5'd19);")
i1 = s.index("    wire [15:0] M16 = cfg_mb * R;")
decl = "\n".join(f"    reg {'[%d:0] ' % (w - 1)}{n};" for n, w in NEW)
rstreg = " ".join(f"{n} <= 0;" for n, _ in ALL)
rcase = "\n".join(
    f"            16'd{k}: rcur = {{{{{32 - w}{{1'b0}}}}, {n}}};" if w < 32 else f"            16'd{k}: rcur = {n};"
    for k, (n, w) in enumerate(ALL))
wcase = "\n".join(f"                16'd{k}: {n} <= wr_val[{w - 1}:0];" for k, (n, w) in enumerate(ALL))
front2 = f'''    // ---------------- M2: loops / parameter table / register writes ----------------
{decl}
    localparam L_R1 = 20, L_PL = 22, L_PD = 23;
    wire dec_v = (state == 5'd19);   // F_DEC
    wire [7:0] iop = insn[63:56];
    reg [1:0] lp_depth;
    reg [31:0] lp_cnt0, lp_cnt1;
    reg [15:0] lp_idx0, lp_idx1, lp_st0, lp_st1;
    // parameter table (written by the host with h_sel=16), synchronous read
    reg [C*16-1:0] ptab [0:PTD-1];
    reg [C*16-1:0] pt_rd;
    reg [2:0] pl_dst; reg [15:0] pl_cnt, pl_src, pl_off, pk;
    reg pw_en; reg [15:0] pw_addr;
    wire [15:0] pt_ra = (state == L_PL) ? (pl_src + cfg_poff + pk) : (insn[15:0] + cfg_poff);
    always @(posedge clk) begin
        if (h_we && h_sel == 5'd16) ptab[h_addr[9:0]] <= h_data[C*16-1:0];
        pt_rd <= ptab[pt_ra[9:0]];
        pw_en <= !rst && (state == L_PL);
        pw_addr <= pl_off + pk;
    end
    wire [15:0] ridx = insn[47:32];
    reg [31:0] rcur;
    always @* begin
        case (ridx)
{rcase}
            default: rcur = 32'd0;
        endcase
    end
    wire wr_en = (dec_v && (iop == 8'd1 || iop == 8'd8)) || (state == L_R1 && iop == 8'd11);
    wire [31:0] wr_val = (dec_v && iop == 8'd8) ? (rcur + insn[31:0]) : (state == L_R1) ? pt_rd[31:0] : insn[31:0];
    always @(posedge clk) begin
        if (rst) begin {rstreg} end
        else if (wr_en) begin
            case (ridx)
{wcase}
                default: ;
            endcase
        end
    end
'''
s = s[:i0] + front2 + s[i1:]

# ---- copy type 6
rep("wire [15:0] lim_cb = (kind == 3'd5) ? cfg_db : cfg_dh;", "wire [15:0] lim_cb = (kind == 3'd5 || kind == 3'd6) ? cfg_db : cfg_dh;")

# ---- nq area offset
rep("(own == 3'd3) ? cfg_woff_ml : 32'd0;", "(own == 3'd3) ? cfg_woff_ml : cfg_woff_nq;")
rep("(own == 3'd3) ? cfg_moff_ml : 16'd0;", "(own == 3'd3) ? cfg_moff_ml : cfg_moff_nq;")

# ---- port sharing: parameter table loading / layer output feedback
rep("    nq_top #(", "    wire nx_we = cp_we && (kind_q == 3'd6);\n"
    "    wire pw0 = pw_en && pl_dst == 3'd0, pw1 = pw_en && pl_dst == 3'd1, pw2 = pw_en && pl_dst == 3'd2, pw3 = pw_en && pl_dst == 3'd3, pw4 = pw_en && pl_dst == 3'd4;\n"
    "    nq_top #(")
rep(".x_we(h_we && h_sel == 5'd0), .x_waddr(ha), .x_wdata(hd16),",
    ".x_we((h_we && h_sel == 5'd0) || nx_we), .x_waddr(nx_we ? mlx_a32[15:0] : ha), .x_wdata(nx_we ? cp_data : hd16),")
rep(".g_we(h_we && h_sel == 5'd1), .g_waddr(ha), .g_wdata(hd16),",
    ".g_we((h_we && h_sel == 5'd1) || pw0), .g_waddr(pw0 ? pw_addr : ha), .g_wdata(pw0 ? pt_rd : hd16),")
rep(".b_we(h_we && h_sel == 5'd2), .b_waddr(ha), .b_wdata(hd16),",
    ".b_we((h_we && h_sel == 5'd2) || pw1), .b_waddr(pw1 ? pw_addr : ha), .b_wdata(pw1 ? pt_rd : hd16),")
rep(".ri_we(h_we && h_sel == 5'd13), .ri_waddr(ha), .ri_wdata(hd16),",
    ".ri_we((h_we && h_sel == 5'd13) || nx_we), .ri_waddr(nx_we ? mlx_a32[15:0] : ha), .ri_wdata(nx_we ? cp_data : hd16),")
rep(".g_we(h_we && h_sel == 5'd14), .g_waddr(ha), .g_wdata(hd16),",
    ".g_we((h_we && h_sel == 5'd14) || pw2), .g_waddr(pw2 ? pw_addr : ha), .g_wdata(pw2 ? pt_rd : hd16),")
rep(".b_we(h_we && h_sel == 5'd15), .b_waddr(ha), .b_wdata(hd16),",
    ".b_we((h_we && h_sel == 5'd15) || pw3), .b_waddr(pw3 ? pw_addr : ha), .b_wdata(pw3 ? pt_rd : hd16),")

# ---- fetch / decode: new instructions
rep("ch <= 0; cb <= 0; cm <= 0; cr <= 0; cj <= 0; nq_start <= 0; at_start <= 0; pj_start <= 0; ml_start <= 0;\n        end else begin",
    "ch <= 0; cb <= 0; cm <= 0; cr <= 0; cj <= 0; nq_start <= 0; at_start <= 0; pj_start <= 0; ml_start <= 0;\n"
    "            lp_depth <= 0; lp_cnt0 <= 0; lp_cnt1 <= 0; lp_idx0 <= 0; lp_idx1 <= 0; lp_st0 <= 0; lp_st1 <= 0;\n"
    "            pl_dst <= 0; pl_cnt <= 0; pl_src <= 0; pl_off <= 0; pk <= 0; pc <= 0;\n        end else begin")
rep("busy <= 1; done <= 0; jb <= 0; hh <= 0; pc <= 0; state <= F_F0; end", "busy <= 1; done <= 0; jb <= 0; hh <= 0; pc <= 0; lp_depth <= 0; state <= F_F0; end")
rep("8'd0, 8'd1: state <= F_F0;                                   // NOP / SETREG", "8'd0, 8'd1, 8'd8: state <= F_F0;                             // NOP / SETREG / ADDREG")
rep("8'd3: begin hh <= insn[47:32]; start_copy(insn[50:48]); end   // COPY",
    "8'd3: begin hh <= (insn[47:32] == 16'hFFFF) ? ((lp_depth == 2'd2) ? lp_idx1 : lp_idx0) : insn[47:32]; start_copy(insn[50:48]); end   // COPY")
rep("                        8'd6: state <= Y_MS;                                          // RUN_MLP\n",
    "                        8'd6: state <= Y_MS;                                          // RUN_MLP\n"
    "                        8'd9: begin                                                   // LOOP\n"
    "                            if (lp_depth == 2'd0) begin lp_st0 <= pc + 16'd1; lp_cnt0 <= insn[31:0]; lp_idx0 <= 0; lp_depth <= 2'd1; end\n"
    "                            else begin lp_st1 <= pc + 16'd1; lp_cnt1 <= insn[31:0]; lp_idx1 <= 0; lp_depth <= 2'd2; end\n"
    "                            state <= F_F0;\n"
    "                        end\n"
    "                        8'd10: begin                                                  // ENDLOOP\n"
    "                            if (lp_depth == 2'd2) begin\n"
    "                                if ({16'd0, lp_idx1} + 32'd1 < lp_cnt1) begin lp_idx1 <= lp_idx1 + 16'd1; pc <= lp_st1; end\n"
    "                                else lp_depth <= 2'd1;\n"
    "                            end else if (lp_depth == 2'd1) begin\n"
    "                                if ({16'd0, lp_idx0} + 32'd1 < lp_cnt0) begin lp_idx0 <= lp_idx0 + 16'd1; pc <= lp_st0; end\n"
    "                                else lp_depth <= 2'd0;\n"
    "                            end\n"
    "                            state <= F_F0;\n"
    "                        end\n"
    "                        8'd11: state <= L_R1;                                         // LDREG\n"
    "                        8'd12: begin pl_dst <= insn[50:48]; pl_cnt <= insn[47:32]; pl_src <= insn[15:0]; pl_off <= insn[31:16]; pk <= 0; state <= L_PL; end // LDPAR\n")
rep("                Y_NS: begin own <= 3'd0;",
    "                L_R1: state <= F_F0;\n"
    "                L_PL: begin pk <= pk + 16'd1; if (pk == pl_cnt - 16'd1) state <= L_PD; end\n"
    "                L_PD: state <= F_F0;\n"
    "                Y_NS: begin own <= 3'd0;")
# ---- LDPAR dst=4 (V static mult): in the idle state go straight to the shared core's mult write port, address = current layer's attn area offset + relative address
rep("(own == 3'd3) ? ml_gm_m_we : (h_we && h_sel == 5'd5);", "(own == 3'd3) ? ml_gm_m_we : ((h_we && h_sel == 5'd5) || pw4);")
rep("(own == 3'd3) ? ml_gm_m_waddr : ha) + (own == 3'd4 ? 16'd0 : moff);", "(own == 3'd3) ? ml_gm_m_waddr : (pw4 ? (pw_addr + cfg_moff_at) : ha)) + (own == 3'd4 ? 16'd0 : moff);")
rep("(own == 3'd3) ? ml_gm_m_wdata : hd16;", "(own == 3'd3) ? ml_gm_m_wdata : (pw4 ? pt_rd : hd16);")
# ================= decode step 4: dec_core + decode instructions (added by patch_dec4.py) =================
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
            .lut_we(h_we && h_sel == 5'd21), .lut_waddr(ha[7:0]), .lut_wdata(h_data[15:0]),   // N1b-2: 16-bit table entries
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
# ================= decode step 5: prefill KV export (added by patch_dec5.py) =================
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

# ---- whole-chip T1a: adds parameter EXT_DRAM (default 0 = unchanged, internal DRAM model; all tests use it) and external DRAM ports xd_*.
#      The whole-chip top (T1c's npu_top) uses EXT_DRAM=1: DRAM is off chip; read requests / responses / writes go through the xd_* ports.
rep("parameter DHG = 2, parameter DVD = 4096,", "parameter DHG = 2, parameter DVD = 4096, parameter EXT_DRAM = 0,")
rep("""    input [15:0] dv_raddr, output [C*16-1:0] dv_rdata
);""", """    input [15:0] dv_raddr, output [C*16-1:0] dv_rdata,
    // external DRAM ports (used when EXT_DRAM=1, see mem_sys); when EXT_DRAM=0 outputs are 0 and inputs unused
    output xd_req_v, output [31:0] xd_req_addr, output [3:0] xd_req_tag, input xd_req_ready,
    input xd_resp_v, input [S*C*4-1:0] xd_resp_d, input [3:0] xd_resp_tag,
    output xd_we, output [31:0] xd_waddr, output [S*C*4-1:0] xd_wdata
);""")
rep(".NCH(7), .LAT(LAT), .THR(THR), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH)) msys (",
    ".NCH(7), .LAT(LAT), .THR(THR), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH), .EXT_DRAM(EXT_DRAM)) msys (")
rep("""        .rs_v(all_rsv), .rs_d(all_rsd)
    );""", """        .rs_v(all_rsv), .rs_d(all_rsd),
        .xd_req_v(xd_req_v), .xd_req_addr(xd_req_addr), .xd_req_tag(xd_req_tag), .xd_req_ready(xd_req_ready),
        .xd_resp_v(xd_resp_v), .xd_resp_d(xd_resp_d), .xd_resp_tag(xd_resp_tag),
        .xd_we(xd_we), .xd_waddr(xd_waddr), .xd_wdata(xd_wdata)
    );""")

# ---- whole-chip T1c: decode-engine busy flag brought out (for npu_top's performance counters)
rep("""    output xd_we, output [31:0] xd_waddr, output [S*C*4-1:0] xd_wdata
);""", """    output xd_we, output [31:0] xd_waddr, output [S*C*4-1:0] xd_wdata,
    output dbg_dc_busy                                   // decode engine busy (for performance counting)
);""")
rep("    wire dc_busy, dc_done;\n", "    wire dc_busy, dc_done;\n    assign dbg_dc_busy = dc_busy;\n")

# ---- T1b: program memory pmem / parameter table ptab / Q staging qstage changed to SRAM macros (they were already synchronous reads; timing unchanged cycle by cycle)
rep("`timescale 1ns/1ps\n", "`timescale 1ns/1ps\n`include \"sram_1r1w.v\"\n")
rep("""    reg [63:0] pmem [0:1023];
    reg [63:0] insn;
    reg [15:0] pc;
    always @(posedge clk) begin
        if (p_we) pmem[p_addr[9:0]] <= p_data;
        insn <= pmem[pc[9:0]];                       // synchronous read: insn valid the cycle after pc is stable
    end
""", """    wire [63:0] insn;                                // program memory (SRAM, 1024 x 64): insn valid the cycle after pc is stable
    reg [15:0] pc;
    sram_1r1w #(.W(64), .D(1024), .MW(64)) u_pmem (.clk(clk), .re(1'b1), .ra({6'd0, pc[9:0]}), .rd(insn),
        .we(p_we), .wa({6'd0, p_addr[9:0]}), .wd(p_data), .wm(1'b1));
""")
rep("""    reg [C*16-1:0] ptab [0:PTD-1];
    reg [C*16-1:0] pt_rd;
""", """    wire [C*16-1:0] pt_rd;                           // parameter table (SRAM, PTD deep)
""")
rep("""        if (h_we && h_sel == 5'd16) ptab[h_addr[9:0]] <= h_data[C*16-1:0];
        pt_rd <= ptab[pt_ra[9:0]];
""", "")
rep("""    wire [15:0] pt_ra = (state == L_PL) ? (pl_src + cfg_poff + pk) : (insn[15:0] + cfg_poff);
""", """    wire [15:0] pt_ra = (state == L_PL) ? (pl_src + cfg_poff + pk) : (insn[15:0] + cfg_poff);
    sram_1r1w #(.W(C*16), .D(PTD), .MW(C*16)) u_ptab (.clk(clk), .re(1'b1), .ra({6'd0, pt_ra[9:0]}), .rd(pt_rd),
        .we(h_we && h_sel == 5'd16), .wa({6'd0, h_addr[9:0]}), .wd(h_data[C*16-1:0]), .wm(1'b1));
""")
rep("""    reg [C*16-1:0] qstage [0:QSD-1];
""", "")
rep("""    reg [C*16-1:0] qs_rd;                                  // the qstage read is also registered once, aligned with omem's synchronous read
    always @(posedge clk) qs_rd <= qstage[qs_r32[15:0]];
    wire [C*16-1:0] cp_data = (kind_q == 3'd3) ? qs_rd : gem_o_rdata;
    always @(posedge clk) if (cp_we && kind_q == 3'd0) qstage[qs_w32[15:0]] <= cp_data;
""", """    wire [C*16-1:0] qs_rd;                                 // Q staging (SRAM, QSD deep), synchronous read, aligned with omem's synchronous read
    wire [C*16-1:0] cp_data = (kind_q == 3'd3) ? qs_rd : gem_o_rdata;
    sram_1r1w #(.W(C*16), .D(QSD), .MW(C*16)) u_qstage (.clk(clk), .re(1'b1), .ra(qs_r32[15:0]), .rd(qs_rd),
        .we(cp_we && kind_q == 3'd0), .wa(qs_w32[15:0]), .wd(cp_data), .wm(1'b1));
""")
open("layer_loop.v", "w").write(s)
open("lloop_regs.py", "w").write("# generated by mk_loop.py\nREGS = " + repr(ALL) + "\nIDX = {n: i for i, (n, w) in enumerate(REGS)}\nW = {n: w for n, w in REGS}\n")
print("layer_loop.v", len(s.split("\n")), "lines, config registers", len(ALL))
