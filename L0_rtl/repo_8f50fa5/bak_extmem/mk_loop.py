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
ALL = REGS0 + NEW


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)


rep("module layer_seq #(", "module layer_loop #(")
rep("parameter QSD = 4096, parameter MAXNB = 256,", "parameter QSD = 4096, parameter MAXNB = 256, parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter PTD = 1024,")
rep(".NBUF(NBUF), .MAXNB(MAXNB)) gem (", ".NBUF(NBUF), .MAXNB(MAXNB), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH)) gem (")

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
open("layer_loop.v", "w").write(s)
open("lloop_regs.py", "w").write("# generated by mk_loop.py\nREGS = " + repr(ALL) + "\nIDX = {n: i for i, (n, w) in enumerate(REGS)}\nW = {n: w for n, w in REGS}\n")
print("layer_loop.v", len(s.split("\n")), "lines, config registers", len(ALL))
