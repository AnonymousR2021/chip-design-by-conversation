"""Generates layer_core.v: one whole layer = nq_top + attn_block + pj_top + mlp_top (all EXT_GEMM=1) + one shared gemm_top5 + owner arbitration."""
import re
from mk_ext import ORDER, IN_W

lt = open("layer_top.v").read()
hdr = lt[lt.index(") (\n") + 4:lt.index(");\n    wire [15:0] ha")]
cfg_lines = [l for l in hdr.split("\n") if "cfg_" in l]


def W(p):
    w = IN_W[p]
    return "" if w == "1" else f"[{w}-1:0] "


bund = []
for m in ("nq", "at", "pj", "ml"):
    for p in ORDER:
        bund.append(f"    wire {W(p)}{m}_gm_{p};")
conn = lambda m: ",\n        ".join(f".gm_{p}({m}_gm_{p})" for p in ORDER) + ",\n        .gx_busy(gem_busy), .gx_done(gem_done), .gx_o_rdata(gem_o_rdata)"

# values driven by the host / copy engine when idle (own==4)
idle = {p: "0" for p in ORDER}
idle.update(d_we="(h_we && h_sel == 5'd3)", d_waddr="h_addr", d_wdata="hd4",
            s_we="(h_we && h_sel == 5'd4)", s_waddr="h_addr", s_wdata="hd4",
            m_we="(h_we && h_sel == 5'd5)", m_waddr="ha", m_wdata="hd16",
            o_raddr="(cp_active ? src_addr : o_raddr)")
off_w = {"cfg_wbase", "d_waddr", "s_waddr"}
off_m = {"cfg_mbase", "m_waddr"}
mux = []
for p in ORDER:
    base = f"(own == 3'd0) ? nq_gm_{p} : (own == 3'd1) ? at_gm_{p} : (own == 3'd2) ? pj_gm_{p} : (own == 3'd3) ? ml_gm_{p} : {idle[p] if idle[p] != '0' else (str(IN_W[p]) if False else '0')}"
    if p in off_w:
        mux.append(f"    wire {W(p)}gem_{p} = ({base}) + (own == 3'd4 ? 32'd0 : woff);")
    elif p in off_m:
        mux.append(f"    wire {W(p)}gem_{p} = ({base}) + (own == 3'd4 ? 16'd0 : moff);")
    else:
        mux.append(f"    wire {W(p)}gem_{p} = {base};")
gem_conn = ",\n        ".join(f".{p}(gem_{p})" for p in ORDER)

out = '''`timescale 1ns/1ps
// layer_core: a complete Transformer layer; four stage controllers (nq_top / attn_block / pj_top / mlp_top, all EXT_GEMM=1) share *one* gemm_top5.
//   The owner register own (0 nq, 1 attn, 2 pj, 3 mlp, 4 idle) selects which stage's GEMM bus connects to the shared core; when idle the host loads weights / mult tables (absolute addresses)
//   or the copy engine reads omem. Data movement between stages reuses attn_layer's copy engine (kind 0..4) plus kind 5 (pj output -> mlp input).
//   Address partitioning of the shared weight source / mult table: each stage has its own area offset cfg_woff_* / cfg_moff_* (the nq area at 0); stage controllers use relative addresses internally,
//   and the arbiter adds the area offset to weight / mult addresses "issued by the controller itself" (attn's kv_prep writing K^T / V / K scale relies on this); host writes use absolute addresses.
// Host bus: 0 nq.x, 1 nq.g, 2 nq.b, 3 weight source (DRAM model) absolute address, 4 weight source (SRAM model) absolute address, 5 mult table absolute address,
//           7 attn.cos, 8 attn.sin, 9 attn.V static mult (relative to attn area), 13 pj.residual (= x), 14 mlp.g, 15 mlp.b.
module layer_core #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4, parameter QSD = 4096, parameter MAXNB = 256,
    parameter RNLUT = "rsqrt_lut.hex", parameter LUTFILE = "exp_lut.hex"
) (
    input clk, input rst,
''' + "\n".join(cfg_lines) + '''
    input [31:0] cfg_woff_pj, input [31:0] cfg_woff_at, input [31:0] cfg_woff_ml,
    input [15:0] cfg_moff_pj, input [15:0] cfg_moff_at, input [15:0] cfg_moff_ml,
    input start, output reg busy, output reg done,
    input h_we, input [4:0] h_sel, input [31:0] h_addr, input [255:0] h_data,
    input [15:0] o_raddr, output [C*16-1:0] o_rdata
);
    wire [15:0] M16 = cfg_mb * R;
    wire [15:0] DI16 = cfg_h * cfg_dh;
    wire [15:0] ha = h_addr[15:0];
    wire [C*16-1:0] hd16 = h_data[C*16-1:0];
    wire [S*C*4-1:0] hd4 = h_data[S*C*4-1:0];

    // ---------------- state machine / copy engine ----------------
    localparam Y_IDLE = 0, Y_NS = 1, Y_NI1 = 2, Y_NI2 = 3, Y_NW = 4, Y_CP = 5, Y_AS = 6, Y_AI1 = 7, Y_AI2 = 8, Y_AW = 9,
               Y_PS = 10, Y_PI1 = 11, Y_PI2 = 12, Y_PW = 13, Y_MS = 14, Y_MI1 = 15, Y_MI2 = 16, Y_MW = 17;
    reg [4:0] state;
    reg [2:0] own;
    reg [1:0] jb;
    reg [15:0] hh;
    reg [2:0] kind;                     // 0 nq->qstage, 1 nq->K, 2 nq->V, 3 qstage->attn.Q, 4 attn.O->pj.x, 5 pj.O->mlp.x
    reg [15:0] ch, cb, cm, cr, cj;
    reg nq_start, at_start, pj_start, ml_start;
    wire cp_active = (state == Y_CP);   // read side: this cycle issues the omem / qstage read address
    // omem synchronous read: data one cycle after the address; the write side (destination write enable / address / kind) uses counters delayed by one cycle
    reg cp_we; reg [2:0] kind_q; reg [15:0] hh_q, ch_q, cb_q, cm_q, cr_q, cj_q;
    always @(posedge clk) begin
        if (rst) begin cp_we <= 0; kind_q <= 0; hh_q <= 0; ch_q <= 0; cb_q <= 0; cm_q <= 0; cr_q <= 0; cj_q <= 0; end
        else begin cp_we <= cp_active; kind_q <= kind; hh_q <= hh; ch_q <= ch; cb_q <= cb; cm_q <= cm; cr_q <= cr; cj_q <= cj; end
    end

    wire [15:0] t_cur = cm_q * R + cr_q;   // write side
    wire [15:0] t_rd  = cm * R + cr;       // read side (this cycle)
    wire [15:0] lim_cb = (kind == 3'd5) ? cfg_db : cfg_dh;
    wire [15:0] nbi = ch * lim_cb + cb;
    wire [31:0] src_addr32 = (nbi * cfg_mb + cm) * R + cr;
    wire [15:0] src_addr = src_addr32[15:0];

    wire nq_done, nq_busy, at_done, at_busy, pj_done, pj_busy, ml_done, ml_busy;
    wire [C*16-1:0] gem_o_rdata;
    assign o_rdata = gem_o_rdata;

    reg [C*16-1:0] qstage [0:QSD-1];
    wire [31:0] qs_w32 = (ch_q * M16 + t_cur) * cfg_dh + cb_q;
    wire [31:0] qs_r32 = hh * M16 * cfg_dh + cj;
    reg [C*16-1:0] qs_rd;                                  // the qstage read is also registered once, aligned with omem's synchronous read
    always @(posedge clk) qs_rd <= qstage[qs_r32[15:0]];
    wire [C*16-1:0] cp_data = (kind_q == 3'd3) ? qs_rd : gem_o_rdata;
    always @(posedge clk) if (cp_we && kind_q == 3'd0) qstage[qs_w32[15:0]] <= cp_data;

    wire pm_cp = cp_we && (kind_q == 3'd1 || kind_q == 3'd2 || kind_q == 3'd3);
    wire pm_h = h_we && (h_sel == 5'd7 || h_sel == 5'd8);
    wire at_pm_we = pm_cp | pm_h;
    wire [2:0] at_pm_sel = pm_cp ? ((kind_q == 3'd1) ? 3'd1 : (kind_q == 3'd2) ? 3'd2 : 3'd0) : ((h_sel == 5'd7) ? 3'd3 : 3'd4);
    wire [31:0] pm_a32 = (kind_q == 3'd3) ? {16'd0, cj_q} : ({16'd0, t_cur} * cfg_dh + cb_q);
    wire [15:0] at_pm_waddr = pm_cp ? pm_a32[15:0] : ha;
    wire [C*16-1:0] at_pm_wdata = pm_cp ? cp_data : hd16;
    wire [31:0] pjx_a32 = {16'd0, t_cur} * DI16 + hh_q * cfg_dh + cb_q;
    wire pj_x_we = cp_we && (kind_q == 3'd4);
    wire [31:0] mlx_a32 = {16'd0, t_cur} * cfg_db + cb_q;
    wire ml_x_we = cp_we && (kind_q == 3'd5);
    wire [15:0] dbg_addr = (kind_q == 3'd0) ? qs_w32[15:0] : (kind_q == 3'd4) ? pjx_a32[15:0] : (kind_q == 3'd5) ? mlx_a32[15:0] : pm_a32[15:0];

    wire [15:0] M_NQ_BASE = (jb == 2'd0) ? 16'd0 : (jb == 2'd1) ? DI16 : (DI16 + cfg_dh);
    wire [15:0] NQ_NBO = (jb == 2'd0) ? DI16 : cfg_dh;
    wire [4:0] NQ_S1 = (jb == 2'd0) ? cfg_s1q : (jb == 2'd1) ? cfg_s1k : cfg_s1v;
    wire [31:0] NQ_WB = (jb == 2'd0) ? cfg_wbq : (jb == 2'd1) ? cfg_wbk : cfg_wbv;

    // area offsets (by owner)
    wire [31:0] woff = (own == 3'd1) ? cfg_woff_at : (own == 3'd2) ? cfg_woff_pj : (own == 3'd3) ? cfg_woff_ml : 32'd0;
    wire [15:0] moff = (own == 3'd1) ? cfg_moff_at : (own == 3'd2) ? cfg_moff_pj : (own == 3'd3) ? cfg_moff_ml : 16'd0;

    wire gem_busy, gem_done;
''' + "\n".join(bund) + '''

    nq_top #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .RNLUT(RNLUT), .EXT_GEMM(1)) nq (
        .clk(clk), .rst(rst),
        .cfg_mb(cfg_mb), .cfg_db(cfg_db), .cfg_ks(cfg_ks_nq), .cfg_nbo(NQ_NBO),
        .cfg_kc(cfg_kc), .cfg_epsk(cfg_epsk), .cfg_sa(cfg_sa), .cfg_sg(cfg_sg),
        .cfg_nq_s2(cfg_nqs2), .cfg_s1(NQ_S1), .cfg_wbase(NQ_WB), .cfg_wsrc(cfg_wsrc),
        .cfg_out8(jb == 2'd2), .cfg_mbase(M_NQ_BASE),
        .start(nq_start), .busy(nq_busy), .done(nq_done),
        .x_we(h_we && h_sel == 5'd0), .x_waddr(ha), .x_wdata(hd16),
        .g_we(h_we && h_sel == 5'd1), .g_waddr(ha), .g_wdata(hd16),
        .b_we(h_we && h_sel == 5'd2), .b_waddr(ha), .b_wdata(hd16),
        .d_we(1'b0), .d_waddr(32'd0), .d_wdata({S*C*4{1'b0}}),
        .s_we(1'b0), .s_waddr(32'd0), .s_wdata({S*C*4{1'b0}}),
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}),
        .o_raddr(16'd0), .o_rdata(),
        ''' + conn("nq") + '''
    );

    attn_block #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .RNLUT(RNLUT), .LUTFILE(LUTFILE), .EXT_GEMM(1)) at (
        .clk(clk), .rst(rst),
        .cfg_mtok(M16), .cfg_ntok(M16), .cfg_db(cfg_dh), .cfg_s2q(cfg_s2q),
        .cfg_mb(cfg_mb), .cfg_ks1(cfg_ks1), .cfg_nb1(cfg_nb1), .cfg_ks2(cfg_ks2), .cfg_nb2(cfg_dh),
        .cfg_nvalid(cfg_nvalid), .cfg_s1a(cfg_s1a), .cfg_s1b(cfg_s1b), .cfg_s2b(cfg_s2b),
        .cfg_wbase1(32'd0), .cfg_wbase2(cfg_nb1 * cfg_ks1), .cfg_mbase2(cfg_nb1), .cfg_wsrc(cfg_wsrc),
        .start(at_start), .busy(at_busy), .done(at_done),
        .pm_we(at_pm_we), .pm_sel(at_pm_sel), .pm_waddr(at_pm_waddr), .pm_wdata(at_pm_wdata),
        .h_m_we(h_we && h_sel == 5'd9), .h_m_waddr(ha), .h_m_wdata(hd16),
        .o_raddr(16'd0), .o_rdata(),
        ''' + conn("at") + '''
    );

    pj_top #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .EXT_GEMM(1)) pj (
        .clk(clk), .rst(rst),
        .cfg_mb(cfg_mb), .cfg_di(DI16), .cfg_do(cfg_db), .cfg_ks(cfg_ks_pj),
        .cfg_s2(cfg_s2o), .cfg_s1(cfg_s1o), .cfg_wbase(32'd0), .cfg_wsrc(cfg_wsrc),
        .start(pj_start), .busy(pj_busy), .done(pj_done),
        .x_we(pj_x_we), .x_waddr(pjx_a32[15:0]), .x_wdata(cp_data),
        .ri_we(h_we && h_sel == 5'd13), .ri_waddr(ha), .ri_wdata(hd16),
        .d_we(1'b0), .d_waddr(32'd0), .d_wdata({S*C*4{1'b0}}),
        .s_we(1'b0), .s_waddr(32'd0), .s_wdata({S*C*4{1'b0}}),
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}),
        .o_raddr(16'd0), .o_rdata(),
        ''' + conn("pj") + '''
    );

    mlp_top #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .RNLUT(RNLUT), .EXT_GEMM(1)) ml (
        .clk(clk), .rst(rst),
        .cfg_mb(cfg_mb), .cfg_db(cfg_db), .cfg_nbf(cfg_nbf), .cfg_ks_m(cfg_ks_m), .cfg_ks_f(cfg_ks_f),
        .cfg_kc(cfg_kc), .cfg_epsk(cfg_epsk), .cfg_sa(cfg_sa), .cfg_sg(cfg_sg),
        .cfg_nq_s2(cfg_m_nqs2), .cfg_s2h(cfg_s2h), .cfg_gsh(cfg_gsh),
        .cfg_s1g(cfg_s1g), .cfg_s1u(cfg_s1u), .cfg_s1d(cfg_s1d),
        .cfg_wbase_g(cfg_wbg), .cfg_wbase_u(cfg_wbu), .cfg_wbase_d(cfg_wbd),
        .cfg_i8(cfg_i8), .cfg_wsrc(cfg_wsrc),
        .start(ml_start), .busy(ml_busy), .done(ml_done),
        .x_we(ml_x_we), .x_waddr(mlx_a32[15:0]), .x_wdata(cp_data),
        .g_we(h_we && h_sel == 5'd14), .g_waddr(ha), .g_wdata(hd16),
        .b_we(h_we && h_sel == 5'd15), .b_waddr(ha), .b_wdata(hd16),
        .d_we(1'b0), .d_waddr(32'd0), .d_wdata({S*C*4{1'b0}}),
        .s_we(1'b0), .s_waddr(32'd0), .s_wdata({S*C*4{1'b0}}),
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}),
        .o_raddr(16'd0), .o_rdata(),
        ''' + conn("ml") + '''
    );

    // ---------------- shared GEMM core: bus arbitration ----------------
''' + "\n".join(mux) + '''

    // ---------------- shared storage mem_sys (weight DRAM / SRAM): channel 0 = shared GEMM core ----------------
    wire ms_rq_v, ms_rq_src, ms_rq_ready, ms_rs_v; wire [31:0] ms_rq_addr; wire [S*C*4-1:0] ms_rs_d;
    mem_sys #(.BW(S*C*4), .NCH(1), .LAT(LAT), .THR(THR)) msys (
        .clk(clk), .rst(rst),
        .dw_we(gem_d_we), .dw_addr(gem_d_waddr), .dw_data(gem_d_wdata),
        .sw_we(gem_s_we), .sw_addr(gem_s_waddr), .sw_data(gem_s_wdata),
        .rq_v(ms_rq_v), .rq_src(ms_rq_src), .rq_addr(ms_rq_addr), .rq_ready(ms_rq_ready),
        .rs_v(ms_rs_v), .rs_d(ms_rs_d)
    );

    gemm_top5 #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .EXT_MEM(1), .NBUF(NBUF), .MAXNB(MAXNB)) gem (
        .clk(clk), .rst(rst),
        ''' + gem_conn + ''',
        .busy(gem_busy), .done(gem_done), .stall_cnt(),
        .o_rdata(gem_o_rdata),
        .mr_v(ms_rq_v), .mr_src(ms_rq_src), .mr_addr(ms_rq_addr), .mr_ready(ms_rq_ready),
        .ms_rv(ms_rs_v), .ms_rd(ms_rs_d)
    );

    task start_copy(input [2:0] k);
        begin kind <= k; ch <= 0; cb <= 0; cm <= 0; cr <= 0; cj <= 0; state <= Y_CP; end
    endtask

    wire [15:0] lim_ch = (kind == 3'd0) ? cfg_h : 16'd1;
    wire cp_last = (kind == 3'd3) ? (cj == M16 * cfg_dh - 1)
                 : (cr == R - 1) && (cm == cfg_mb - 1) && (cb == lim_cb - 1) && (ch == lim_ch - 1);

    always @(posedge clk) begin
        if (rst) begin
            state <= Y_IDLE; busy <= 0; done <= 0; jb <= 0; hh <= 0; kind <= 0; own <= 3'd4;
            ch <= 0; cb <= 0; cm <= 0; cr <= 0; cj <= 0; nq_start <= 0; at_start <= 0; pj_start <= 0; ml_start <= 0;
        end else begin
            nq_start <= 0; at_start <= 0; pj_start <= 0; ml_start <= 0;
            case (state)
                Y_IDLE: if (start) begin busy <= 1; done <= 0; jb <= 0; hh <= 0; state <= Y_NS; end
                Y_NS: begin own <= 3'd0; nq_start <= 1; state <= Y_NI1; end
                Y_NI1: state <= Y_NI2;
                Y_NI2: state <= Y_NW;
                Y_NW: if (nq_done) begin own <= 3'd4; start_copy({1'b0, jb}); end
                Y_CP: begin
                    if (kind == 3'd3) cj <= cj + 1;
                    else begin
                        if (cr == R - 1) begin
                            cr <= 0;
                            if (cm == cfg_mb - 1) begin
                                cm <= 0;
                                if (cb == lim_cb - 1) begin cb <= 0; ch <= ch + 1; end
                                else cb <= cb + 1;
                            end else cm <= cm + 1;
                        end else cr <= cr + 1;
                    end
                    if (cp_last) begin
                        case (kind)
                            3'd0, 3'd1: begin jb <= jb + 1; state <= Y_NS; end
                            3'd2: begin hh <= 0; start_copy(3'd3); end
                            3'd3: state <= Y_AS;
                            3'd4: begin
                                if (hh == cfg_h - 1) state <= Y_PS;
                                else begin hh <= hh + 1; start_copy(3'd3); end
                            end
                            default: state <= Y_MS;
                        endcase
                    end
                end
                Y_AS: begin own <= 3'd1; at_start <= 1; state <= Y_AI1; end
                Y_AI1: state <= Y_AI2;
                Y_AI2: state <= Y_AW;
                Y_AW: if (at_done) begin own <= 3'd4; start_copy(3'd4); end
                Y_PS: begin own <= 3'd2; pj_start <= 1; state <= Y_PI1; end
                Y_PI1: state <= Y_PI2;
                Y_PI2: state <= Y_PW;
                Y_PW: if (pj_done) begin own <= 3'd4; start_copy(3'd5); end
                Y_MS: begin own <= 3'd3; ml_start <= 1; state <= Y_MI1; end
                Y_MI1: state <= Y_MI2;
                Y_MI2: state <= Y_MW;
                Y_MW: if (ml_done) begin own <= 3'd4; busy <= 0; done <= 1; state <= Y_IDLE; end
                default: state <= Y_IDLE;
            endcase
        end
    end
endmodule
'''
open("layer_core.v", "w").write(out)
print(len(out.split("\n")), "lines")
# ---- remove the host h_sel=9 port (attn V static mult): in shared-core mode attn_block's h_m writes are dropped by the arbiter when own!=1, so it never took effect.
#      The host uses bus 5 instead (mult table absolute address); per-layer loading uses layer_loop's LDPAR dst=4 straight through the shared core's mult write port.
_s = open("layer_core.v").read()
for _o, _n in ((".h_m_we(h_we && h_sel == 5'd9), .h_m_waddr(ha), .h_m_wdata(hd16),",
                ".h_m_we(1'b0), .h_m_waddr(16'd0), .h_m_wdata({C*16{1'b0}}),"),
               ("9 attn.V static mult (relative to attn area), ", "")):
    assert _s.count(_o) == 1, _o
    _s = _s.replace(_o, _n)
open("layer_core.v", "w").write(_s)
print("layer_core.v: h_sel=9 removed")
