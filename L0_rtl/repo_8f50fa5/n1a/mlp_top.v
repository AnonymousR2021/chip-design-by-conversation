`timescale 1ns/1ps
`include "sram_1r1w.v"
// mlp_top: Gemma-style MLP sublayer (incl. residual), a single gemm_top5 reused 3 times:
//   x (INT16 residual rows, M = MB*R rows, width Dm) --RMSNorm--> y --rowquant--> Y8 (INT8, scale)            [per row: same as nq_top]
//   gate = GELU(Y8 x Wg)  (INT8, GELU table looked up in the output fusion)     up = Y8 x Wu  (INT16)                  [GEMM 1, 2; shared A / rscale / shift2]
//   h = sat16(round(gate * up / 2^gsh))  (geglu_mul)  --rowquant--> H8 (INT8, scale2), written back to A storage   [per row]
//   out = sat16( sat16(round(round(H8 x Wd * mult >> s1) * scale2 >> s2h)) + x )                      [GEMM 3, with INT16 residual]
// cfg_i8 = 1: INT8 weights (pass2, K slice count SK = S/2, adjacent arrays paired); = 0: INT4 weights (K slice count SK = S).
// The K mapping is uniformly k = kk*SK + p (p = slice index): A storage / weights both use this layout.
// Weight source layout (address wbase + nb*KS + kk, KS = K/SK):
//   INT8: array 2p high nibble (signed), 2p+1 low nibble (unsigned) -- W[kk*SK+p][nb*C+j], order (p, hl, j);
//   INT4: nibble j of array s = W[kk*S+s][nb*C+j].
// mult table (loaded by the host): entries 0..NBF-1 = gate columns, NBF..2NBF-1 = up columns, 2NBF.. = down columns.
module mlp_top #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4,
    parameter AMAXD = 1024, parameter WMAXD = 256, parameter MAXNB = 64, parameter MAXBR = 1024,
    parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter SLAT = 1,
    parameter XDEPTH = 4096, parameter DBMAX = 256, parameter NMAX = 2048, parameter GDEPTH = 1024,
    parameter RNLUT = "rsqrt_lut.hex",
    parameter EXT_GEMM = 0
) (
    input clk, input rst,
    input [15:0] cfg_mb, input [15:0] cfg_db, input [15:0] cfg_nbf, input [15:0] cfg_ks_m, input [15:0] cfg_ks_f,
    input [15:0] cfg_kc, input [31:0] cfg_epsk, input [4:0] cfg_sa, input [4:0] cfg_sg,
    input [4:0] cfg_nq_s2, input [4:0] cfg_s2h, input [4:0] cfg_gsh,
    input [4:0] cfg_s1g, input [4:0] cfg_s1u, input [4:0] cfg_s1d,
    input [31:0] cfg_wbase_g, input [31:0] cfg_wbase_u, input [31:0] cfg_wbase_d,
    input cfg_i8, input cfg_wsrc,
    input cfg_ng,   // R1: 1 = non-gated MLP (ViT / SigLIP: Linear -> GELU -> Linear): only GEMM 1 (cfg_wbase_g, GELU in the output fusion, optional bias),
                    //   skips GEMM 2 (up) and the multiply (the other geglu input fixed at 2^gsh, so the output is exactly the GELU value); cycle-identical to before when unconnected (z) or 0
    input start, output reg busy, output reg done,
    input x_we, input [15:0] x_waddr, input [C*16-1:0] x_wdata,
    input g_we, input [15:0] g_waddr, input [C*16-1:0] g_wdata,
    input b_we, input [15:0] b_waddr, input [C*16-1:0] b_wdata,
    input d_we, input [31:0] d_waddr, input [S*C*4-1:0] d_wdata,
    input s_we, input [31:0] s_waddr, input [S*C*4-1:0] s_wdata,
    input m_we, input [15:0] m_waddr, input [C*16-1:0] m_wdata,
    input [15:0] o_raddr, output [C*16-1:0] o_rdata,
    output [16-1:0] gm_cfg_ks,
    output [16-1:0] gm_cfg_mb,
    output [16-1:0] gm_cfg_nb,
    output [16-1:0] gm_cfg_nblk,
    output [5-1:0] gm_cfg_shift1,
    output gm_cfg_out8,
    output gm_cfg_int8,
    output gm_cfg_wsrc,
    output [32-1:0] gm_cfg_wbase,
    output [16-1:0] gm_cfg_mbase,
    output gm_cfg_rsrow,
    output gm_aw_we,
    output [16-1:0] gm_aw_row,
    output [16-1:0] gm_aw_addr,
    output [C*8-1:0] gm_aw_data,
    output gm_cfg_gelu,
    output gm_cfg_res,
    output gm_start,
    output gm_a_we,
    output [16-1:0] gm_a_wsel,
    output [16-1:0] gm_a_waddr,
    output [8-1:0] gm_a_wdata,
    output gm_d_we,
    output [32-1:0] gm_d_waddr,
    output [S*C*4-1:0] gm_d_wdata,
    output gm_r_we,
    output [16-1:0] gm_r_waddr,
    output [C*16-1:0] gm_r_wdata,
    output gm_rs_we,
    output [16-1:0] gm_rs_waddr,
    output [16-1:0] gm_rs_wdata,
    output gm_s2_we,
    output [16-1:0] gm_s2_waddr,
    output [5-1:0] gm_s2_wdata,
    output gm_s_we,
    output [32-1:0] gm_s_waddr,
    output [S*C*4-1:0] gm_s_wdata,
    output gm_m_we,
    output [16-1:0] gm_m_waddr,
    output [C*16-1:0] gm_m_wdata,
    output [16-1:0] gm_o_raddr,
    input gx_busy,
    input gx_done,
    input [C*16-1:0] gx_o_rdata
);
    localparam L = C;
    localparam SKI = S / 2;

    // T1b: all 6 buffers are SRAM macros (synchronous read: address this cycle, data next cycle).
    //   xmem has one read port, time-shared by the residual copy (RC) and the two RMSNorm passes (N1/N2); the valid / last / write address sent out are one cycle later to align.
    //   gbuf reads and the GEMM output (omem) synchronous read issue addresses in the same cycle, data arrive in the same cycle, no extra cycles.
    //   qbuf changed to C bytes per word; reads take SK bytes within the word (requires C % S == 0; INT4 needs S bytes per cycle).

    localparam ST_IDLE = 0, ST_RC = 1, ST_N1 = 2, ST_N1W = 3, ST_N2 = 4, ST_N2W = 5, ST_Q2 = 6, ST_Q2W = 7,
               ST_WS = 8, ST_WR = 9, ST_G1S = 10, ST_G1W = 11, ST_G1C = 12, ST_G2S = 13, ST_G2W = 14,
               ST_H1 = 15, ST_H1W = 16, ST_H2 = 17, ST_H2W = 18, ST_G3S = 19, ST_G3W = 20;
    localparam ST_NX = 5, ST_HX = 6, ST_FD = 7, ST_H1S = 16;   // added in P3 (reuse the numbers of the former N2W / Q2 / Q2W / H1W, those states are no longer used)
    reg [4:0]  state;
    reg        hp;                                    // 0: first section (RMSNorm rows), 1: GeGLU rows
    reg [1:0]  gk;                                    // GEMM index: 0 gate, 1 up, 2 down
    reg [15:0] cmb, ci, b, ycnt, qn, kk, rcn, rcm, rcr, ge, hb;
    reg        ydone;
    // P3: inter-row pipelining (as in nq): the front end (state) produces one row's normalization (x phase: N1/N2) or GeGLU (h phase: H1) result into one slot of ybuf (2 slots),
    //   the back end (qst), for each completed row: wait for the rowquant queue head -> read the ybuf slot and quantize -> wide-word write to A -> write rscale. At most 2 rows in flight.
    localparam Q_IDLE = 0, Q_Q2 = 1, Q_Q2W = 2, Q_WS = 3;
    reg [1:0]  qst, infl; reg infl_up;
    reg        yslot, ysw, qs;
    reg [15:0] qcmb, qci, qb, nleft, rs_sc;

    wire [15:0] nbeats = hp ? cfg_nbf : cfg_db;
    wire [15:0] ks_cur = hp ? cfg_ks_f : cfg_ks_m;
    wire [31:0] sk_cur = cfg_i8 ? SKI : S;
    wire [31:0] row32 = cmb * R + ci;
    wire [31:0] qrow32 = qcmb * R + qci;
    wire [31:0] xaddr = row32 * cfg_db + b;
    wire n1_v = (state == ST_N1);
    wire n2_v = (state == ST_N2);
    wire rc_v = (state == ST_RC);
    reg n1_q, n2_q, last_q;
    always @(posedge clk) begin
        n1_q <= !rst && n1_v; n2_q <= !rst && n2_v; last_q <= (b == cfg_db - 1);
    end
    wire [15:0] rc_ra = (rcm * R + rcr) * cfg_db + rcn;
    wire [C*16-1:0] xrd, grd, brd, yrd;
    // T1e-2: SRAM read data registered once (updated only on valid cycles, gating-friendly) before rmsnorm / rowquant; valid / last follow one cycle later.
    //   (T1e-1 synthesis: slowest path = SRAM read (~0.37 ns) straight into the first arithmetic stage)
    reg n1_q2, n2_q2, last_q2; reg [C*16-1:0] xrd_r, grd_r, brd_r;
    always @(posedge clk) begin
        n1_q2 <= !rst && n1_q; n2_q2 <= !rst && n2_q; last_q2 <= last_q;
        if (n1_q || n2_q) xrd_r <= xrd;
        if (n2_q) begin grd_r <= grd; brd_r <= brd; end
    end
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_x (.clk(clk), .re(n1_v || n2_v || rc_v), .ra(rc_v ? rc_ra : xaddr[15:0]), .rd(xrd),
        .we(x_we), .wa(x_waddr), .wd(x_wdata), .wm(1'b1));
    sram_1r1w #(.W(C*16), .D(DBMAX), .MW(C*16)) u_g (.clk(clk), .re(n2_v), .ra({8'd0, b[7:0]}), .rd(grd),
        .we(g_we && !g_waddr[15]), .wa(g_waddr), .wd(g_wdata), .wm(1'b1));
    // N1a: per-channel shift table (per-channel power-of-2 residual scale): g write port address bit 15 = 1, bit 14 = 0 writes beat g_waddr[7:0] (each lane takes the low 3 bits of g_wdata);
    //   bit 15 = 1, bit 14 = 1 writes the switch chsh_en = g_wdata[0] (reset 0 = off, exactly as before). Read in the same cycle as x, shared by both passes.
    wire [C*3-1:0] urd, uwd;
    genvar gu;
    for (gu = 0; gu < C; gu = gu + 1) begin : UWD
        assign uwd[gu*3 +: 3] = g_wdata[gu*16 +: 3];
    end
    sram_1r1w #(.W(C*3), .D(DBMAX), .MW(C*3)) u_u (.clk(clk), .re(n1_v || n2_v), .ra({8'd0, b[7:0]}), .rd(urd),
        .we(g_we && g_waddr[15] && !g_waddr[14]), .wa({8'd0, g_waddr[7:0]}), .wd(uwd), .wm(1'b1));
    reg chsh_en; reg [C*3-1:0] urd_r;
    always @(posedge clk) begin
        if (rst) chsh_en <= 1'b0;
        else if (g_we && g_waddr[15] && g_waddr[14]) chsh_en <= g_wdata[0];
        if (n1_q || n2_q) urd_r <= urd;
    end
    sram_1r1w #(.W(C*16), .D(DBMAX), .MW(C*16)) u_b (.clk(clk), .re(n2_v), .ra({8'd0, b[7:0]}), .rd(brd),
        .we(b_we), .wa(b_waddr), .wd(b_wdata), .wm(1'b1));

    wire rq_ready; wire [15:0] rq_scale; wire [22:0] rq_inv;
    wire rq_qv; wire [C*8-1:0] rq_q;

    // ---------------- GEMM ----------------
    wire g_done, g_busy;
    wire g_start = ((state == ST_G1S) || (state == ST_G2S) || (state == ST_G3S)) && !aw_we;   // start after the last A write (G1S / G3S: both front and back ends finished writing)
    wire [15:0] g_ks  = (gk == 2'd2) ? cfg_ks_f : cfg_ks_m;
    wire [15:0] g_nb  = (gk == 2'd2) ? cfg_db : cfg_nbf;
    // R2: block counts precomputed and registered (config does not change while busy); at run time only selected (R1 synthesis slowest path: cfg_mb x column blocks -> gm_cfg_nblk)
    reg [15:0] nblk_f, nblk_d;
    always @(posedge clk) begin nblk_f <= cfg_mb * cfg_nbf; nblk_d <= cfg_mb * cfg_db; end
    wire [15:0] g_nblk = (gk == 2'd2) ? nblk_d : nblk_f;
    wire [4:0]  g_s1  = (gk == 2'd0) ? cfg_s1g : (gk == 2'd1) ? cfg_s1u : cfg_s1d;
    wire [31:0] g_wb  = (gk == 2'd0) ? cfg_wbase_g : (gk == 2'd1) ? cfg_wbase_u : cfg_wbase_d;
    wire [15:0] g_mbs = (gk == 2'd0) ? 16'd0 : (gk == 2'd1) ? cfg_nbf : (cfg_nbf << 1);
    wire c_rs_we = (qst == Q_WS);
    // P1: rowquant's second pass outputs C INT8 per cycle, written straight into the GEMM's A storage (wide word, word address = row-block base + beat index); qbuf and the S-byte write loop removed.
    reg aw_we; reg [15:0] aw_addr, aw_row, rbase; reg [C*8-1:0] aw_data;
    always @(posedge clk) begin
        aw_we <= !rst && rq_qv; aw_addr <= rbase + qn; aw_row <= qci;
        if (rq_qv) aw_data <= rq_q;
    end
    genvar gs;
    // residual copy (xmem -> the GEMM's rmem, layout (nb*MB+mb)*R + r)
    reg r_we; reg [15:0] r_waddr;
    always @(posedge clk) begin r_we <= !rst && rc_v; r_waddr <= (rcn * cfg_mb + rcm) * R + rcr; end
    wire [C*16-1:0] r_wdata = xrd;
    // GEMM output read port: copy the gate result / take gate,up for GeGLU / host read
    // T1e-3: multiplications removed from addresses/counters (T1e-2 slowest path: cfg_mb -> multiply -> ge compare -> state machine, 742 MHz).
    //   mbr1 / nbf1 = config values precomputed and registered (config does not change while busy); hbm = hb*cfg_mb*R maintained by accumulation; ge's end test changed to a two-level counter.
    reg [15:0] mbr, mbr1, nbf1, hbm, gr, gbn;
    always @(posedge clk) begin mbr <= cfg_mb * R; mbr1 <= cfg_mb * R - 1; nbf1 <= cfg_nbf - 1; end
    wire [15:0] h_e = hbm + cmb * R + ci;
    wire [15:0] g_oraddr = (state == ST_G1C) ? ge : (state == ST_H1) ? h_e : o_raddr;
    wire [C*16-1:0] g_odata;
    assign o_rdata = g_odata;
    wire [4:0] s2_val = hp ? cfg_s2h : cfg_nq_s2;

    // ---- GEMM bus: EXT_GEMM=0 internal instance, =1 provided by the external shared GEMM core ----
    assign gm_cfg_ks = g_ks;
    assign gm_cfg_mb = cfg_mb;
    assign gm_cfg_nb = g_nb;
    assign gm_cfg_nblk = g_nblk;
    assign gm_cfg_shift1 = g_s1;
    assign gm_cfg_out8 = gk == 2'd0;
    assign gm_cfg_int8 = cfg_i8;
    assign gm_cfg_wsrc = cfg_wsrc;
    assign gm_cfg_wbase = g_wb;
    assign gm_cfg_mbase = g_mbs;
    assign gm_cfg_rsrow = 1'b1;
    assign gm_aw_we = aw_we;
    assign gm_aw_row = aw_row;
    assign gm_aw_addr = aw_addr;
    assign gm_aw_data = aw_data;
    assign gm_cfg_gelu = gk == 2'd0;
    assign gm_cfg_res = gk == 2'd2;
    assign gm_start = g_start;
    assign gm_a_we = 1'b0;
    assign gm_a_wsel = 16'd0;
    assign gm_a_waddr = 16'd0;
    assign gm_a_wdata = 8'd0;
    assign gm_d_we = d_we;
    assign gm_d_waddr = d_waddr;
    assign gm_d_wdata = d_wdata;
    assign gm_r_we = r_we;
    assign gm_r_waddr = r_waddr;
    assign gm_r_wdata = r_wdata;
    assign gm_rs_we = c_rs_we;
    assign gm_rs_waddr = qrow32[15:0];
    assign gm_rs_wdata = rs_sc;
    assign gm_s2_we = c_rs_we;
    assign gm_s2_waddr = qrow32[15:0];
    assign gm_s2_wdata = s2_val;
    assign gm_s_we = s_we;
    assign gm_s_waddr = s_waddr;
    assign gm_s_wdata = s_wdata;
    assign gm_m_we = m_we;
    assign gm_m_waddr = m_waddr;
    assign gm_m_wdata = m_wdata;
    assign gm_o_raddr = g_oraddr;
    generate if (EXT_GEMM == 0) begin : G_INT
        gemm_top5 #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .AMAXD(AMAXD), .WMAXD(WMAXD),
                .MAXNB(MAXNB), .MAXBR(MAXBR), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH), .SLAT(SLAT)) g (
            .clk(clk), .rst(rst),
            .cfg_ks(gm_cfg_ks),
            .cfg_mb(gm_cfg_mb),
            .cfg_nb(gm_cfg_nb),
            .cfg_nblk(gm_cfg_nblk),
            .cfg_shift1(gm_cfg_shift1),
            .cfg_out8(gm_cfg_out8),
            .cfg_int8(gm_cfg_int8),
            .cfg_wsrc(gm_cfg_wsrc),
            .cfg_wbase(gm_cfg_wbase),
            .cfg_mbase(gm_cfg_mbase),
            .cfg_rsrow(gm_cfg_rsrow),
            .aw_we(gm_aw_we),
            .aw_row(gm_aw_row),
            .aw_addr(gm_aw_addr),
            .aw_data(gm_aw_data),
            .cfg_gelu(gm_cfg_gelu),
            .cfg_res(gm_cfg_res),
            .start(gm_start),
            .a_we(gm_a_we),
            .a_wsel(gm_a_wsel),
            .a_waddr(gm_a_waddr),
            .a_wdata(gm_a_wdata),
            .d_we(gm_d_we),
            .d_waddr(gm_d_waddr),
            .d_wdata(gm_d_wdata),
            .r_we(gm_r_we),
            .r_waddr(gm_r_waddr),
            .r_wdata(gm_r_wdata),
            .rs_we(gm_rs_we),
            .rs_waddr(gm_rs_waddr),
            .rs_wdata(gm_rs_wdata),
            .s2_we(gm_s2_we),
            .s2_waddr(gm_s2_waddr),
            .s2_wdata(gm_s2_wdata),
            .s_we(gm_s_we),
            .s_waddr(gm_s_waddr),
            .s_wdata(gm_s_wdata),
            .m_we(gm_m_we),
            .m_waddr(gm_m_waddr),
            .m_wdata(gm_m_wdata),
            .o_raddr(gm_o_raddr),
            .busy(g_busy),
            .done(g_done),
            .stall_cnt(),
            .o_rdata(g_odata)
        );
    end else begin : G_EXT
        assign g_busy = gx_busy;
        assign g_done = gx_done;
        assign g_odata = gx_o_rdata;
    end endgenerate

    // ---------------- RMSNorm / GeGLU -> row stream -> rowquant ----------------
    wire rn_ready; wire [31:0] rn_rp; wire [4:0] rn_h;
    wire rn_yv; wire [C*16-1:0] rn_y;
    rmsnorm #(.L(L), .LUTFILE(RNLUT), .GATE(1), .PIPE(1), .CHSH(1)) rn (   // T1d-2: GATE=1 (results and cycles unchanged)
        .clk(clk), .rst(rst), .cfg_ln(1'b0), .cfg_kinv(32'd0), .cfg_ks(6'd0), .cfg_kc(cfg_kc), .cfg_epsk(cfg_epsk), .cfg_sa(cfg_sa), .cfg_sg(cfg_sg),
        .p1_valid(n1_q2), .p1_last(last_q2), .x1(xrd_r), .ready(rn_ready), .rp(rn_rp), .h(rn_h),
        .p2_valid(n2_q2), .x2(xrd_r), .g2(grd_r), .b2(brd_r), .y_valid(rn_yv), .y(rn_y),
        .cfg_chsh(chsh_en), .u1(urd_r), .u2(urd_r)
    );
    // omem synchronous read: g_odata one cycle after the address; the paired write address / valid / row-block coordinates delayed one cycle to match
    reg h1_q, g1c_q; reg [15:0] h_e_q, ge_q, hb_q, cmb_q, ci_q;
    always @(posedge clk) begin
        if (rst) begin h1_q <= 0; g1c_q <= 0; h_e_q <= 0; ge_q <= 0; hb_q <= 0; cmb_q <= 0; ci_q <= 0; end
        else begin h1_q <= (state == ST_H1); g1c_q <= (state == ST_G1C); h_e_q <= h_e; ge_q <= ge; hb_q <= hb; cmb_q <= cmb; ci_q <= ci; end
    end
    wire gg_yv; wire [C*16-1:0] gg_y;
    wire [C*16-1:0] gq_lane;                        // N1a: gate (activation table output) 16 bits; with the original 8-bit table the values are within INT8 range, results unchanged
    wire [C*16-1:0] gbrd;
    sram_1r1w #(.W(C*16), .D(GDEPTH), .MW(C*16)) u_gb (.clk(clk), .re(state == ST_H1), .ra({6'd0, h_e[9:0]}), .rd(gbrd),
        .we(g1c_q), .wa({6'd0, ge_q[9:0]}), .wd(g_odata), .wm(1'b1));
    generate
        for (gs = 0; gs < C; gs = gs + 1) begin : GQ
            assign gq_lane[gs*16 +: 16] = gbrd[gs*16 +: 16];
        end
    endgenerate
    geglu_mul #(.L(C), .GW(16)) gg (.clk(clk), .rst(rst), .valid_in(h1_q), .sh(cfg_gsh),
                           .gq(gq_lane), .u(g_odata), .valid_out(gg_yv), .y(gg_y));
    // R1/R2: non-gated h = the GELU value itself: bypasses the multiplier, 2 cycles late like geglu_mul (R2: selector moved from the multiplier input to its output, timing fix)
    reg [C*16-1:0] ngq1, ngq2;
    always @(posedge clk) begin if (h1_q) ngq1 <= gq_lane; ngq2 <= ngq1; end
    wire [C*16-1:0] ng_y;
    for (gs = 0; gs < C; gs = gs + 1) begin : NGY
        assign ng_y[gs*16 +: 16] = ngq2[gs*16 +: 16];
    end
    wire ys_v = hp ? gg_yv : rn_yv;
    wire ng = (cfg_ng === 1'b1);
    wire [C*16-1:0] ys = hp ? (ng ? ng_y : gg_y) : rn_y;
    wire q2_v = (qst == Q_Q2);
    reg q2_q, q2last_q; always @(posedge clk) begin q2_q <= !rst && q2_v; q2last_q <= (qb == nbeats - 1); end
    localparam LDB = $clog2(DBMAX);
    wire [15:0] y_ra = {qs, qb[LDB-1:0]}, y_wa = {ysw, ycnt[LDB-1:0]};   // ybuf 2 slots, slot index one bit above the beat index
    sram_1r1w #(.W(C*16), .D(2 * DBMAX), .MW(C*16)) u_y (.clk(clk), .re(q2_v), .ra(y_ra), .rd(yrd),
        .we(ys_v), .wa(y_wa), .wd(ys), .wm(1'b1));
    reg q2_q2; reg [C*16-1:0] yrd_r;                         // T1e-2: ybuf read registered once before rowquant's second pass
    reg q2last_q2;
    always @(posedge clk) begin q2_q2 <= !rst && q2_q; q2last_q2 <= q2last_q; if (q2_q) yrd_r <= yrd; end
    rowquant #(.L(L), .GATE(1), .PIPE(1), .QD(1)) rq (
        .clk(clk), .rst(rst),
        .p1_valid(ys_v), .p1_last(ycnt == nbeats - 1), .x1(ys), .ready(rq_ready), .scale(rq_scale), .inv(rq_inv),
        .p2_valid(q2_q2), .x2(yrd_r), .p2_last(q2last_q2), .nrow(), .q_valid(rq_qv), .q(rq_q)
    );

    always @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE; busy <= 0; done <= 0; cmb <= 0; ci <= 0; b <= 0; ycnt <= 0; qn <= 0; kk <= 0; rbase <= 0; ydone <= 0;
            qst <= Q_IDLE; infl <= 0; infl_up <= 0; yslot <= 0; ysw <= 0; qs <= 0; qcmb <= 0; qci <= 0; qb <= 0; nleft <= 0; rs_sc <= 0;
            hp <= 0; gk <= 0; rcn <= 0; rcm <= 0; rcr <= 0; ge <= 0; hb <= 0; hbm <= 0; gr <= 0; gbn <= 0;
        end else begin
            if (ys_v) begin
                ycnt <= ycnt + 1;
                if (ycnt == nbeats - 1) ydone <= 1;
            end
            if (rq_qv) qn <= qn + 1;
            infl_up <= 1'b0;
            infl <= infl + (infl_up ? 2'd1 : 2'd0) - ((q2_q2 && q2last_q2) ? 2'd1 : 2'd0);
            case (qst)
                Q_IDLE: if (busy && nleft != 16'd0 && rq_ready) begin qb <= 0; qn <= 0; rs_sc <= rq_scale; qst <= Q_Q2; end
                Q_Q2: begin
                    if (qb == nbeats - 1) begin qb <= 0; qst <= Q_Q2W; end
                    else qb <= qb + 1;
                end
                Q_Q2W: if (qn == nbeats) qst <= Q_WS;
                Q_WS: begin
                    qs <= ~qs; nleft <= nleft - 1;
                    if (qci == R - 1) begin
                        qci <= 0;
                        if (qcmb == cfg_mb - 1) begin qcmb <= 0; rbase <= 0; end
                        else begin qcmb <= qcmb + 1; rbase <= rbase + nbeats; end
                    end else qci <= qci + 1;
                    qst <= Q_IDLE;
                end
                default: qst <= Q_IDLE;
            endcase
            case (state)
                ST_IDLE: if (start) begin
                    busy <= 1; done <= 0; hp <= 0; gk <= 0; rcn <= 0; rcm <= 0; rcr <= 0; state <= ST_RC;
                end
                ST_RC: begin
                    if (rcr == R - 1) begin
                        rcr <= 0;
                        if (rcm == cfg_mb - 1) begin
                            rcm <= 0;
                            if (rcn == cfg_db - 1) begin rcn <= 0; cmb <= 0; ci <= 0; b <= 0; yslot <= 0; qcmb <= 0; qci <= 0; qs <= 0; rbase <= 0; nleft <= cfg_mb * R; state <= ST_N1; end
                            else rcn <= rcn + 1;
                        end else rcm <= rcm + 1;
                    end else rcr <= rcr + 1;
                end
                ST_N1: begin
                    if (b == cfg_db - 1) begin b <= 0; state <= ST_N1W; end
                    else b <= b + 1;
                end
                ST_N1W: if (rn_ready && !n1_q && !n1_q2 && infl != 2'd2) begin b <= 0; ycnt <= 0; ydone <= 0; ysw <= yslot; infl_up <= 1'b1; state <= ST_N2; end
                ST_N2: begin
                    if (b == cfg_db - 1) begin b <= 0; state <= ST_NX; end
                    else b <= b + 1;
                end
                ST_NX, ST_HX: if (state == ST_NX || ydone) begin   // next row on the front end (in the h phase, wait until this row's GeGLU output is all in ybuf)
                    b <= 0; hb <= 0; hbm <= 0; yslot <= ~yslot;
                    if (ci == R - 1) begin
                        ci <= 0;
                        if (cmb == cfg_mb - 1) begin cmb <= 0; state <= ST_FD; end
                        else begin cmb <= cmb + 1; state <= hp ? ST_H1S : ST_N1; end
                    end else begin ci <= ci + 1; state <= hp ? ST_H1S : ST_N1; end
                end
                ST_FD: if (nleft == 16'd0) begin       // front end done: wait for the back end to write all rows of this phase
                    if (hp) begin gk <= 2; state <= ST_G3S; end
                    else begin gk <= 0; state <= ST_G1S; end
                end
                ST_G1S: if (!aw_we) state <= ST_G1W;
                ST_G1W: if (g_done) begin ge <= 0; gr <= 0; gbn <= 0; state <= ST_G1C; end
                ST_G1C: begin
                    if (gr == mbr1 && gbn == nbf1) begin
                        ge <= 0;
                        if (ng) begin                           // R1: non-gated: skip the up GEMM, go straight to the h phase (as when ST_G2W completes)
                            hp <= 1; cmb <= 0; ci <= 0; hb <= 0; hbm <= 0; ycnt <= 0; ydone <= 0; yslot <= 0;
                            qcmb <= 0; qci <= 0; qs <= 0; rbase <= 0; nleft <= cfg_mb * R; state <= ST_H1S;
                        end else begin gk <= 1; state <= ST_G2S; end
                    end
                    else begin
                        ge <= ge + 1;
                        if (gr == mbr1) begin gr <= 0; gbn <= gbn + 1; end else gr <= gr + 1;
                    end
                end
                ST_G2S: state <= ST_G2W;
                ST_G2W: if (g_done) begin
                    hp <= 1; cmb <= 0; ci <= 0; hb <= 0; hbm <= 0; ycnt <= 0; ydone <= 0; yslot <= 0;
                    qcmb <= 0; qci <= 0; qs <= 0; rbase <= 0; nleft <= cfg_mb * R; state <= ST_H1S;
                end
                ST_H1S: if (infl != 2'd2) begin ycnt <= 0; ydone <= 0; ysw <= yslot; infl_up <= 1'b1; state <= ST_H1; end
                ST_H1: begin
                    if (hb == cfg_nbf - 1) begin hb <= 0; hbm <= 0; state <= ST_HX; end
                    else begin hb <= hb + 1; hbm <= hbm + mbr; end
                end
                ST_G3S: if (!aw_we) state <= ST_G3W;
                ST_G3W: if (g_done) begin busy <= 0; done <= 1; state <= ST_IDLE; end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
