`timescale 1ns/1ps
`include "sram_1r1w.v"
// pj_top: projection + residual (o_proj / a general "quantize -> INT8-weight GEMM -> add residual" unit).
//   Input: xmem[m*DI + b] = beat b of row m (C INT16 per beat, K = DI*C, e.g. the concatenated attention head outputs),
//         rin[m*DO + n] = residual rows (C INT16 per beat, Nout = DO*C).
//   Per row: rowquant first pass (max|x| -> scale, inv) -> second pass (reread xmem) -> INT8 q, collected into a row,
//         scale written to that row's rscale in the GEMM, cfg_s2 to that row's shift2, q written S bytes per cycle into A storage with k = kk*SK + p (SK = S/2).
//   After all rows gemm_top5 (INT8 weights pass2, output fusion + residual): out = sat(sat(round(round(acc*mult>>s1)*scale>>s2)) + resid).
//   Layout same as nq_top: weight address wbase + nb*KS + kk, array 2p high nibble / 2p+1 low nibble, content W[kk*SK+p][nb*C+j]; KS = K/SK >= R.
//   Output layout: omem address (nb*MB+mb)*R + r.
module pj_top #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4,
    parameter AMAXD = 1024, parameter WMAXD = 256, parameter MAXNB = 64, parameter MAXBR = 1024,
    parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter SLAT = 1,
    parameter XDEPTH = 4096, parameter NMAX = 2048,
    parameter EXT_GEMM = 0
) (
    input clk, input rst,
    input [15:0] cfg_mb, input [15:0] cfg_di, input [15:0] cfg_do, input [15:0] cfg_ks,
    input cfg_i8,   // R2: 1 = INT8 weights (default, also INT8 when unconnected (z)); 0 = INT4 weights (K slice count S, cfg_ks = K/S, weight layout same as mlp_top)
    input [4:0] cfg_s2, input [4:0] cfg_s1, input [31:0] cfg_wbase, input cfg_wsrc,
    input cfg_sxm,  // O1b: 1 = input x written directly by the upstream GEMM output stream (sx_*), accumulating max|x| per row at the same time; quantization first pass changed to inject the max in 1 cycle per row; unconnected = 0
    input sx_we, input [15:0] sx_wa, input [C*16-1:0] sx_wd, input [15:0] sx_row, input sx_first,
    input cfg_rcm,  // O1a: 1 = residual copy merged into the quantization first pass (reads the residual in the same cycle as x and writes the GEMM rmem; needs cfg_di >= cfg_do, otherwise copied separately as before); unconnected = 0 (unchanged)
    input start, output reg busy, output reg done,
    output gw_ph,   // O1c: 1 = this unit's GEMM is running (the shared GEMM output stream is then the projection + residual result)
    input x_we, input [15:0] x_waddr, input [C*16-1:0] x_wdata,
    input ri_we, input [15:0] ri_waddr, input [C*16-1:0] ri_wdata,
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
    localparam SK = S / 2;

    // T1b: xmem / rin / qbuf are all SRAM macros (synchronous read: address this cycle, data next cycle).
    //   valid / last into rowquant and the residual and A writes to the GEMM are one cycle later, aligned with the data.
    //   qbuf changed to C bytes per word; reads take SK bytes within the word (requires C % SK == 0).

    // P3: inter-row pipelining. One state machine, two sets of row indices: the front-end row (cmb, ci) does the first pass (row max), the back-end row (qcmb, qci) the second pass (quantize + write A).
    //   ST_SEL decides the next section each time: back-end row's rowquant result ready -> second pass; otherwise < 2 rows in flight -> first pass of the next front-end row.
    //   So row i+1's first pass overlaps row i's division. rowquant uses QD=1 (results queued). rscale is written after all of that row's quantized output is out (wsp).
    localparam ST_IDLE = 0, ST_RC = 1, ST_P1 = 2, ST_SEL = 3, ST_Q2 = 4,
               ST_GS = 8, ST_GW = 9;
    reg [3:0]  state;
    reg [15:0] cmb, ci, b, qn, kk, rcn, rcm, rcr;
    reg [15:0] qcmb, qci, nfront, nback; reg [1:0] infl; reg infl_up, wsp; reg [15:0] rs_sc;

    wire [31:0] row32 = cmb * R + ci;
    wire [31:0] qrow32 = qcmb * R + qci;
    wire px_hold;                                       // O1b: the first pass waits while the read-modify-write of the streamed row max is unfinished (otherwise read-port conflict)
    wire p1_v = (state == ST_P1) && !px_hold, q2_v = (state == ST_Q2);
    wire [31:0] xaddr = (q2_v ? qrow32 : row32) * cfg_di + b;
    reg p1_q, q2_q, last_q;
    always @(posedge clk) begin
        p1_q <= !rst && p1_v; q2_q <= !rst && q2_v; last_q <= (b == cfg_di - 1);
    end
    wire [C*16-1:0] xrd;
    // T1e-2: SRAM read data registered once (updated only on valid cycles, gating-friendly) before rowquant; valid / last follow one cycle later.
    //   (T1e-1 synthesis: slowest path = SRAM read (~0.37 ns) straight into the first arithmetic stage)
    reg p1_q2, q2_q2, last_q2; reg [C*16-1:0] xrd_r;
    always @(posedge clk) begin
        p1_q2 <= !rst && p1_q; q2_q2 <= !rst && q2_q; last_q2 <= last_q;
        if (p1_q || q2_q) xrd_r <= xrd;
    end
    wire sxm = (cfg_sxm === 1'b1);
    wire sxw = sxm && (sx_we === 1'b1);
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_x (.clk(clk), .re(p1_v || q2_v), .ra(xaddr[15:0]), .rd(xrd),
        .we(x_we || sxw), .wa(sxw ? sx_wa : x_waddr), .wd(sxw ? sx_wd : x_wdata), .wm(1'b1));
    // O1b: per-word max|x| on the stream (cycle 1 stores |x|, cycle 2 comparison tree), row max read-modify-write (a row repeats only every mbr words, requires mbr >= 2)
    function [15:0] abs16p(input [15:0] v); abs16p = v[15] ? (~v + 16'd1) : v; endfunction
    localparam CPP = (C <= 1) ? 1 : (1 << $clog2(C));
    reg sa_v, sa_f, sb_v, sb_f, s1_v, s1_f; reg [15:0] sa_r, sb_r, s1_r, sb_m, s1_m; reg [CPP*16-1:0] sa_x, st_;
    integer sl, sk, si;
    always @* begin
        st_ = sa_x;
        for (sl = CPP / 2; sl >= 1; sl = sl / 2)
            for (sk = 0; sk < sl; sk = sk + 1)
                st_[sk*16 +: 16] = (st_[(2*sk+1)*16 +: 16] > st_[(2*sk)*16 +: 16]) ? st_[(2*sk+1)*16 +: 16] : st_[(2*sk)*16 +: 16];
    end
    wire [15:0] smx_rd; reg [15:0] smx_q;
    wire [15:0] smx_new = (s1_f || s1_m > smx_rd) ? s1_m : smx_rd;
    wire px_rd = sxm && p1_v;                          // the first-pass cycle: read this row's max
    assign px_hold = sxm && (sxw || sa_v || sb_v || s1_v);
    sram_1r1w #(.W(16), .D(MAXBR), .MW(16)) u_smx (.clk(clk), .re(sb_v || px_rd), .ra(px_rd ? row32[15:0] : sb_r), .rd(smx_rd),
        .we(s1_v), .wa(s1_r), .wd(smx_new), .wm(1'b1));
    always @(posedge clk) begin
        sa_v <= !rst && sxw; sa_f <= sx_first; sa_r <= sx_row;
        if (sxw) for (si = 0; si < CPP; si = si + 1) sa_x[si*16 +: 16] <= (si < C) ? abs16p(sx_wd[si*16 +: 16]) : 16'd0;
        sb_v <= !rst && sa_v; sb_f <= sa_f; sb_r <= sa_r; if (sa_v) sb_m <= st_[15:0];
        s1_v <= !rst && sb_v; s1_f <= sb_f; s1_r <= sb_r; s1_m <= sb_m;
        if (p1_q) smx_q <= smx_rd;
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (sb_v && s1_v && sb_r == s1_r) $display("SXM_RMW_ERROR row=%0d", sb_r);
`endif

    wire rq_ready; wire [15:0] rq_scale; wire [22:0] rq_inv;
    wire rq_qv; wire [C*8-1:0] rq_q;
    rowquant #(.L(C), .GATE(1), .PIPE(1), .QD(1)) rq (   // P3: QD=1 results queued
        .clk(clk), .rst(rst),
        .p1_valid(p1_q2 && !sxm), .p1_last(last_q2), .x1(xrd_r), .ready(rq_ready), .scale(rq_scale), .inv(rq_inv),
        .px_v(p1_q2 && sxm), .px_m(smx_q),
        .p2_valid(q2_q2), .x2(xrd_r), .p2_last(last_q2), .nrow(), .q_valid(rq_qv), .q(rq_q)
    );

    // residual copy: rin -> the GEMM's rmem, layout (nb*MB+mb)*R + r
    wire rc_v = (state == ST_RC);
    wire mrg = (cfg_rcm === 1'b1) && (cfg_di >= cfg_do);
    wire rm_v = mrg && q2_v && (b < cfg_do);           // O1a: the residual is copied along in this second-pass cycle (back-end row qrow32, beat b)
    wire [31:0] rm_ra32 = qrow32 * cfg_do + b;
    wire [15:0] rc_ra = rm_v ? rm_ra32[15:0] : (rcm * R + rcr) * cfg_do + rcn;
    wire [C*16-1:0] r_wdata;
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_rin (.clk(clk), .re(rc_v || rm_v), .ra(rc_ra), .rd(r_wdata),
        .we(ri_we), .wa(ri_waddr), .wd(ri_wdata), .wm(1'b1));
    reg r_we; reg [15:0] r_waddr;
    always @(posedge clk) begin
        r_we <= !rst && (rc_v || rm_v);
        r_waddr <= rm_v ? ((b * cfg_mb + qcmb) * R + qci) : ((rcn * cfg_mb + rcm) * R + rcr);
    end

    wire g_done, g_busy;
    assign gw_ph = (state == ST_GW);
    wire g_start = (state == ST_GS) && (nback == 16'd0) && !wsp && !aw_we;   // start the GEMM after the back end has written everything and the last A write has landed
    wire c_rs_we = wsp && (qn == cfg_di);          // all quantized output of the back-end row is out: write rscale (one cycle)
    // P1: rowquant's second pass outputs C INT8 per cycle, written straight into the GEMM's A storage (wide word, word address = row-block base + beat index); qbuf and the S-byte write loop removed.
    reg aw_we; reg [15:0] aw_addr, aw_row, rbase; reg [C*8-1:0] aw_data;   // rbase = A word base of the row block of the back-end row
    always @(posedge clk) begin
        aw_we <= !rst && rq_qv; aw_addr <= rbase + qn; aw_row <= qci;
        if (rq_qv) aw_data <= rq_q;
    end
    genvar gs;
    wire [15:0] g_nblk = cfg_mb * cfg_do;
    // ---- GEMM bus: EXT_GEMM=0 internal instance, =1 provided by the external shared GEMM core ----
    assign gm_cfg_ks = cfg_ks;
    assign gm_cfg_mb = cfg_mb;
    assign gm_cfg_nb = cfg_do;
    assign gm_cfg_nblk = g_nblk;
    assign gm_cfg_shift1 = cfg_s1;
    assign gm_cfg_out8 = 1'b0;
    assign gm_cfg_int8 = (cfg_i8 === 1'b0) ? 1'b0 : 1'b1;
    assign gm_cfg_wsrc = cfg_wsrc;
    assign gm_cfg_wbase = cfg_wbase;
    assign gm_cfg_mbase = 16'd0;
    assign gm_cfg_rsrow = 1'b1;
    assign gm_aw_we = aw_we;
    assign gm_aw_row = aw_row;
    assign gm_aw_addr = aw_addr;
    assign gm_aw_data = aw_data;
    assign gm_cfg_gelu = 1'b0;
    assign gm_cfg_res = 1'b1;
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
    assign gm_s2_wdata = cfg_s2;
    assign gm_s_we = s_we;
    assign gm_s_waddr = s_waddr;
    assign gm_s_wdata = s_wdata;
    assign gm_m_we = m_we;
    assign gm_m_waddr = m_waddr;
    assign gm_m_wdata = m_wdata;
    assign gm_o_raddr = o_raddr;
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
            .o_rdata(o_rdata)
        );
    end else begin : G_EXT
        assign g_busy = gx_busy;
        assign g_done = gx_done;
        assign o_rdata = gx_o_rdata;
    end endgenerate

    always @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE; busy <= 0; done <= 0; cmb <= 0; ci <= 0; b <= 0; qn <= 0; kk <= 0; rbase <= 0;
            qcmb <= 0; qci <= 0; nfront <= 0; nback <= 0; infl <= 0; infl_up <= 0; wsp <= 0; rs_sc <= 0;
            rcn <= 0; rcm <= 0; rcr <= 0;
        end else begin
            if (rq_qv) qn <= qn + 1;
            infl_up <= 1'b0;
            infl <= infl + (infl_up ? 2'd1 : 2'd0) - ((q2_q2 && last_q2) ? 2'd1 : 2'd0);
            if (c_rs_we) begin                          // back-end row done: next back-end row
                wsp <= 1'b0; nback <= nback - 1;
                if (qci == R - 1) begin
                    qci <= 0;
                    if (qcmb == cfg_mb - 1) begin qcmb <= 0; rbase <= 0; end
                    else begin qcmb <= qcmb + 1; rbase <= rbase + cfg_di; end
                end else qci <= qci + 1;
            end
            case (state)
                ST_IDLE: if (start) begin
                    busy <= 1; done <= 0; cmb <= 0; ci <= 0; b <= 0; rcn <= 0; rcm <= 0; rcr <= 0; state <= mrg ? ST_SEL : ST_RC;
                    qcmb <= 0; qci <= 0; rbase <= 0; nfront <= cfg_mb * R; nback <= cfg_mb * R; wsp <= 0;
                end
                ST_RC: begin
                    if (rcr == R - 1) begin
                        rcr <= 0;
                        if (rcm == cfg_mb - 1) begin
                            rcm <= 0;
                            if (rcn == cfg_do - 1) begin rcn <= 0; state <= ST_SEL; end
                            else rcn <= rcn + 1;
                        end else rcm <= rcm + 1;
                    end else rcr <= rcr + 1;
                end
                ST_SEL: begin
                    b <= 0;
                    if (nback != 16'd0 && rq_ready && !wsp) begin qn <= 0; rs_sc <= rq_scale; wsp <= 1'b1; state <= ST_Q2; end
                    else if (nfront != 16'd0 && infl != 2'd2) begin infl_up <= 1'b1; state <= ST_P1; end
                    else if (nback == 16'd0 && !wsp) state <= ST_GS;
                end
                ST_P1: begin                                   // front-end row first pass (O1b: 1 cycle per row, only reads out this row's max for injection)
                    if (px_hold) ;
                    else if (b == cfg_di - 1 || sxm) begin
                        b <= 0; nfront <= nfront - 1; state <= ST_SEL;
                        if (ci == R - 1) begin ci <= 0; cmb <= cmb + 1; end else ci <= ci + 1;
                    end else b <= b + 1;
                end
                ST_Q2: begin                                   // back-end row second pass
                    if (b == cfg_di - 1) begin b <= 0; state <= ST_SEL; end
                    else b <= b + 1;
                end
                ST_GS: if (nback == 16'd0 && !wsp && !aw_we) state <= ST_GW;
                ST_GW: if (g_done) begin busy <= 0; done <= 1; state <= ST_IDLE; end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
