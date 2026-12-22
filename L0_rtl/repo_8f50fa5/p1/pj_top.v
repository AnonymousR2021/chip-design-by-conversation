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
    input [4:0] cfg_s2, input [4:0] cfg_s1, input [31:0] cfg_wbase, input cfg_wsrc,
    input start, output reg busy, output reg done,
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

    localparam ST_IDLE = 0, ST_RC = 1, ST_P1 = 2, ST_P1W = 3, ST_Q2 = 4, ST_Q2W = 5,
               ST_WS = 6, ST_WR = 7, ST_GS = 8, ST_GW = 9;
    reg [3:0]  state;
    reg [15:0] cmb, ci, b, qn, kk, rcn, rcm, rcr;

    wire [31:0] row32 = cmb * R + ci;
    wire [31:0] xaddr = row32 * cfg_di + b;
    wire p1_v = (state == ST_P1), q2_v = (state == ST_Q2);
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
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_x (.clk(clk), .re(p1_v || q2_v), .ra(xaddr[15:0]), .rd(xrd),
        .we(x_we), .wa(x_waddr), .wd(x_wdata), .wm(1'b1));

    wire rq_ready; wire [15:0] rq_scale; wire [22:0] rq_inv;
    wire rq_qv; wire [C*8-1:0] rq_q;
    rowquant #(.L(C), .GATE(1), .PIPE(1)) rq (   // T1d-2: GATE=1 (results and cycles unchanged)
        .clk(clk), .rst(rst),
        .p1_valid(p1_q2), .p1_last(last_q2), .x1(xrd_r), .ready(rq_ready), .scale(rq_scale), .inv(rq_inv),
        .p2_valid(q2_q2), .x2(xrd_r), .q_valid(rq_qv), .q(rq_q)
    );

    // residual copy: rin -> the GEMM's rmem, layout (nb*MB+mb)*R + r
    wire rc_v = (state == ST_RC);
    wire [15:0] rc_ra = (rcm * R + rcr) * cfg_do + rcn;
    wire [C*16-1:0] r_wdata;
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_rin (.clk(clk), .re(rc_v), .ra(rc_ra), .rd(r_wdata),
        .we(ri_we), .wa(ri_waddr), .wd(ri_wdata), .wm(1'b1));
    reg r_we; reg [15:0] r_waddr;
    always @(posedge clk) begin r_we <= !rst && rc_v; r_waddr <= (rcn * cfg_mb + rcm) * R + rcr; end

    wire g_done, g_busy;
    wire g_start = (state == ST_GS) && !aw_we;    // start the GEMM after the last A write
    wire c_rs_we = (state == ST_WS);
    // P1: rowquant's second pass outputs C INT8 per cycle, written straight into the GEMM's A storage (wide word, word address = row-block base + beat index); qbuf and the S-byte write loop removed.
    reg aw_we; reg [15:0] aw_addr, aw_row, rbase; reg [C*8-1:0] aw_data;
    always @(posedge clk) begin
        aw_we <= !rst && rq_qv; aw_addr <= rbase + qn; aw_row <= ci;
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
    assign gm_cfg_int8 = 1'b1;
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
    assign gm_rs_waddr = row32[15:0];
    assign gm_rs_wdata = rq_scale;
    assign gm_s2_we = c_rs_we;
    assign gm_s2_waddr = row32[15:0];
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
            rcn <= 0; rcm <= 0; rcr <= 0;
        end else begin
            if (rq_qv) qn <= qn + 1;
            case (state)
                ST_IDLE: if (start) begin
                    busy <= 1; done <= 0; cmb <= 0; ci <= 0; b <= 0; rcn <= 0; rcm <= 0; rcr <= 0; state <= ST_RC;
                end
                ST_RC: begin
                    if (rcr == R - 1) begin
                        rcr <= 0;
                        if (rcm == cfg_mb - 1) begin
                            rcm <= 0;
                            if (rcn == cfg_do - 1) begin rcn <= 0; state <= ST_P1; end
                            else rcn <= rcn + 1;
                        end else rcm <= rcm + 1;
                    end else rcr <= rcr + 1;
                end
                ST_P1: begin
                    if (b == cfg_di - 1) begin b <= 0; state <= ST_P1W; end
                    else b <= b + 1;
                end
                ST_P1W: if (rq_ready && !p1_q && !p1_q2) begin b <= 0; qn <= 0; state <= ST_Q2; end
                ST_Q2: begin
                    if (b == cfg_di - 1) begin b <= 0; state <= ST_Q2W; end
                    else b <= b + 1;
                end
                ST_Q2W: if (qn == cfg_di) state <= ST_WS;
                ST_WS: begin
                    b <= 0;
                    if (ci == R - 1) begin
                        ci <= 0;
                        if (cmb == cfg_mb - 1) begin cmb <= 0; rbase <= 0; state <= ST_GS; end
                        else begin cmb <= cmb + 1; rbase <= rbase + cfg_di; state <= ST_P1; end
                    end else begin ci <= ci + 1; state <= ST_P1; end
                end
                ST_GS: if (!aw_we) state <= ST_GW;
                ST_GW: if (g_done) begin busy <= 0; done <= 1; state <= ST_IDLE; end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
