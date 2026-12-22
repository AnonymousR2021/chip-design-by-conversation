`timescale 1ns/1ps
`include "sram_1r1w.v"
// "normalize + quantize + GEMM" unit of the first half of a layer (nq_top):
//   for M = MB*R token rows (INT16 residual stream, loaded by the host into xmem), row by row:
//     1. RMSNorm first pass (sum of squares -> rsqrt lookup), 2. RMSNorm second pass (reread x, multiply by rsqrt, gain g, bias b) -> INT16 y,
//        y also streams into rowquant's first pass (max|y| and inv) and is stored in ybuf;
//     3. rowquant second pass (reread ybuf) -> INT8 q, collected into a row;
//     4. scale (= max|y|) written to that row's rscale in the GEMM, the constant cfg_nq_s2 to that row's shift2;
//        q written S bytes per cycle into A storage with the mapping "k = kk*SK + p" (SK = S/2) (two adjacent arrays hold the same copy).
//   After all rows, start gemm_top5: Y8[M,Dm] x W[Dm,Nout] (INT8 weights pass2), INT16 result in omem.
// Layout: xmem[m*DB + b] = x[m][b*L .. b*L+L-1] (L = C, DB = Dm/L); gmem[b] / bmem[b] = beat b of the gain / bias;
//       weights: address wbase + nb*KS + kk, array 2p high nibble / 2p+1 low nibble, content W[kk*SK+p][nb*C+j]; KS = Dm/SK >= R.
module nq_top #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4,
    parameter AMAXD = 1024, parameter WMAXD = 256, parameter MAXNB = 64, parameter MAXBR = 1024,
    parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter SLAT = 1,
    parameter XDEPTH = 4096, parameter DBMAX = 256, parameter NMAX = 2048,
    parameter RNLUT = "rsqrt_lut.hex",
    parameter EXT_GEMM = 0
) (
    input clk, input rst,
    input [15:0] cfg_mb, input [15:0] cfg_db, input [15:0] cfg_ks, input [15:0] cfg_nbo,
    input cfg_i8,   // R2: 1 = INT8 weights (default, also INT8 when unconnected (z)); 0 = INT4 weights (K slice count S, cfg_ks = K/S, weight layout same as mlp_top)
    input [15:0] cfg_kc, input [31:0] cfg_epsk, input [4:0] cfg_sa, input [4:0] cfg_sg,
    input [4:0] cfg_nq_s2, input [4:0] cfg_s1, input [31:0] cfg_wbase, input cfg_wsrc,
    input cfg_out8, input [15:0] cfg_mbase,
    input cfg_skipv,    // P2: 1 = the normalize+quantize result of these rows is already in the GEMM's A storage (Q of the same layer just did it), start the GEMM directly (K / V projections)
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
    localparam SK = S / 2;

    // T1b: all five buffers are SRAM macros (synchronous read: address this cycle, data next cycle).
    //   The state machine still issues addresses per cycle; valid, last and write addresses into rmsnorm / rowquant / GEMM are one cycle later, aligned with the data.
    //   qbuf changed to C bytes per word (rowquant outputs exactly C bytes per cycle); reads take SK bytes within the word (requires C % SK == 0).

    // P3: inter-row pipelining. The front end (state) handles the two reads of x (rmsnorm first / second pass) and writes the normalized result into one slot of ybuf (2 slots);
    //   after issuing the second pass it moves on to the next row. The back end (qst), for each normalized row: wait for the rowquant queue head -> read the ybuf slot and quantize -> wide-word write to A -> write rscale.
    //   rowquant uses QD=1 (results queue in 2 slots); the front end starts a row's second pass only when fewer than 2 rows are in flight in rowquant, so at most 2 rows in flight.
    localparam ST_IDLE = 0, ST_N1 = 1, ST_N1W = 2, ST_N2 = 3, ST_NX = 4, ST_GS = 9, ST_GW = 10;
    localparam Q_IDLE = 0, Q_Q2 = 1, Q_Q2W = 2, Q_WS = 3;
    reg [3:0]  state; reg [1:0] qst;
    reg [15:0] cmb, ci, b, ycnt, qn, kk;
    reg        ydone, ys, ysw;                  // ys = ybuf slot of the front end's current row; ysw = slot of the row being written into ybuf
    reg [15:0] qcmb, qci, qb, rbase; reg qs;    // back end's current row
    reg [15:0] nleft;                           // rows the back end has not finished writing
    reg [15:0] rs_sc;                           // scale of the back end's current row (queue head, taken at the start of the second pass)
    reg [1:0]  infl;                            // rows in flight: +1 when a second pass starts, -1 when rowquant dequeues (<= 2, matching the ybuf slot count / rowquant queue depth)

    wire [31:0] row32 = cmb * R + ci;
    wire [31:0] qrow32 = qcmb * R + qci;
    wire [31:0] xaddr = row32 * cfg_db + b;
    wire n1_v = (state == ST_N1);
    wire n2_v = (state == ST_N2);
    wire q2_v = (qst == Q_Q2);
    reg n1_q, n2_q, q2_q, last_q, q2last_q;
    always @(posedge clk) begin
        n1_q <= !rst && n1_v; n2_q <= !rst && n2_v; q2_q <= !rst && q2_v;
        last_q <= (b == cfg_db - 1); q2last_q <= (qb == cfg_db - 1);
    end
    wire [C*16-1:0] xrd, grd, brd, yrd;
    sram_1r1w #(.W(C*16), .D(XDEPTH), .MW(C*16)) u_x (.clk(clk), .re(n1_v || n2_v), .ra(xaddr[15:0]), .rd(xrd),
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

    // ---------------- RMSNorm / rowquant ----------------
    wire rn_ready; wire [31:0] rn_rp; wire [4:0] rn_h;
    wire rn_yv; wire [C*16-1:0] rn_y;
    rmsnorm #(.L(L), .LUTFILE(RNLUT), .GATE(1), .PIPE(1), .CHSH(1)) rn (   // T1d-2: GATE=1 data registers updated only on valid cycles (results and cycles unchanged)
        .clk(clk), .rst(rst), .cfg_ln(1'b0), .cfg_kinv(32'd0), .cfg_ks(6'd0), .cfg_kc(cfg_kc), .cfg_epsk(cfg_epsk), .cfg_sa(cfg_sa), .cfg_sg(cfg_sg),
        .p1_valid(n1_q2), .p1_last(last_q2), .x1(xrd_r), .ready(rn_ready), .rp(rn_rp), .h(rn_h),
        .p2_valid(n2_q2), .x2(xrd_r), .g2(grd_r), .b2(brd_r), .y_valid(rn_yv), .y(rn_y),
        .cfg_chsh(chsh_en), .u1(urd_r), .u2(urd_r)
    );
    wire rq_ready; wire [15:0] rq_scale; wire [22:0] rq_inv;
    wire rq_qv; wire [C*8-1:0] rq_q;
    wire [1:0] rq_nrow;
    rowquant #(.L(L), .GATE(1), .PIPE(1), .QD(1)) rq (
        .clk(clk), .rst(rst),
        .p1_valid(rn_yv), .p1_last(ycnt == cfg_db - 1), .x1(rn_y), .ready(rq_ready), .scale(rq_scale), .inv(rq_inv),
        .p2_valid(q2_q2), .x2(yrd_r), .p2_last(q2last_q2), .nrow(rq_nrow), .q_valid(rq_qv), .q(rq_q)
    );
    // ybuf: 2 slots (slot index = top address bit); the front end writes slot ysw, the back end reads slot qs
    localparam LDB = $clog2(DBMAX);
    wire [15:0] y_ra = {qs, qb[LDB-1:0]}, y_wa = {ysw, ycnt[LDB-1:0]};   // slot index one bit above the beat index
    sram_1r1w #(.W(C*16), .D(2 * DBMAX), .MW(C*16)) u_y (.clk(clk), .re(q2_v), .ra(y_ra), .rd(yrd),
        .we(rn_yv), .wa(y_wa), .wd(rn_y), .wm(1'b1));
    // T1e-2: SRAM read data registered once (updated only on valid cycles, gating-friendly) before rmsnorm / rowquant; valid / last follow one cycle later.
    //   (T1e-1 synthesis: slowest path = SRAM read (~0.37 ns) straight into the first arithmetic stage)
    reg n1_q2, n2_q2, q2_q2, last_q2, q2last_q2; reg [C*16-1:0] xrd_r, grd_r, brd_r, yrd_r;
    always @(posedge clk) begin
        n1_q2 <= !rst && n1_q; n2_q2 <= !rst && n2_q; q2_q2 <= !rst && q2_q; last_q2 <= last_q; q2last_q2 <= q2last_q;
        if (n1_q || n2_q) xrd_r <= xrd;
        if (n2_q) begin grd_r <= grd; brd_r <= brd; end
        if (q2_q) yrd_r <= yrd;
    end

    // ---------------- GEMM ----------------
    wire g_done, g_busy;
    wire g_start = (state == ST_GS) && (nleft == 16'd0) && !aw_we;    // start the GEMM after the back end has written everything and the last A write has landed
    wire c_rs_we = (qst == Q_WS);
    // P1: rowquant's second pass outputs C INT8 per cycle, written straight into the GEMM's A storage (wide word, word address = row-block base + beat index); qbuf and the per-S-byte write loop removed.
    reg aw_we; reg [15:0] aw_addr, aw_row; reg [C*8-1:0] aw_data;
    always @(posedge clk) begin
        aw_we <= !rst && rq_qv; aw_addr <= rbase + qn; aw_row <= qci;
        if (rq_qv) aw_data <= rq_q;
    end
    wire [15:0] g_nblk = cfg_mb * cfg_nbo;
    // ---- GEMM bus: EXT_GEMM=0 internal instance, =1 provided by the external shared GEMM core ----
    assign gm_cfg_ks = cfg_ks;
    assign gm_cfg_mb = cfg_mb;
    assign gm_cfg_nb = cfg_nbo;
    assign gm_cfg_nblk = g_nblk;
    assign gm_cfg_shift1 = cfg_s1;
    assign gm_cfg_out8 = cfg_out8;
    assign gm_cfg_int8 = (cfg_i8 === 1'b0) ? 1'b0 : 1'b1;
    assign gm_cfg_wsrc = cfg_wsrc;
    assign gm_cfg_wbase = cfg_wbase;
    assign gm_cfg_mbase = cfg_mbase;
    assign gm_cfg_rsrow = 1'b1;
    assign gm_aw_we = aw_we;
    assign gm_aw_row = aw_row;
    assign gm_aw_addr = aw_addr;
    assign gm_aw_data = aw_data;
    assign gm_cfg_gelu = 1'b0;
    assign gm_cfg_res = 1'b0;
    assign gm_start = g_start;
    assign gm_a_we = 1'b0;
    assign gm_a_wsel = 16'd0;
    assign gm_a_waddr = 16'd0;
    assign gm_a_wdata = 8'd0;
    assign gm_d_we = d_we;
    assign gm_d_waddr = d_waddr;
    assign gm_d_wdata = d_wdata;
    assign gm_r_we = 1'b0;
    assign gm_r_waddr = 16'd0;
    assign gm_r_wdata = {C*16{1'b0}};
    assign gm_rs_we = c_rs_we;
    assign gm_rs_waddr = qrow32[15:0];
    assign gm_rs_wdata = rs_sc;
    assign gm_s2_we = c_rs_we;
    assign gm_s2_waddr = qrow32[15:0];
    assign gm_s2_wdata = cfg_nq_s2;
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
            state <= ST_IDLE; qst <= Q_IDLE; busy <= 0; done <= 0; cmb <= 0; ci <= 0; b <= 0; ycnt <= 0; qn <= 0; kk <= 0; ydone <= 0;
            ys <= 0; ysw <= 0; qcmb <= 0; qci <= 0; qb <= 0; qs <= 0; rbase <= 0; nleft <= 0; rs_sc <= 0; infl <= 0;
        end else begin
            if (rn_yv) begin
                ycnt <= ycnt + 1;
                if (ycnt == cfg_db - 1) ydone <= 1;
            end
            if (rq_qv) qn <= qn + 1;
            infl <= infl + ((state == ST_N1W && rn_ready && !n1_q && !n1_q2 && infl != 2'd2) ? 2'd1 : 2'd0) - ((q2_q2 && q2last_q2) ? 2'd1 : 2'd0);
            // ---------- front end: each row x read twice, normalized result into ybuf ----------
            case (state)
                ST_IDLE: if (start) begin
                    busy <= 1; done <= 0; cmb <= 0; ci <= 0; b <= 0; ys <= 0;
                    qcmb <= 0; qci <= 0; qs <= 0; rbase <= 0;
                    if (cfg_skipv) begin nleft <= 0; state <= ST_GS; end else begin nleft <= cfg_mb * R; state <= ST_N1; end   /* in standalone tests cfg_skipv is unconnected (z), so the else branch is taken */
                end
                ST_N1: begin
                    if (b == cfg_db - 1) begin b <= 0; state <= ST_N1W; end
                    else b <= b + 1;
                end
                // before the second pass starts: rmsnorm has finished this row's statistics (and it is not a ready left over from the previous row), rowquant has < 2 rows in flight
                ST_N1W: if (rn_ready && !n1_q && !n1_q2 && infl != 2'd2) begin b <= 0; ycnt <= 0; ydone <= 0; ysw <= ys; state <= ST_N2; end
                ST_N2: begin
                    if (b == cfg_db - 1) begin b <= 0; state <= ST_NX; end
                    else b <= b + 1;
                end
                ST_NX: begin                                 // this row's second pass fully issued: next row (the x read port is free)
                    ys <= ~ys;
                    if (ci == R - 1) begin
                        ci <= 0;
                        if (cmb == cfg_mb - 1) begin cmb <= 0; state <= ST_GS; end
                        else begin cmb <= cmb + 1; state <= ST_N1; end
                    end else begin ci <= ci + 1; state <= ST_N1; end
                end
                ST_GS: if (nleft == 16'd0 && !aw_we) state <= ST_GW;
                ST_GW: if (g_done) begin busy <= 0; done <= 1; state <= ST_IDLE; end
                default: state <= ST_IDLE;
            endcase
            // ---------- back end: quantize + write A + write rscale ----------
            case (qst)
                Q_IDLE: if (busy && nleft != 16'd0 && rq_ready && state != ST_IDLE) begin qb <= 0; qn <= 0; rs_sc <= rq_scale; qst <= Q_Q2; end
                Q_Q2: begin
                    if (qb == cfg_db - 1) begin qb <= 0; qst <= Q_Q2W; end
                    else qb <= qb + 1;
                end
                Q_Q2W: if (qn == cfg_db) qst <= Q_WS;
                Q_WS: begin
                    qs <= ~qs; nleft <= nleft - 1;
                    if (qci == R - 1) begin
                        qci <= 0;
                        if (qcmb == cfg_mb - 1) begin qcmb <= 0; rbase <= 0; end
                        else begin qcmb <= qcmb + 1; rbase <= rbase + cfg_db; end
                    end else qci <= qci + 1;
                    qst <= Q_IDLE;
                end
                default: qst <= Q_IDLE;
            endcase
        end
    end
endmodule
