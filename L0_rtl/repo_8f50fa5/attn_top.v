`timescale 1ns/1ps
`include "sram_1r1w.v"
// Attention engine (single head, INT8 x INT8):  O = softmax(mask(Q K^T)) V
//   Stage 1: gemm_top5 computes Q[M,D] x K^T[D,N] (A = Q, weights = K^T INT8 via pass2), output INT16 (Q8 fixed-point scores) written to omem
//   Row-wise softmax: reads a row of scores from omem (C per cycle; key positions beyond cfg_nvalid[14:0] set to -32768 = mask; when cfg_nvalid[15] = 1 also a causal mask: keys > row index set to -32768), two passes (find max / table lookup + quantize),
//           giving INT8 probabilities q and the row's 1/Z = zm * 2^-ze. q is collected into a row, then written S bytes per cycle into A storage with the mapping "key n = kk*SK + p" (SK = S/2);
//           zm is written to the row's rscale, clamp(cfg_s2b + ze, 0, 31) to the row's shift2 (per row).
//   Stage 2: gemm_top5 computes P[M,N] x V[N,D] (weights = V INT8 via pass2), INT16 result in omem.
// Layout convention (the host / KV writer must load accordingly):
//   Q: A storage bank (s*R+i), address mb*KS1+kk = Q[mb*R+i][(s/2)*KS1+kk]   (two adjacent arrays s=2p,2p+1 hold the same copy)
//   K^T: weight source (SRAM/DRAM) address wbase1 + nb*KS1+kk, array 2p high nibble / 2p+1 low nibble (signed/unsigned) of K[nb*C+j][p*KS1+kk]
//   V:   weight source address wbase2 + nb*KS2+kk, split the same way, content V[kk*SK+p][nb*C+j]
//   mult table: stage 1 uses mmem[0..NB1-1] (column = key), stage 2 uses mmem[mbase2 ..] (column = head dim); stage-1 rscale / shift2 loaded by the host per row
//   Constraints: KS1 >= R, KS2 >= R (engine constraint Ks>=R), C a multiple of SK, cfg_nb1 = N/C, cfg_ks1 = D/SK, cfg_ks2 = N/SK, cfg_nb2 = D/C
module attn_top #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4,
    parameter AMAXD = 1024, parameter WMAXD = 256, parameter MAXNB = 64, parameter MAXBR = 1024,
    parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter SLAT = 1,
    parameter NMAX = 1024, parameter LUTFILE = "exp_lut.hex",
    parameter EXT_GEMM = 0
) (
    input clk, input rst,
    input [15:0] cfg_mb, input [15:0] cfg_ks1, input [15:0] cfg_nb1, input [15:0] cfg_ks2, input [15:0] cfg_nb2,
    input [15:0] cfg_nvalid,
    // R1: general mask (treated as 0 when unconnected (z), bit-identical to before). Key key is visible to query row q <=>
    //   key < nvalid  and  not in [cfg_mlo, cfg_mhi) (e.g. a zero-padded hole after a prefix)  and  (non-causal or key < cfg_npre or key <= q + cfg_qoff)
    //   cfg_npre = length of the always-visible prefix (bidirectional prefix + causal suffix); cfg_qoff = start position of the query rows within the key sequence (when the queries are a suffix)
    input [15:0] cfg_npre, input [15:0] cfg_qoff, input [15:0] cfg_mlo, input [15:0] cfg_mhi,
    input [4:0] cfg_s1a, input [4:0] cfg_s1b, input [4:0] cfg_s2b,
    input [31:0] cfg_wbase1, input [31:0] cfg_wbase2, input [15:0] cfg_mbase2,
    input cfg_wsrc,
    input cfg_p14,   // N1b: 1 = 14-bit softmax probabilities (two 7-bit planes, needs S >= 4); unconnected = 0 (original 7-bit probabilities)
    input cfg_afz,   // R3b-2: 1 = fused softmax first pass: the row max is accumulated directly on the QK^T GEMM output stream (after masking), only the second pass runs after the GEMM (rows back to back); unconnected = 0 (unchanged)
    input gx_ow_we, input [19:0] gx_ow_wa, input [C*16-1:0] gx_ow_wd,   // R3b-2: output write stream of the shared GEMM (EXT_GEMM=1)
    output gm_cfg_p14,
    input start, output reg busy, output reg done,
    output pv_ph,   // O1b: 1 = the P x V GEMM is running (the shared GEMM output stream is then the attention output)
    input a_we, input [15:0] a_wsel, input [15:0] a_waddr, input [7:0] a_wdata,
    input x_aw_we, input [15:0] x_aw_row, input [15:0] x_aw_addr, input [C*8-1:0] x_aw_data,   // P1: kv_prep's wide-word Q row write (merged into the GEMM's A write port)
    input d_we, input [31:0] d_waddr, input [S*C*4-1:0] d_wdata,
    input s_we, input [31:0] s_waddr, input [S*C*4-1:0] s_wdata,
    input rs_we, input [15:0] rs_waddr, input [15:0] rs_wdata,
    input s2_we, input [15:0] s2_waddr, input [4:0] s2_wdata,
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
    localparam SK4 = (S >= 4) ? S / 4 : 1;
    // N1b (P14): a stage-2 A row is arranged "in groups of SK elements: first SK4 = high 7 bits of these SK4 keys, next SK4 = low 7 bits of the same keys" (length 2N),
    //   softmax C keys per cycle -> 2 A words; the second pass issues every other cycle. GEMM stage 2 K loop is 2 * cfg_ks2 (weight layout unchanged, see gemm_top5).
    //   Output scaling (q14 . V) * zm * 2^-ze same as before, only the full scale of q changes from 127 to 16383 (the compiler folds 127/16383 into mult / s1b).
    wire p14 = (S >= 4) && (cfg_p14 === 1'b1);
    reg tg;

    // ---------------- state machine ----------------
    // P3: softmax batch streaming: nbt rows per batch (<= NTB); first pass over the whole batch (row max, stored by in-batch index), then second pass row by row (waiting for that row's max);
    //   the output side writes A storage directly by (row, cycle) count; 1/Z comes from softmax's pipelined divider in row order, the output side writes rscale / shift2 by row index.
    localparam ST_IDLE = 0, ST_G1S = 1, ST_G1W = 2, ST_BI = 3, ST_P1 = 4, ST_P2 = 5, ST_PW = 6, ST_ZW = 7, ST_G2S = 9, ST_G2W = 10;
    wire afz = (cfg_afz === 1'b1);
    assign pv_ph = (state == ST_G2W);
    reg [3:0] zw_cnt;
    localparam NTB = 16, LTB = 4;
    reg [3:0]  state;
    reg [15:0] cmb, ci, cnb;
    reg [15:0] bcmb, bci, rr, brr;          // batch first row (row block, in-block row), rows issued, batch first row index
    reg [LTB:0] nbt, j;
    reg [15:0] zm_r; reg [5:0] ze_r;
    wire ph2 = (state == ST_G2S) || (state == ST_G2W);
    wire [15:0] nrows = cfg_mb * R;
    wire [NTB-1:0] sm_vr;
    wire p2_iss = (state == ST_P2) && (afz || sm_vr[j[LTB-1:0]]) && !(p14 && tg);
    wire iss = (state == ST_P1) || p2_iss;

    // ---------------- gemm ----------------
    wire g_done, g_busy;
    wire g_start = (state == ST_G1S) || ((state == ST_G2S) && !aw_we);   // start the second GEMM after the last A write
    wire [15:0] g_ks   = ph2 ? cfg_ks2 : cfg_ks1;
    wire [15:0] g_nb   = ph2 ? cfg_nb2 : cfg_nb1;
    wire [15:0] g_nblk = cfg_mb * g_nb;
    wire [4:0]  g_s1   = ph2 ? cfg_s1b : cfg_s1a;
    wire [31:0] g_wb   = ph2 ? cfg_wbase2 : cfg_wbase1;
    wire [15:0] g_mb   = ph2 ? cfg_mbase2 : 16'd0;

    // controller writes A / rscale / shift2
    reg c_rs_we; reg [15:0] c_rs_addr, zrow;
    wire z_valid; wire [15:0] z_m; wire [5:0] z_e;
    always @(posedge clk) begin
        c_rs_we <= !rst && z_valid; c_rs_addr <= zrow;
        if (z_valid) begin zm_r <= z_m; ze_r <= z_e; end
        if (rst || state == ST_IDLE) zrow <= 0; else if (z_valid) zrow <= zrow + 1;
    end
    wire [6:0] s2sum = {1'b0, ze_r} + {2'b0, cfg_s2b};
    wire [4:0] c_s2 = (s2sum > 7'd31) ? 5'd31 : s2sum[4:0];
    reg aw_we; reg [15:0] aw_addr, aw_row; reg [C*8-1:0] aw_data;   // P1: see after softmax
    // controller reads omem (scores); host reads when idle
    wire [31:0] c_oraddr32 = (cnb * cfg_mb + cmb) * R + ci;
    wire [15:0] g_oraddr = busy ? c_oraddr32[15:0] : o_raddr;
    wire [C*16-1:0] g_odata;
    wire ow_we; wire [19:0] ow_wa; wire [C*16-1:0] ow_wd;   // R3b-2: GEMM output write stream
    assign o_rdata = g_odata;

    // ---- GEMM bus: EXT_GEMM=0 internal instance, =1 provided by the external shared GEMM core ----
    assign gm_cfg_ks = g_ks;
    assign gm_cfg_p14 = ph2 && p14;
    assign gm_cfg_mb = cfg_mb;
    assign gm_cfg_nb = g_nb;
    assign gm_cfg_nblk = g_nblk;
    assign gm_cfg_shift1 = g_s1;
    assign gm_cfg_out8 = 1'b0;
    assign gm_cfg_int8 = 1'b1;
    assign gm_cfg_wsrc = cfg_wsrc;
    assign gm_cfg_wbase = g_wb;
    assign gm_cfg_mbase = g_mb;
    assign gm_cfg_rsrow = 1'b1;
    assign gm_aw_we = aw_we | x_aw_we;
    assign gm_aw_row = x_aw_we ? x_aw_row : aw_row;
    assign gm_aw_addr = x_aw_we ? x_aw_addr : aw_addr;
    assign gm_aw_data = x_aw_we ? x_aw_data : aw_data;
    assign gm_cfg_gelu = 1'b0;
    assign gm_cfg_res = 1'b0;
    assign gm_start = g_start;
    assign gm_a_we = a_we;
    assign gm_a_wsel = a_wsel;
    assign gm_a_waddr = a_waddr;
    assign gm_a_wdata = a_wdata;
    assign gm_d_we = d_we;
    assign gm_d_waddr = d_waddr;
    assign gm_d_wdata = d_wdata;
    assign gm_r_we = 1'b0;
    assign gm_r_waddr = 16'd0;
    assign gm_r_wdata = {C*16{1'b0}};
    assign gm_rs_we = rs_we | c_rs_we;
    assign gm_rs_waddr = c_rs_we ? c_rs_addr : rs_waddr;
    assign gm_rs_wdata = c_rs_we ? zm_r : rs_wdata;
    assign gm_s2_we = s2_we | c_rs_we;
    assign gm_s2_waddr = c_rs_we ? c_rs_addr : s2_waddr;
    assign gm_s2_wdata = c_rs_we ? c_s2 : s2_wdata;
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
            .cfg_p14(gm_cfg_p14),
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
            .o_rdata(g_odata),
            .ow_we(ow_we), .ow_wa(ow_wa), .ow_wd(ow_wd)
        );
    end else begin : G_EXT
        assign g_busy = gx_busy;
        assign g_done = gx_done;
        assign g_odata = gx_o_rdata;
        assign ow_we = gx_ow_we; assign ow_wa = gx_ow_wa; assign ow_wd = gx_ow_wd;
    end endgenerate

    // ---------------- softmax ----------------
    wire last_beat = (cnb == cfg_nb1 - 1);
    // omem synchronous read: score data one cycle after the address; softmax valid / last / mask position / row index delayed one cycle to match
    reg p1_valid, p2_valid, last_q; reg [15:0] cnb_q; reg [31:0] qrow_q; reg [LTB-1:0] j_q, j_q2;
    always @(posedge clk) begin
        if (rst) begin p1_valid <= 0; p2_valid <= 0; last_q <= 0; cnb_q <= 0; end
        else begin p1_valid <= (state == ST_P1); p2_valid <= p2_iss; last_q <= last_beat; cnb_q <= cnb; end
        qrow_q <= cmb * R + ci; j_q <= j[LTB-1:0]; j_q2 <= j_q;
    end
    wire q_valid; wire [C*8-1:0] q; wire [C*16-1:0] q14;
    wire [C*16-1:0] xm;
    // R1: mask config (z -> 0), registered once (config does not change while busy)
    reg [31:0] npre_r, qoff_r, mlo_r, mhi_r;
    always @(posedge clk) begin
        npre_r <= (^cfg_npre === 1'bx) ? 32'd0 : {16'd0, cfg_npre};
        qoff_r <= (^cfg_qoff === 1'bx) ? 32'd0 : {16'd0, cfg_qoff};
        mlo_r  <= (^cfg_mlo  === 1'bx) ? 32'd0 : {16'd0, cfg_mlo};
        mhi_r  <= (^cfg_mhi  === 1'bx) ? 32'd0 : {16'd0, cfg_mhi};
    end
    genvar gj;
    generate
        for (gj = 0; gj < C; gj = gj + 1) begin : MSK
            wire [31:0] key = cnb_q * C + gj;
            // cfg_nvalid[15] = 1: causal mask (row qrow sees only keys 0..qrow); [14:0] = number of valid keys
            assign xm[gj*16 +: 16] = ((key >= {17'd0, cfg_nvalid[14:0]}) || (key >= mlo_r && key < mhi_r) ||
                                      (cfg_nvalid[15] && key >= npre_r && key > qrow_q + qoff_r)) ? 16'h8000 : g_odata[gj*16 +: 16];
        end
    endgenerate
    // T1e-3: masked scores registered once (updated only on valid cycles) before softmax; softmax uses PIPE=1, GATE=1; P3: batch mode QD=2
    reg p1v_r, p2v_r, last_r; reg [C*16-1:0] xm_r;
    always @(posedge clk) begin
        if (rst) begin p1v_r <= 0; p2v_r <= 0; last_r <= 0; end
        else begin p1v_r <= p1_valid; p2v_r <= p2_valid; last_r <= last_q; end
        if (p1_valid || p2_valid) xm_r <= xm;
    end

    // ---------------- R3b-2: fused softmax first pass (cfg_afz) ----------------
    // QK^T output stream: column block nb outer (key nb*C + j), row ro = mb*R + r inner. After masking (same as MSK below) take the max of this word; row max read-modify-write (a row repeats every nrows cycles, requires nrows >= 2)
    reg [15:0] os_ro, os_nb, nr1;
    always @(posedge clk) nr1 <= cfg_mb * R - 16'd1;
    wire os_on = afz && ow_we && (state == ST_G1W);
    always @(posedge clk) begin
        if (rst || state == ST_G1S) begin os_ro <= 0; os_nb <= 0; end
        else if (os_on) begin
            if (os_ro == nr1) begin os_ro <= 0; os_nb <= os_nb + 16'd1; end else os_ro <= os_ro + 16'd1;
        end
    end
    reg fa_v, fa_f, fb_v, fb_f, f1_v, f1_f; reg [15:0] fa_r, fb_r, f1_r; reg signed [15:0] fb_m, f1_m;
    reg [C*16-1:0] fa_x;
    genvar gf;
    for (gf = 0; gf < C; gf = gf + 1) begin : FMS
        wire [31:0] key = os_nb * C + gf;
        wire msk = (key >= {17'd0, cfg_nvalid[14:0]}) || (key >= mlo_r && key < mhi_r) ||
                   (cfg_nvalid[15] && key >= npre_r && key > {16'd0, os_ro} + qoff_r);
        always @(posedge clk) if (os_on) fa_x[gf*16 +: 16] <= msk ? 16'h8000 : ow_wd[gf*16 +: 16];
    end
    localparam CPF = (C <= 1) ? 1 : (1 << $clog2(C));
    reg [CPF*16-1:0] ft; integer fl, fk;
    always @* begin
        ft = {CPF{16'h8000}};
        ft[C*16-1:0] = fa_x;
        for (fl = CPF / 2; fl >= 1; fl = fl / 2)
            for (fk = 0; fk < fl; fk = fk + 1)
                ft[fk*16 +: 16] = ($signed(ft[(2*fk+1)*16 +: 16]) > $signed(ft[(2*fk)*16 +: 16])) ? ft[(2*fk+1)*16 +: 16] : ft[(2*fk)*16 +: 16];
    end
    wire [15:0] rmx_rd; reg signed [15:0] rmx_q;
    wire signed [15:0] rmx_new = (f1_f || $signed(f1_m) > $signed(rmx_rd)) ? f1_m : $signed(rmx_rd);
    wire zp_re = afz && p2_iss;                                   // second pass: read this row's max in the same cycle as omem
    sram_1r1w #(.W(16), .D(MAXBR), .MW(16)) u_rmx (.clk(clk), .re(fb_v || zp_re), .ra(zp_re ? (cmb * R + ci) : fb_r), .rd(rmx_rd),
        .we(f1_v), .wa(f1_r), .wd(rmx_new), .wm(1'b1));
    always @(posedge clk) begin
        fa_v <= !rst && os_on; fa_f <= (os_nb == 16'd0); fa_r <= os_ro;
        fb_v <= !rst && fa_v; fb_f <= fa_f; fb_r <= fa_r; if (fa_v) fb_m <= $signed(ft[15:0]);
        f1_v <= !rst && fb_v; f1_f <= fb_f; f1_r <= fb_r; f1_m <= fb_m;
        if (p2_valid) rmx_q <= $signed(rmx_rd);                    // enters softmax in the same cycle as xm_r
    end
`ifndef SYNTHESIS
    always @(posedge clk) if (afz && fb_v && f1_v && fb_r == f1_r) $display("AFZ_RMW_ERROR row=%0d", fb_r);
    always @(posedge clk) if (os_on && ow_wa != os_nb * (nr1 + 1) + os_ro) $display("AFZ_ORDER_ERROR wa=%0d", ow_wa);
`endif
    softmax #(.L(C), .LUTFILE(LUTFILE), .GATE(1), .PIPE(1), .QD(2), .NT(NTB)) sm (
        .clk(clk), .rst(rst),
        .p1_valid(p1v_r), .p1_last(last_r), .x1(xm_r), .m_ready(), .mout(),
        .p2_valid(p2v_r), .p2_last(last_r), .x2(xm_r), .q_valid(q_valid), .q(q),
        .zready(), .zm(), .ze(),
        .bclr(state == ST_BI), .p2_tag(j_q2), .vrdy(sm_vr), .z_valid(z_valid), .z_m(z_m), .z_e(z_e), .q14(q14),
        .mx_en(afz), .mx_ext(rmx_q)
    );
    // output side: second pass writes C probabilities per cycle directly to A storage (row = in-block row index, word address = row-block base + cycle index)
    // N1b (P14): C keys per cycle -> 2C bytes (arranged in the groups above); first word written first, the second the next cycle
    wire [2*C*8-1:0] blk14;
    genvar gp;
    generate
        for (gp = 0; gp < 2 * C; gp = gp + 1) begin : P14B
            localparam integer GG = gp / SK, WW = gp % SK;
            localparam integer KI = GG * SK4 + ((WW < SK4) ? WW : WW - SK4);
            assign blk14[gp*8 +: 8] = (WW < SK4) ? {1'b0, q14[KI*16 + 7 +: 7]} : {1'b0, q14[KI*16 +: 7]};
        end
    endgenerate
    reg [15:0] oq, ori, obase;
    reg pend; reg [C*8-1:0] pdat;
    always @(posedge clk) begin
        aw_we <= !rst && (q_valid || pend);
        pend <= !rst && q_valid && p14;
        if (q_valid) begin
            aw_addr <= obase + (p14 ? {oq[14:0], 1'b0} : oq); aw_row <= ori;
            aw_data <= p14 ? blk14[C*8-1:0] : q;
            pdat <= blk14[2*C*8-1:C*8];
        end else if (pend) begin
            aw_addr <= aw_addr + 16'd1; aw_data <= pdat;
        end
        if (rst || state == ST_IDLE) tg <= 1'b0; else if (state == ST_P2) tg <= ~tg;
        if (rst || state == ST_IDLE) begin oq <= 0; ori <= 0; obase <= 0; end
        else if (q_valid) begin
            if (oq == cfg_nb1 - 1) begin
                oq <= 0;
                if (ori == R - 1) begin ori <= 0; obase <= obase + (p14 ? {cfg_nb1[14:0], 1'b0} : cfg_nb1); end else ori <= ori + 1;
            end else oq <= oq + 1;
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE; busy <= 0; done <= 0; cmb <= 0; ci <= 0; cnb <= 0; bcmb <= 0; bci <= 0; rr <= 0; brr <= 0; nbt <= 0; j <= 0;
        end else begin
            case (state)
                ST_IDLE: if (start) begin busy <= 1; done <= 0; state <= ST_G1S; end
                ST_G1S: state <= ST_G1W;
                ST_G1W: if (g_done) begin cmb <= 0; ci <= 0; cnb <= 0; bcmb <= 0; bci <= 0; rr <= 0; brr <= 0; j <= 0; zw_cnt <= 4'd12; state <= afz ? ST_ZW : ST_BI; end
                ST_ZW: if (zw_cnt == 4'd0) state <= ST_P2; else zw_cnt <= zw_cnt - 4'd1;   // R3b-2: wait for the row-max pipeline to finish writing
                ST_P2: if (afz) begin                          // R3b-2: second pass only, rows back to back
                    if (p2_iss) begin
                        if (last_beat) begin
                            cnb <= 0; rr <= rr + 1;
                            if (ci == R - 1) begin ci <= 0; cmb <= cmb + 1; end else ci <= ci + 1;
                            if (rr == nrows - 1) state <= ST_PW;
                        end else cnb <= cnb + 1;
                    end
                end else if (iss) begin
                    if (last_beat) begin
                        cnb <= 0;
                        if (j == nbt - 1 && state == ST_P1) begin cmb <= bcmb; ci <= bci; rr <= brr; j <= 0; state <= ST_P2; end
                        else begin
                            j <= j + 1'b1; rr <= rr + 1;
                            if (ci == R - 1) begin ci <= 0; cmb <= cmb + 1; end else ci <= ci + 1;
                            if (j == nbt - 1) state <= ST_PW;
                        end
                    end else cnb <= cnb + 1;
                end
                ST_BI: begin                                   // new batch: set batch size, clear the table (bclr), back to the batch first row
                    nbt <= (nrows - brr < NTB) ? (nrows - brr) : NTB;
                    cmb <= bcmb; ci <= bci; rr <= brr; cnb <= 0; j <= 0; state <= ST_P1;
                end
                ST_P1: if (iss) begin
                    if (last_beat) begin
                        cnb <= 0;
                        if (j == nbt - 1 && state == ST_P1) begin cmb <= bcmb; ci <= bci; rr <= brr; j <= 0; state <= ST_P2; end
                        else begin
                            j <= j + 1'b1; rr <= rr + 1;
                            if (ci == R - 1) begin ci <= 0; cmb <= cmb + 1; end else ci <= ci + 1;
                            if (j == nbt - 1) state <= ST_PW;
                        end
                    end else cnb <= cnb + 1;
                end
                ST_PW: if (zrow == rr && !c_rs_we) begin        // all 1/Z of this batch written (probabilities written long ago)
                    bcmb <= cmb; bci <= ci; brr <= rr;
                    state <= (rr == nrows) ? ST_G2S : ST_BI;
                end
                ST_G2S: if (!aw_we) state <= ST_G2W;
                ST_G2W: if (g_done) begin busy <= 0; done <= 1; state <= ST_IDLE; end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
