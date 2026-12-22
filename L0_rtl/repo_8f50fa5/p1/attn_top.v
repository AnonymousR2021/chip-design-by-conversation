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
    input [4:0] cfg_s1a, input [4:0] cfg_s1b, input [4:0] cfg_s2b,
    input [31:0] cfg_wbase1, input [31:0] cfg_wbase2, input [15:0] cfg_mbase2,
    input cfg_wsrc,
    input start, output reg busy, output reg done,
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

    // ---------------- state machine ----------------
    localparam ST_IDLE = 0, ST_G1S = 1, ST_G1W = 2, ST_P1 = 3, ST_WM = 4, ST_P2 = 5, ST_WZ = 6,
               ST_WS = 7, ST_WR = 8, ST_G2S = 9, ST_G2W = 10, ST_P1D = 11, ST_P2D = 12;
    reg [3:0]  state;
    reg [15:0] cmb, ci, cnb, kk, qn;
    reg [15:0] zm_r; reg [5:0] ze_r;
    wire ph2 = (state == ST_G2S) || (state == ST_G2W);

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
    wire c_rs_we = (state == ST_WS);
    wire [15:0] c_rs_addr = cmb * R + ci;
    wire [6:0] s2sum = {1'b0, ze_r} + {2'b0, cfg_s2b};
    wire [4:0] c_s2 = (s2sum > 7'd31) ? 5'd31 : s2sum[4:0];
    reg aw_we; reg [15:0] aw_addr, aw_row, rbase; reg [C*8-1:0] aw_data;   // P1: see after softmax
    // controller reads omem (scores); host reads when idle
    wire [31:0] c_oraddr32 = (cnb * cfg_mb + cmb) * R + ci;
    wire [15:0] g_oraddr = busy ? c_oraddr32[15:0] : o_raddr;
    wire [C*16-1:0] g_odata;
    assign o_rdata = g_odata;

    // ---- GEMM bus: EXT_GEMM=0 internal instance, =1 provided by the external shared GEMM core ----
    assign gm_cfg_ks = g_ks;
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

    // ---------------- softmax ----------------
    wire last_beat = (cnb == cfg_nb1 - 1);
    // omem synchronous read: score data one cycle after the address; softmax valid / last / mask position delayed one cycle to match
    reg p1_valid, p2_valid, last_q; reg [15:0] cnb_q;
    always @(posedge clk) begin
        if (rst) begin p1_valid <= 0; p2_valid <= 0; last_q <= 0; cnb_q <= 0; end
        else begin p1_valid <= (state == ST_P1); p2_valid <= (state == ST_P2); last_q <= last_beat; cnb_q <= cnb; end
    end
    wire m_ready; wire signed [15:0] mout;
    wire q_valid; wire [C*8-1:0] q;
    wire zready; wire [15:0] zm; wire [5:0] ze;
    wire [C*16-1:0] xm;
    wire [31:0] qrow = cmb * R + ci;               // current softmax row = query token index
    genvar gj;
    generate
        for (gj = 0; gj < C; gj = gj + 1) begin : MSK
            wire [31:0] key = cnb_q * C + gj;
            // cfg_nvalid[15] = 1: causal mask (row qrow sees only keys 0..qrow); [14:0] = number of valid keys
            assign xm[gj*16 +: 16] = ((key >= {17'd0, cfg_nvalid[14:0]}) || (cfg_nvalid[15] && key > qrow)) ? 16'h8000 : g_odata[gj*16 +: 16];
        end
    endgenerate
    // T1e-3: masked scores registered once (updated only on valid cycles) before softmax; softmax uses PIPE=1 (max comparison tree + one more cycle, adder-tree sum), GATE=1.
    //   (T1e-2 synthesis: slowest path = state register -> mask compare -> softmax's L-way comparison chain -> running max, 416 MHz)
    reg p1v_r, p2v_r, last_r, p1v_rr; reg [C*16-1:0] xm_r;
    always @(posedge clk) begin
        if (rst) begin p1v_r <= 0; p2v_r <= 0; last_r <= 0; p1v_rr <= 0; end
        else begin p1v_r <= p1_valid; p2v_r <= p2_valid; last_r <= last_q; p1v_rr <= p1v_r; end
        if (p1_valid || p2_valid) xm_r <= xm;
    end
    softmax #(.L(C), .LUTFILE(LUTFILE), .GATE(1), .PIPE(1)) sm (
        .clk(clk), .rst(rst),
        .p1_valid(p1v_r), .p1_last(last_r), .x1(xm_r), .m_ready(m_ready), .mout(mout),
        .p2_valid(p2v_r), .p2_last(last_r), .x2(xm_r), .q_valid(q_valid), .q(q),
        .zready(zready), .zm(zm), .ze(ze)
    );
    // P1: softmax's second pass outputs C probabilities (INT8) per cycle, written straight into the GEMM's A storage (wide word, word address = row-block base + beat index); qbuf and the per-S-byte write loop removed.
    always @(posedge clk) begin
        aw_we <= !rst && q_valid; aw_addr <= rbase + qn; aw_row <= ci;
        if (q_valid) aw_data <= q;
    end


    always @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE; busy <= 0; done <= 0; cmb <= 0; ci <= 0; cnb <= 0; kk <= 0; qn <= 0; rbase <= 0;
            zm_r <= 0; ze_r <= 0;
        end else begin
            if (q_valid) qn <= qn + 1;
            case (state)
                ST_IDLE: if (start) begin busy <= 1; done <= 0; rbase <= 0; state <= ST_G1S; end
                ST_G1S: state <= ST_G1W;
                ST_G1W: if (g_done) begin cmb <= 0; ci <= 0; cnb <= 0; state <= ST_P1; end
                ST_P1: begin
                    if (last_beat) begin cnb <= 0; state <= ST_P1D; end
                    else cnb <= cnb + 1;
                end
                ST_P1D: state <= ST_WM;
                ST_P2D: state <= ST_WZ;
                ST_WM: if (m_ready && !p1v_r && !p1v_rr) begin /* while this row's last beat is still in the registers/softmax, m_ready belongs to the previous row */ state <= ST_P2; cnb <= 0; qn <= 0; end
                ST_P2: begin
                    if (last_beat) begin cnb <= 0; state <= ST_P2D; end
                    else cnb <= cnb + 1;
                end
                ST_WZ: if (zready && !p2v_r) begin /* before the second pass's first beat enters softmax, zready belongs to the previous row */ zm_r <= zm; ze_r <= ze; state <= ST_WS; end
                ST_WS: begin
                    cnb <= 0;
                    if (ci == R - 1) begin
                        ci <= 0;
                        if (cmb == cfg_mb - 1) begin cmb <= 0; rbase <= 0; state <= ST_G2S; end
                        else begin cmb <= cmb + 1; rbase <= rbase + cfg_nb1; state <= ST_P1; end
                    end else begin ci <= ci + 1; state <= ST_P1; end
                end
                ST_G2S: if (!aw_we) state <= ST_G2W;
                ST_G2W: if (g_done) begin busy <= 0; done <= 1; state <= ST_IDLE; end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
