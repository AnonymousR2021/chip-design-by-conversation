`timescale 1ns/1ps
// dec_core: decode engine (one token, batch = 1). Design notes: Docs "decode integration design notes".
//   Parts: mem_sys (shared DRAM / SRAM model, 7 read channels) + vec_unit (vector unit + vector scratch vmem) + gemv_g128 (per-channel mode)
//         + decode_attn (GQA, HG query heads share one KV head) + kv_wr (KV writer).
//   Read channels: 0 external (the test emulates a GEMM competing for bandwidth), 1 GEMV weights, 2 GEMV mult, 3 K, 4 K scale, 5 V, 6 kv_wr read-modify-write.
//   All intermediate data is in vmem (C INT16 per cycle, INT8 sign-extended); the host only loads parameters and issues commands.
// Command interface: first write parameter registers A[0..63] with a_we / a_idx / a_data, then issue a command with cmd_v + cmd_op; parameters must not change while busy.
//   op 1 VEC  : vec_unit sub-op a14 (0 RMSNORM 1 QUANT 2 ROPE 3 ACT_MUL 4 ADD 5 SAT8), parameters A[0..13]
//   op 2 GEMV : K = A15 INT8 from vmem[A0 ..] -> per-channel GEMV (weights from A17, storage A19; mult A20.. see below) -> vmem[A2 + block index]
//               rscale = sfile[A23], s1 = A21, shift = A22, INT8 weights = A20, output blocks A16, mult start A18 (DRAM, SPB beats per block)
//   op 3 KVW  : writes vmem[A0 ..] (K, A27 beats) and vmem[A1 ..] (V, A27 beats) into the KV cache at position t = A12, K scale = sfile[A23]
//               (K: A24 + t*nbd, K scale: A25, V: A26 + t*nbd, nbd = A27)
//   op 4 DATTN: HG query heads (q in vmem[A0 ..], head h beat b = A0 + h*nbd + b; sq = sfile[A23 + h]) attend over the first A3 tokens of the KV cache
//               m2 in vmem[A31 ..] (nbd beats), shifts A28 / A29 / A30; output written to vmem[A2 + h*nbd + b]
// Limitations (first version): S = 2 (so one KV beat DL = S*C/2 = C INT8 is exactly one vmem beat); GEMV's K is a multiple of C.
module dec_core #(
    parameter C = 4, parameter S = 2, parameter HG = 2,
    parameter LAT = 4, parameter THR = 1, parameter SLAT = 1, parameter FD = 32,     // FD >= LAT + 3 for full bandwidth
    parameter DDEPTH = 65536, parameter SDEPTH = 16384,
    parameter VD = 4096, parameter DMAX = 256, parameter LMAX = 1024,
    parameter RNLUT = "rsqrt_lut.hex", parameter EXPFILE = "dexp_lut.hex",
    parameter EXT_MEM = 0          // 1: no own mem_sys; read channels 1..6 and the KV write port go to the outside via x_* (shares storage with the GEMM inside layer_loop)
) (
    input clk, input rst,
    // host: storage write port, external read channel
    input dw_we, input [31:0] dw_addr, input [S*C*4-1:0] dw_data,
    input sw_we, input [31:0] sw_addr, input [S*C*4-1:0] sw_data,
    input n_v, input n_src, input [31:0] n_addr, output n_ready, output n_rs_v,
    // host: vmem / parameter table / sfile (only when idle)
    input hv_we, input [15:0] hv_waddr, input [C*16-1:0] hv_wdata,
    input [15:0] hv_raddr, output [C*16-1:0] hv_rdata,
    input pm_we, input [15:0] pm_waddr, input [C*16-1:0] pm_wdata,
    input cs_we, input [15:0] cs_waddr, input [C*16-1:0] cs_wdata,
    input sn_we, input [15:0] sn_waddr, input [C*16-1:0] sn_wdata,
    input lut_we, input [7:0] lut_waddr, input [15:0] lut_wdata,   // N1b-2: 16-bit table entries (8-bit mode uses the low 8 bits)
    input [15:0] hs_raddr, output [15:0] hs_rdata,
    // commands
    input a_we, input [5:0] a_idx, input [31:0] a_data,
    input cmd_v, input [2:0] cmd_op,
    output reg busy, output reg done,
    // external storage ports when EXT_MEM = 1 (channels 1..6 are bits 0..5 of x_*); inputs unused when EXT_MEM = 0
    output [5:0] x_rq_v, output [5:0] x_rq_src, output [6*32-1:0] x_rq_addr, input [5:0] x_rq_ready,
    input [5:0] x_rs_v, input [6*S*C*4-1:0] x_rs_d,
    output x_dw_we, output [31:0] x_dw_addr, output [S*C*4-1:0] x_dw_data,
    // prefill KV export parameters (layer_loop connects them to kv_prep): A[32] bit 0 = enable (reset 0), addresses same as KVW's A24 / A25 / A26
    output reg kvx_en, output [31:0] kvx_kb, output [31:0] kvx_ksb, output [31:0] kvx_vb
);
    localparam BW = S * C * 4;
    localparam DL = S * C / 2;
    localparam SPB = 4 / S;                       // beats per mult entry (C*16 bits)
    localparam SPT = BW / 16;                     // tokens per K-scale beat
    initial if (S != 2) begin $display("dec_core: the first version requires S = 2"); $finish; end

    // ---------------- parameter registers ----------------
    reg [31:0] A [0:63];
    always @(posedge clk) if (a_we) A[a_idx] <= a_data;
    always @(posedge clk) if (rst) kvx_en <= 1'b0; else if (a_we && a_idx == 6'd32) kvx_en <= a_data[0];
    // N1b-2: A[33] mode (reset 0): bit0 = RMSNORM per-channel shift (u table base A[34]), bit1 = 16-bit activation table, bit2 = 14-bit attention probabilities
    reg [2:0] dmode;
    always @(posedge clk) if (rst) dmode <= 3'd0; else if (a_we && a_idx == 6'd33) dmode <= a_data[2:0];
    wire [31:0] a0 = A[0], a1 = A[1], a2 = A[2], a3 = A[3], a4 = A[4], a5 = A[5], a6 = A[6], a7 = A[7], a8 = A[8], a9 = A[9], a10 = A[10], a11 = A[11], a12 = A[12], a13 = A[13], a14 = A[14], a15 = A[15], a16 = A[16], a17 = A[17], a18 = A[18], a19 = A[19], a20 = A[20], a21 = A[21], a22 = A[22], a23 = A[23], a24 = A[24], a25 = A[25], a26 = A[26], a27 = A[27], a28 = A[28], a29 = A[29], a30 = A[30], a31 = A[31];
    wire [15:0] a_nbd = a27[15:0];
    assign kvx_kb = a24; assign kvx_ksb = a25; assign kvx_vb = a26;

    // ---------------- control state ----------------
    localparam S_IDLE = 0, S_V_GO = 1, S_V_WT = 2,
               S_G_X = 3, S_G_XW = 4, S_G_GO = 5, S_G_WT = 6,
               S_K_GO = 7, S_K_RD = 8, S_K_OF = 9, S_K_WT = 10,
               S_L_GO = 11, S_L_W = 12, S_D_SQ = 13, S_D_GO = 14, S_D_WT = 15, S_FIN = 16;
    reg [4:0] state;
    reg [15:0] ci;                                // GEMV: x beat index; KVW: stream beat index (0..2nbd-1); DATTN load: beat index
    reg [15:0] lh, lb;                            // DATTN load: head, in-head beat (for the m2 part lb is the m2 beat index)
    reg d_lv, d_lq; reg [15:0] d_lh, d_lb;        // read stage of the DATTN load
    reg d_xv; reg [15:0] d_xi;                    // read stage of the GEMV x load

    // ---------------- selection of vmem external ports (vx read / vm write) ----------------
    wire [15:0] kv_ra = (ci < a_nbd) ? (a0[15:0] + ci) : (a1[15:0] + ci - a_nbd);
    wire [15:0] hgn = HG * a_nbd;                 // beats of q (HG heads, stored contiguously)
    wire [15:0] ld_ra = (ci < hgn) ? (a0[15:0] + ci) : (a31[15:0] + ci - hgn);
    wire [15:0] int_ra = (state == S_G_X) ? (a0[15:0] + ci) :
                         (state == S_K_RD || state == S_K_OF) ? kv_ra : ld_ra;
    wire use_int_ra = (state == S_G_X) || (state == S_K_RD) || (state == S_K_OF) || (state == S_L_GO);
    wire [15:0] vx_raddr = use_int_ra ? int_ra : hv_raddr;
    wire [C*16-1:0] vx_rdata;
    assign hv_rdata = vx_rdata;

    wire gv_yv; wire [15:0] gv_tile; wire [C*16-1:0] gv_y;
    wire da_ov; wire [7:0] da_oh; wire [15:0] da_ob; wire [DL*16-1:0] da_od;
    wire vm_we = busy ? (gv_yv || da_ov) : hv_we;
    wire [15:0] vm_waddr = busy ? (gv_yv ? (a2[15:0] + gv_tile) : (a2[15:0] + da_oh * a_nbd + da_ob)) : hv_waddr;
    wire [C*16-1:0] vm_wdata = busy ? (gv_yv ? gv_y : da_od) : hv_wdata;

    // sfile read port: GEMV's rscale / KVW's K scale / DATTN's sq
    wire [15:0] sc_raddr = !busy ? hs_raddr : (state == S_D_SQ) ? (a23[15:0] + lh) : a23[15:0];
    wire [15:0] sc_rdata;
    assign hs_rdata = sc_rdata;

    // low-byte packing of one vmem beat (INT8 sign-extended in 16-bit slots)
    wire [C*8-1:0] vx_b;
    genvar gb;
    generate for (gb = 0; gb < C; gb = gb + 1) begin : PKB
        assign vx_b[gb*8 +: 8] = vx_rdata[gb*16 +: 8];
    end endgenerate

    // ---------------- vec_unit ----------------
    reg vu_start; wire vu_busy, vu_done;
    vec_unit #(.L(C), .VD(VD), .RNLUT(RNLUT)) vu (
        .clk(clk), .rst(rst), .start(vu_start), .busy(vu_busy), .done(vu_done),
        .cfg_op(a14[2:0]), .cfg_src(a0[15:0]), .cfg_src2(a1[15:0]), .cfg_dst(a2[15:0]),
        .cfg_len(a3[15:0]), .cfg_seg(a4[15:0]), .cfg_pg(a5[15:0]), .cfg_pb(a6[15:0]), .cfg_kc(a7[15:0]),
        .cfg_epsk(a8), .cfg_sa(a9[4:0]), .cfg_sg(a10[4:0]), .cfg_sbase(a11[15:0]), .cfg_t(a12[15:0]), .cfg_gsh(a13[4:0]),
        .vm_we(vm_we), .vm_waddr(vm_waddr), .vm_wdata(vm_wdata),
        .vx_raddr(vx_raddr), .vx_rdata(vx_rdata),
        .pm_we(pm_we), .pm_waddr(pm_waddr), .pm_wdata(pm_wdata),
        .cs_we(cs_we), .cs_waddr(cs_waddr), .cs_wdata(cs_wdata),
        .sn_we(sn_we), .sn_waddr(sn_waddr), .sn_wdata(sn_wdata),
        .lut_we(lut_we), .lut_waddr(lut_waddr), .lut_wdata(lut_wdata),
        .sc_raddr(sc_raddr), .sc_rdata(sc_rdata),
        .vx_hold(busy && !use_int_ra), .cfg_chsh(dmode[0]), .cfg_pu(A[34][15:0]), .cfg_lut16(dmode[1]));              // while the decode engine is busy and not moving vmem, the external read port does not read (saves SRAM read energy)

    // ---------------- mem_sys: 7 read channels ----------------
    wire [6:0] rq_v, rq_src, rq_ready, rs_v;
    wire [7*32-1:0] rq_addr;
    wire [7*BW-1:0] rs_d;
    wire r1_v, r1_src, r2_v, r2_src, r3_v, r3_src, r4_v, r4_src, r5_v, r5_src, r6_v, r6_src;
    wire [31:0] r1_addr, r2_addr, r3_addr, r4_addr, r5_addr, r6_addr;
    assign rq_v = {r6_v, r5_v, r4_v, r3_v, r2_v, r1_v, n_v};
    assign rq_src = {r6_src, r5_src, r4_src, r3_src, r2_src, r1_src, n_src};
    assign rq_addr = {r6_addr, r5_addr, r4_addr, r3_addr, r2_addr, r1_addr, n_addr};
    wire kw_we; wire [31:0] kw_addr; wire [BW-1:0] kw_data;
    assign x_rq_v = rq_v[6:1];
    assign x_rq_src = rq_src[6:1];
    assign x_rq_addr = rq_addr[7*32-1:32];
    assign x_dw_we = kw_we;
    assign x_dw_addr = kw_addr;
    assign x_dw_data = kw_data;
    generate if (EXT_MEM == 0) begin : G_MEM
        assign n_ready = rq_ready[0];
        assign n_rs_v = rs_v[0];
        mem_sys #(.BW(BW), .NCH(7), .DDEPTH(DDEPTH), .LAT(LAT), .THR(THR), .SDEPTH(SDEPTH), .SLAT(SLAT)) msys (
            .clk(clk), .rst(rst),
            .dw_we(kw_we | dw_we), .dw_addr(kw_we ? kw_addr : dw_addr), .dw_data(kw_we ? kw_data : dw_data),
            .sw_we(sw_we), .sw_addr(sw_addr), .sw_data(sw_data),
            .rq_v(rq_v), .rq_src(rq_src), .rq_addr(rq_addr), .rq_ready(rq_ready),
            .rs_v(rs_v), .rs_d(rs_d));
    end else begin : G_XMEM
        assign n_ready = 1'b0;
        assign n_rs_v = 1'b0;
        assign rq_ready = {x_rq_ready, 1'b0};
        assign rs_v = {x_rs_v, 1'b0};
        assign rs_d = {x_rs_d, {BW{1'b0}}};
    end endgenerate

    // ---------------- GEMV (per-channel mode) ----------------
    reg g_start;
    wire gv_busy, gv_done;
    wire [15:0] g_kp = (a20[0] && S > 1) ? (S / 2) : S;
    wire [31:0] g_wcnt = a16[15:0] * (a15[15:0] / g_kp);
    wire [31:0] g_scnt = a16[15:0] * SPB;
    wire gw_valid, gw_ready, gs_valid, gs_ready;
    wire [BW-1:0] gw_data; wire [C*16-1:0] gs_data;
    ms_rd #(.BW(BW), .PK(1), .FD(FD)) rdw (
        .clk(clk), .rst(rst), .start(g_start), .cfg_base(a17), .cfg_cnt(g_wcnt), .cfg_src(a19[0]),
        .rq_v(r1_v), .rq_src(r1_src), .rq_addr(r1_addr), .rq_ready(rq_ready[1]),
        .rs_v(rs_v[1]), .rs_d(rs_d[BW +: BW]),
        .o_valid(gw_valid), .o_ready(gw_ready), .o_data(gw_data));
    ms_rd #(.BW(BW), .PK(SPB), .FD(FD)) rdm (
        .clk(clk), .rst(rst), .start(g_start), .cfg_base(a18), .cfg_cnt(g_scnt), .cfg_src(1'b0),
        .rq_v(r2_v), .rq_src(r2_src), .rq_addr(r2_addr), .rq_ready(rq_ready[2]),
        .rs_v(rs_v[2]), .rs_d(rs_d[2*BW +: BW]),
        .o_valid(gs_valid), .o_ready(gs_ready), .o_data(gs_data));
    gemv_g128 #(.NL(C), .S(S)) gv (
        .clk(clk), .rst(rst),
        .cfg_k(a15[15:0]), .cfg_glog2(4'd0), .cfg_nt(a16[15:0]), .cfg_rscale(sc_rdata), .cfg_shift(a22[5:0]),
        .cfg_int8(a20[0]), .cfg_pc(1'b1), .cfg_s1(a21[4:0]),
        .start(g_start), .busy(gv_busy), .done(gv_done),
        .x_we(1'b0), .x_waddr(16'd0), .x_wdata(8'd0), .xb_we(d_xv), .xb_addr(d_xi), .xb_data(vx_b),
        .w_valid(gw_valid), .w_ready(gw_ready), .w_data(gw_data),
        .s_valid(gs_valid), .s_ready(gs_ready), .s_data(gs_data),
        .y_valid(gv_yv), .y_tile(gv_tile), .y_data(gv_y));

    // ---------------- KV writer ----------------
    reg k_start;
    wire kw_busy, kw_done, wk_ready, wv_ready;
    wire k_of = (state == S_K_OF);
    wire wk_valid = k_of && (ci < a_nbd);
    wire wv_valid = k_of && (ci >= a_nbd);
    wire k_take = (wk_valid && wk_ready) || (wv_valid && wv_ready);
    kv_wr #(.BW(BW)) kw (
        .clk(clk), .rst(rst), .start(k_start), .busy(kw_busy), .done(kw_done),
        .cfg_kbase(a24), .cfg_vbase(a26), .cfg_ksbase(a25), .cfg_nbd(a_nbd), .cfg_t(a12[15:0]), .cfg_ks(sc_rdata),
        .k_valid(wk_valid), .k_ready(wk_ready), .k_data(vx_b), .v_valid(wv_valid), .v_ready(wv_ready), .v_data(vx_b),
        .rq_v(r6_v), .rq_src(r6_src), .rq_addr(r6_addr), .rq_ready(rq_ready[6]), .rs_v(rs_v[6]), .rs_d(rs_d[6*BW +: BW]),
        .w_we(kw_we), .w_addr(kw_addr), .w_data(kw_data));

    // ---------------- attention: K / K scale / V readers + K adapter + decode_attn ----------------
    reg d_start;
    wire da_busy, da_done;
    wire [15:0] d_l = a3[15:0];
    wire [31:0] d_kvcnt = d_l * a_nbd;
    wire [31:0] d_kscnt = (d_l + SPT - 1) / SPT;
    wire kd_valid, kd_ready, ks_valid, ks_ready, v_valid, v_ready;
    wire [BW-1:0] kd_data, ks_data, v_data;
    ms_rd #(.BW(BW), .PK(1), .FD(FD)) rdk (
        .clk(clk), .rst(rst), .start(d_start), .cfg_base(a24), .cfg_cnt(d_kvcnt), .cfg_src(1'b0),
        .rq_v(r3_v), .rq_src(r3_src), .rq_addr(r3_addr), .rq_ready(rq_ready[3]),
        .rs_v(rs_v[3]), .rs_d(rs_d[3*BW +: BW]),
        .o_valid(kd_valid), .o_ready(kd_ready), .o_data(kd_data));
    ms_rd #(.BW(BW), .PK(1), .FD(FD)) rdks (
        .clk(clk), .rst(rst), .start(d_start), .cfg_base(a25), .cfg_cnt(d_kscnt), .cfg_src(1'b0),
        .rq_v(r4_v), .rq_src(r4_src), .rq_addr(r4_addr), .rq_ready(rq_ready[4]),
        .rs_v(rs_v[4]), .rs_d(rs_d[4*BW +: BW]),
        .o_valid(ks_valid), .o_ready(ks_ready), .o_data(ks_data));
    ms_rd #(.BW(BW), .PK(1), .FD(FD)) rdv (
        .clk(clk), .rst(rst), .start(d_start), .cfg_base(a26), .cfg_cnt(d_kvcnt), .cfg_src(1'b0),
        .rq_v(r5_v), .rq_src(r5_src), .rq_addr(r5_addr), .rq_ready(rq_ready[5]),
        .rs_v(rs_v[5]), .rs_d(rs_d[5*BW +: BW]),
        .o_valid(v_valid), .o_ready(v_ready), .o_data(v_data));
    // K adapter (same as dam_tb): each token's scale cut as 16 bits out of the scale beat
    wire k_ready;
    reg [15:0] ab, at; reg [7:0] slot;
    wire k_valid = kd_valid && ks_valid;
    wire kfire = k_valid && k_ready;
    wire tok_end = kfire && (ab == a_nbd - 16'd1);
    assign kd_ready = k_ready && ks_valid;
    assign ks_ready = tok_end && (slot == SPT - 1 || at == d_l - 16'd1);
    wire [15:0] k_scale = ks_data[slot*16 +: 16];
    always @(posedge clk) begin
        if (rst || d_start) begin ab <= 0; at <= 0; slot <= 0; end
        else if (kfire) begin
            if (tok_end) begin
                ab <= 0; at <= at + 16'd1;
                slot <= (slot == SPT - 1) ? 8'd0 : slot + 8'd1;
            end else ab <= ab + 16'd1;
        end
    end
    // q / m2 loaded a full beat per cycle (read, then written the next cycle); sq one per head
    decode_attn #(.DL(DL), .HG(HG), .DMAX(DMAX), .LMAX(LMAX), .EXPFILE(EXPFILE)) da (
        .clk(clk), .rst(rst),
        .cfg_nbd(a_nbd), .cfg_l(d_l), .cfg_s1a(a28[4:0]), .cfg_s2q(a29[4:0]), .cfg_s1b(a30[4:0]),
        .start(d_start), .busy(da_busy), .done(da_done),
        .q_we(1'b0), .q_head(d_lv ? d_lh[7:0] : lh[7:0]), .q_addr(16'd0), .q_data(8'd0),
        .sq_we(state == S_D_SQ), .sq_head(lh[7:0]), .sq_data(sc_rdata),
        .m2_we(1'b0), .m2_addr(16'd0), .m2_data(16'd0),
        .qb_we(d_lv && d_lq), .m2b_we(d_lv && !d_lq), .b_beat(d_lb), .qb_data(vx_b), .m2b_data(vx_rdata),
        .k_valid(k_valid), .k_ready(k_ready), .k_data(kd_data), .k_scale(k_scale),
        .v_valid(v_valid), .v_ready(v_ready), .v_data(v_data),
        .o_valid(da_ov), .o_head(da_oh), .o_beat(da_ob), .o_data(da_od), .cfg_p14(dmode[2]));

    // ---------------- control ----------------
    wire [15:0] g_xn = a15[15:0] / C;           // beats of x
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0;
            vu_start <= 1'b0; g_start <= 1'b0; k_start <= 1'b0; d_start <= 1'b0; d_xv <= 1'b0;
            ci <= 0; lh <= 0; lb <= 0; d_xi <= 0; d_lv <= 1'b0; d_lq <= 1'b0; d_lh <= 0; d_lb <= 0;
        end else begin
            done <= 1'b0;
            vu_start <= 1'b0; g_start <= 1'b0; k_start <= 1'b0; d_start <= 1'b0;
            d_xv <= (state == S_G_X); d_xi <= ci;
            d_lv <= (state == S_L_GO); d_lq <= (ci < hgn); d_lh <= lh; d_lb <= lb;
            case (state)
                S_IDLE: if (cmd_v) begin
                    busy <= 1'b1; ci <= 0; lh <= 0; lb <= 0;
                    case (cmd_op)
                        3'd1: state <= S_V_GO;
                        3'd2: state <= S_G_X;
                        3'd3: state <= S_K_GO;
                        3'd4: state <= S_L_GO;
                        default: state <= S_FIN;
                    endcase
                end
                // ---- VEC
                S_V_GO: begin vu_start <= 1'b1; state <= S_V_WT; end
                S_V_WT: if (vu_done) state <= S_FIN;
                // ---- GEMV: x loaded from vmem into gemv's x buffer (one beat per cycle), then start
                S_G_X: if (ci == g_xn - 16'd1) begin ci <= 0; state <= S_G_XW; end else ci <= ci + 16'd1;
                S_G_XW: state <= S_G_GO;                // the read of the last beat is written into the x buffer only in this cycle
                S_G_GO: begin g_start <= 1'b1; state <= S_G_WT; end
                S_G_WT: if (gv_done) state <= S_FIN;
                // ---- KVW: start kv_wr, then send K rows and V rows beat by beat (read a beat, wait until accepted)
                S_K_GO: begin k_start <= 1'b1; state <= S_K_RD; end
                S_K_RD: state <= S_K_OF;
                S_K_OF: if (k_take) begin
                    if (ci == 2 * a_nbd - 16'd1) begin ci <= 0; state <= S_K_WT; end
                    else begin ci <= ci + 16'd1; state <= S_K_RD; end
                end
                S_K_WT: if (kw_done) state <= S_FIN;
                // ---- DATTN: load q (HG heads x nbd beats) and m2 (nbd beats), one beat per cycle; then write sq; start; wait for done
                S_L_GO: if (ci == hgn + a_nbd - 16'd1) begin ci <= 0; lh <= 0; lb <= 0; state <= S_L_W; end
                else begin
                    ci <= ci + 16'd1;
                    if (lb == a_nbd - 16'd1) begin lb <= 0; lh <= lh + 16'd1; end else lb <= lb + 16'd1;
                end
                S_L_W: state <= S_D_SQ;                 // the read of the last beat is written only in this cycle
                S_D_SQ: if (lh == HG - 1) begin lh <= 0; state <= S_D_GO; end else lh <= lh + 16'd1;
                S_D_GO: begin d_start <= 1'b1; state <= S_D_WT; end
                S_D_WT: if (da_done) state <= S_FIN;
                S_FIN: begin busy <= 1'b0; done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
