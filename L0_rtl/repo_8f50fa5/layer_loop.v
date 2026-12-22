`timescale 1ns/1ps
`include "sram_1r1w.v"
// layer_core: a complete Transformer layer; four stage controllers (nq_top / attn_block / pj_top / mlp_top, all EXT_GEMM=1) share *one* gemm_top5.
//   The owner register own (0 nq, 1 attn, 2 pj, 3 mlp, 4 idle) selects which stage's GEMM bus connects to the shared core; when idle the host loads weights / mult tables (absolute addresses)
//   or the copy engine reads omem. Data movement between stages reuses attn_layer's copy engine (kind 0..4) plus kind 5 (pj output -> mlp input).
//   Address partitioning of the shared weight source / mult table: each stage has its own area offset cfg_woff_* / cfg_moff_* (the nq area at 0); stage controllers use relative addresses internally,
//   and the arbiter adds the area offset to weight / mult addresses "issued by the controller itself" (attn's kv_prep writing K^T / V / K scale relies on this); host writes use absolute addresses.
// Host bus: 0 nq.x, 1 nq.g, 2 nq.b, 3 weight source (DRAM model) absolute address, 4 weight source (SRAM model) absolute address, 5 mult table absolute address,
//           7 attn.cos, 8 attn.sin, 13 pj.residual (= x), 14 mlp.g, 15 mlp.b.
module layer_loop #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4, parameter QSD = 4096, parameter MAXNB = 256, parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter PTD = 1024, parameter DHG = 2, parameter DVD = 4096, parameter EXT_DRAM = 0, parameter VW = 1,   /* R3b: vector width (wide quantization of the MLP fused H / number of GEMM A storage banks) */
    parameter RNLUT = "rsqrt_lut.hex", parameter LUTFILE = "exp_lut.hex"
) (
    input clk, input rst,
    input p_we, input [15:0] p_addr, input [63:0] p_data,
    input start, output reg busy, output reg done,
    input h_we, input [4:0] h_sel, input [31:0] h_addr, input [((S*C*4 > C*16 ? S*C*4 : C*16) > 256 ? (S*C*4 > C*16 ? S*C*4 : C*16) : 256)-1:0] h_data /* F2-d: max(256, S*C*4, C*16) */,
    input [15:0] o_raddr, output [C*16-1:0] o_rdata,
    input [15:0] dv_raddr, output [C*16-1:0] dv_rdata,
    // external DRAM ports (used when EXT_DRAM=1, see mem_sys); when EXT_DRAM=0 outputs are 0 and inputs unused
    output xd_req_v, output [31:0] xd_req_addr, output [3:0] xd_req_tag, input xd_req_ready,
    input xd_resp_v, input [S*C*4-1:0] xd_resp_d, input [3:0] xd_resp_tag,
    output xd_we, output [31:0] xd_waddr, output [S*C*4-1:0] xd_wdata,
    output dbg_dc_busy                                   // decode engine busy (for performance counting)
);
    reg [4:0] state;

    // ---------------- command-stream front end: program memory / config registers ----------------
    reg [15:0] cfg_mb;
    reg [15:0] cfg_db;
    reg [15:0] cfg_h;
    reg [15:0] cfg_dh;
    reg [15:0] cfg_ks_nq;
    reg [15:0] cfg_kc;
    reg [31:0] cfg_epsk;
    reg [4:0] cfg_sa;
    reg [4:0] cfg_sg;
    reg [4:0] cfg_s1q;
    reg [4:0] cfg_s1k;
    reg [4:0] cfg_s1v;
    reg [4:0] cfg_nqs2;
    reg [31:0] cfg_wbq;
    reg [31:0] cfg_wbk;
    reg [31:0] cfg_wbv;
    reg [15:0] cfg_nvalid;
    reg [4:0] cfg_s2q;
    reg [4:0] cfg_s1a;
    reg [4:0] cfg_s1b;
    reg [4:0] cfg_s2b;
    reg [15:0] cfg_ks1;
    reg [15:0] cfg_nb1;
    reg [15:0] cfg_ks2;
    reg [15:0] cfg_ks_pj;
    reg [4:0] cfg_s1o;
    reg [4:0] cfg_s2o;
    reg cfg_wsrc;
    reg [15:0] cfg_nbf;
    reg [15:0] cfg_ks_m;
    reg [15:0] cfg_ks_f;
    reg [4:0] cfg_m_nqs2;
    reg [4:0] cfg_s2h;
    reg [4:0] cfg_gsh;
    reg [4:0] cfg_s1g;
    reg [4:0] cfg_s1u;
    reg [4:0] cfg_s1d;
    reg [31:0] cfg_wbg;
    reg [31:0] cfg_wbu;
    reg [31:0] cfg_wbd;
    reg [2:0] cfg_i8;   // R2: bit0 = MLP weights INT8; bit1 = QKV / O projection weights INT4; N1b: bit2 = 14-bit softmax probabilities (S >= 4)
    reg [31:0] cfg_woff_pj;
    reg [31:0] cfg_woff_at;
    reg [31:0] cfg_woff_ml;
    reg [15:0] cfg_moff_pj;
    reg [15:0] cfg_moff_at;
    reg [15:0] cfg_moff_ml;
    reg [15:0] cfg_fbn, cfg_ks_fb;   // R3: registers 50 / 51 = MLP blocking (column blocks per block / down K steps per block), reset 0 = not blocked
    reg [15:0] cfg_vm;               // R3b: register 52 = MLP vector mode (bit0 no copy), reset 0 = unchanged
    wire [63:0] insn;                                // program memory (SRAM, 1024 x 64): insn valid the cycle after pc is stable
    reg [15:0] pc;
    sram_1r1w #(.W(64), .D(1024), .MW(64)) u_pmem (.clk(clk), .re(1'b1), .ra({6'd0, pc[9:0]}), .rd(insn),
        .we(p_we), .wa({6'd0, p_addr[9:0]}), .wd(p_data), .wm(1'b1));
    // ---------------- M2: loops / parameter table / register writes ----------------
    reg [31:0] cfg_woff_nq;
    reg [15:0] cfg_moff_nq;
    reg [15:0] cfg_poff;
    localparam L_R1 = 20, L_PL = 22, L_PD = 23;
    wire dec_v = (state == 5'd19);   // F_DEC
    wire [7:0] iop = insn[63:56];
    reg [1:0] lp_depth;
    reg [31:0] lp_cnt0, lp_cnt1;
    reg [15:0] lp_idx0, lp_idx1, lp_st0, lp_st1;
    // parameter table (written by the host with h_sel=16), synchronous read
    wire [C*16-1:0] pt_rd;                           // parameter table (SRAM, PTD deep)
    reg [2:0] pl_dst; reg [15:0] pl_cnt, pl_src, pl_off, pk;
    reg pw_en; reg [15:0] pw_addr;
    wire [15:0] pt_ra = (state == L_PL) ? (pl_src + cfg_poff + pk) : (insn[15:0] + cfg_poff);
    sram_1r1w #(.W(C*16), .D(PTD), .MW(C*16)) u_ptab (.clk(clk), .re(1'b1), .ra({6'd0, pt_ra[9:0]}), .rd(pt_rd),
        .we(h_we && h_sel == 5'd16), .wa({6'd0, h_addr[9:0]}), .wd(h_data[C*16-1:0]), .wm(1'b1));
    always @(posedge clk) begin
        pw_en <= !rst && (state == L_PL);
        pw_addr <= pl_off + pk;
    end
    wire [15:0] ridx = insn[47:32];
    reg [31:0] rcur;
    always @* begin
        case (ridx)
            16'd0: rcur = {{16{1'b0}}, cfg_mb};
            16'd1: rcur = {{16{1'b0}}, cfg_db};
            16'd2: rcur = {{16{1'b0}}, cfg_h};
            16'd3: rcur = {{16{1'b0}}, cfg_dh};
            16'd4: rcur = {{16{1'b0}}, cfg_ks_nq};
            16'd5: rcur = {{16{1'b0}}, cfg_kc};
            16'd6: rcur = cfg_epsk;
            16'd7: rcur = {{27{1'b0}}, cfg_sa};
            16'd8: rcur = {{27{1'b0}}, cfg_sg};
            16'd9: rcur = {{27{1'b0}}, cfg_s1q};
            16'd10: rcur = {{27{1'b0}}, cfg_s1k};
            16'd11: rcur = {{27{1'b0}}, cfg_s1v};
            16'd12: rcur = {{27{1'b0}}, cfg_nqs2};
            16'd13: rcur = cfg_wbq;
            16'd14: rcur = cfg_wbk;
            16'd15: rcur = cfg_wbv;
            16'd16: rcur = {{16{1'b0}}, cfg_nvalid};
            16'd17: rcur = {{27{1'b0}}, cfg_s2q};
            16'd18: rcur = {{27{1'b0}}, cfg_s1a};
            16'd19: rcur = {{27{1'b0}}, cfg_s1b};
            16'd20: rcur = {{27{1'b0}}, cfg_s2b};
            16'd21: rcur = {{16{1'b0}}, cfg_ks1};
            16'd22: rcur = {{16{1'b0}}, cfg_nb1};
            16'd23: rcur = {{16{1'b0}}, cfg_ks2};
            16'd24: rcur = {{16{1'b0}}, cfg_ks_pj};
            16'd25: rcur = {{27{1'b0}}, cfg_s1o};
            16'd26: rcur = {{27{1'b0}}, cfg_s2o};
            16'd27: rcur = {{31{1'b0}}, cfg_wsrc};
            16'd28: rcur = {{16{1'b0}}, cfg_nbf};
            16'd29: rcur = {{16{1'b0}}, cfg_ks_m};
            16'd30: rcur = {{16{1'b0}}, cfg_ks_f};
            16'd31: rcur = {{27{1'b0}}, cfg_m_nqs2};
            16'd32: rcur = {{27{1'b0}}, cfg_s2h};
            16'd33: rcur = {{27{1'b0}}, cfg_gsh};
            16'd34: rcur = {{27{1'b0}}, cfg_s1g};
            16'd35: rcur = {{27{1'b0}}, cfg_s1u};
            16'd36: rcur = {{27{1'b0}}, cfg_s1d};
            16'd37: rcur = cfg_wbg;
            16'd38: rcur = cfg_wbu;
            16'd39: rcur = cfg_wbd;
            16'd40: rcur = {{29{1'b0}}, cfg_i8};
            16'd41: rcur = cfg_woff_pj;
            16'd42: rcur = cfg_woff_at;
            16'd43: rcur = cfg_woff_ml;
            16'd44: rcur = {{16{1'b0}}, cfg_moff_pj};
            16'd45: rcur = {{16{1'b0}}, cfg_moff_at};
            16'd46: rcur = {{16{1'b0}}, cfg_moff_ml};
            16'd47: rcur = cfg_woff_nq;
            16'd48: rcur = {{16{1'b0}}, cfg_moff_nq};
            16'd49: rcur = {{16{1'b0}}, cfg_poff};
            16'd50: rcur = {{16{1'b0}}, cfg_fbn};
            16'd51: rcur = {{16{1'b0}}, cfg_ks_fb};
            16'd52: rcur = {{16{1'b0}}, cfg_vm};
            default: rcur = 32'd0;
        endcase
    end
    wire wr_en = (dec_v && (iop == 8'd1 || iop == 8'd8)) || (state == L_R1 && iop == 8'd11);
    wire [31:0] wr_val = (dec_v && iop == 8'd8) ? (rcur + insn[31:0]) : (state == L_R1) ? pt_rd[31:0] : insn[31:0];
    always @(posedge clk) begin
        if (rst) begin cfg_mb <= 0; cfg_db <= 0; cfg_h <= 0; cfg_dh <= 0; cfg_ks_nq <= 0; cfg_kc <= 0; cfg_epsk <= 0; cfg_sa <= 0; cfg_sg <= 0; cfg_s1q <= 0; cfg_s1k <= 0; cfg_s1v <= 0; cfg_nqs2 <= 0; cfg_wbq <= 0; cfg_wbk <= 0; cfg_wbv <= 0; cfg_nvalid <= 0; cfg_s2q <= 0; cfg_s1a <= 0; cfg_s1b <= 0; cfg_s2b <= 0; cfg_ks1 <= 0; cfg_nb1 <= 0; cfg_ks2 <= 0; cfg_ks_pj <= 0; cfg_s1o <= 0; cfg_s2o <= 0; cfg_wsrc <= 0; cfg_nbf <= 0; cfg_ks_m <= 0; cfg_ks_f <= 0; cfg_m_nqs2 <= 0; cfg_s2h <= 0; cfg_gsh <= 0; cfg_s1g <= 0; cfg_s1u <= 0; cfg_s1d <= 0; cfg_wbg <= 0; cfg_wbu <= 0; cfg_wbd <= 0; cfg_i8 <= 0; cfg_woff_pj <= 0; cfg_woff_at <= 0; cfg_woff_ml <= 0; cfg_moff_pj <= 0; cfg_moff_at <= 0; cfg_moff_ml <= 0; cfg_woff_nq <= 0; cfg_moff_nq <= 0; cfg_poff <= 0; cfg_fbn <= 0; cfg_ks_fb <= 0; cfg_vm <= 0; end
        else if (wr_en) begin
            case (ridx)
                16'd0: cfg_mb <= wr_val[15:0];
                16'd1: cfg_db <= wr_val[15:0];
                16'd2: cfg_h <= wr_val[15:0];
                16'd3: cfg_dh <= wr_val[15:0];
                16'd4: cfg_ks_nq <= wr_val[15:0];
                16'd5: cfg_kc <= wr_val[15:0];
                16'd6: cfg_epsk <= wr_val[31:0];
                16'd7: cfg_sa <= wr_val[4:0];
                16'd8: cfg_sg <= wr_val[4:0];
                16'd9: cfg_s1q <= wr_val[4:0];
                16'd10: cfg_s1k <= wr_val[4:0];
                16'd11: cfg_s1v <= wr_val[4:0];
                16'd12: cfg_nqs2 <= wr_val[4:0];
                16'd13: cfg_wbq <= wr_val[31:0];
                16'd14: cfg_wbk <= wr_val[31:0];
                16'd15: cfg_wbv <= wr_val[31:0];
                16'd16: cfg_nvalid <= wr_val[15:0];
                16'd17: cfg_s2q <= wr_val[4:0];
                16'd18: cfg_s1a <= wr_val[4:0];
                16'd19: cfg_s1b <= wr_val[4:0];
                16'd20: cfg_s2b <= wr_val[4:0];
                16'd21: cfg_ks1 <= wr_val[15:0];
                16'd22: cfg_nb1 <= wr_val[15:0];
                16'd23: cfg_ks2 <= wr_val[15:0];
                16'd24: cfg_ks_pj <= wr_val[15:0];
                16'd25: cfg_s1o <= wr_val[4:0];
                16'd26: cfg_s2o <= wr_val[4:0];
                16'd27: cfg_wsrc <= wr_val[0:0];
                16'd28: cfg_nbf <= wr_val[15:0];
                16'd29: cfg_ks_m <= wr_val[15:0];
                16'd30: cfg_ks_f <= wr_val[15:0];
                16'd31: cfg_m_nqs2 <= wr_val[4:0];
                16'd32: cfg_s2h <= wr_val[4:0];
                16'd33: cfg_gsh <= wr_val[4:0];
                16'd34: cfg_s1g <= wr_val[4:0];
                16'd35: cfg_s1u <= wr_val[4:0];
                16'd36: cfg_s1d <= wr_val[4:0];
                16'd37: cfg_wbg <= wr_val[31:0];
                16'd38: cfg_wbu <= wr_val[31:0];
                16'd39: cfg_wbd <= wr_val[31:0];
                16'd40: cfg_i8 <= wr_val[2:0];
                16'd41: cfg_woff_pj <= wr_val[31:0];
                16'd42: cfg_woff_at <= wr_val[31:0];
                16'd43: cfg_woff_ml <= wr_val[31:0];
                16'd44: cfg_moff_pj <= wr_val[15:0];
                16'd45: cfg_moff_at <= wr_val[15:0];
                16'd46: cfg_moff_ml <= wr_val[15:0];
                16'd47: cfg_woff_nq <= wr_val[31:0];
                16'd48: cfg_moff_nq <= wr_val[15:0];
                16'd49: cfg_poff <= wr_val[15:0];
                16'd50: cfg_fbn <= wr_val[15:0];
                16'd51: cfg_ks_fb <= wr_val[15:0];
                16'd52: cfg_vm <= wr_val[15:0];
                default: ;
            endcase
        end
    end
    wire [15:0] M16 = cfg_mb * R;
    wire [15:0] DI16 = cfg_h * cfg_dh;
    wire [15:0] ha = h_addr[15:0];
    wire [C*16-1:0] hd16 = h_data[C*16-1:0];
    wire [S*C*4-1:0] hd4 = h_data[S*C*4-1:0];

    // ---------------- state machine / copy engine ----------------
    localparam Y_IDLE = 0, Y_NS = 1, Y_NI1 = 2, Y_NI2 = 3, Y_NW = 4, Y_CP = 5, Y_AS = 6, Y_AI1 = 7, Y_AI2 = 8, Y_AW = 9,
               Y_PS = 10, Y_PI1 = 11, Y_PI2 = 12, Y_PW = 13, Y_MS = 14, Y_MI1 = 15, Y_MI2 = 16, Y_MW = 17, F_F0 = 18, F_DEC = 19;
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
    wire [15:0] lim_cb = (kind == 3'd5 || kind == 3'd6) ? cfg_db : cfg_dh;
    wire [15:0] nbi = ch * lim_cb + cb;
    wire [31:0] src_addr32 = (nbi * cfg_mb + cm) * R + cr;
    wire [15:0] src_addr = src_addr32[15:0];

    wire nq_done, nq_busy, at_done, at_busy, pj_done, pj_busy, ml_done, ml_busy;
    wire [C*16-1:0] gem_o_rdata;
    wire gem_ow_we; wire [19:0] gem_ow_wa; wire [C*16-1:0] gem_ow_wd;   // R3b: GEMM output write stream (for mlp, no copy)
    // O1b (cfg_vm bit4): the attention P x V output stream writes pj's x directly (address row*DI + head*dh + column block), COPY 4 removed from the program; pj also computes max|x| per row along the way
    wire at_pv; wire o1b = (^cfg_vm === 1'bx) ? 1'b0 : cfg_vm[4];
    reg [15:0] pv_ro, pv_nb; reg [31:0] pv_rb;
    wire pv_on = o1b && at_pv && gem_ow_we && (own == 3'd1);
    always @(posedge clk) begin
        if (rst || !at_pv) begin pv_ro <= 0; pv_nb <= 0; pv_rb <= 0; end
        else if (pv_on) begin
            if (pv_ro == cfg_mb * R - 1) begin pv_ro <= 0; pv_rb <= 0; pv_nb <= pv_nb + 16'd1; end
            else begin pv_ro <= pv_ro + 16'd1; pv_rb <= pv_rb + DI16; end
        end
    end
    // O1c (cfg_vm bit5): the output stream of the output-projection GEMM (projection + residual) writes mlp's x directly (address row*DB + column block), removing the kind 5 copy; mlp also computes the sum of squares along the way
    wire pj_gw; wire o1c = (^cfg_vm === 1'bx) ? 1'b0 : cfg_vm[5];
    reg [15:0] py_ro, py_nb; reg [31:0] py_rb;
    wire py_on = o1c && pj_gw && gem_ow_we && (own == 3'd2);
    always @(posedge clk) begin
        if (rst || !pj_gw) begin py_ro <= 0; py_nb <= 0; py_rb <= 0; end
        else if (py_on) begin
            if (py_ro == cfg_mb * R - 1) begin py_ro <= 0; py_rb <= 0; py_nb <= py_nb + 16'd1; end
            else begin py_ro <= py_ro + 16'd1; py_rb <= py_rb + cfg_db; end
        end
    end
    reg sy_we, sy_first; reg [15:0] sy_wa, sy_row, sy_nb; reg [C*16-1:0] sy_wd;
    always @(posedge clk) begin
        sy_we <= !rst && py_on; sy_first <= (py_nb == 16'd0); sy_row <= py_ro; sy_nb <= py_nb;
        sy_wa <= py_rb[15:0] + py_nb; sy_wd <= gem_ow_wd;
    end
    reg sx_we, sx_first; reg [15:0] sx_wa, sx_row; reg [C*16-1:0] sx_wd;
    always @(posedge clk) begin
        sx_we <= !rst && pv_on; sx_first <= (hh == 16'd0) && (pv_nb == 16'd0); sx_row <= pv_ro;
        sx_wa <= pv_rb[15:0] + hh * cfg_dh + pv_nb; sx_wd <= gem_ow_wd;
    end
    assign o_rdata = gem_o_rdata;

    wire [31:0] qs_w32 = (ch_q * M16 + t_cur) * cfg_dh + cb_q;
    wire [31:0] qs_r32 = hh * M16 * cfg_dh + cj;
    wire [C*16-1:0] qs_rd;                                 // Q staging (SRAM, QSD deep), synchronous read, aligned with omem's synchronous read
    wire [C*16-1:0] cp_data = (kind_q == 3'd3) ? qs_rd : gem_o_rdata;
    sram_1r1w #(.W(C*16), .D(QSD), .MW(C*16)) u_qstage (.clk(clk), .re(1'b1), .ra(qs_r32[15:0]), .rd(qs_rd),
        .we(cp_we && kind_q == 3'd0), .wa(qs_w32[15:0]), .wd(cp_data), .wm(1'b1));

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
    wire [31:0] woff = (own == 3'd1) ? cfg_woff_at : (own == 3'd2) ? cfg_woff_pj : (own == 3'd3) ? cfg_woff_ml : cfg_woff_nq;
    wire [15:0] moff = (own == 3'd1) ? cfg_moff_at : (own == 3'd2) ? cfg_moff_pj : (own == 3'd3) ? cfg_moff_ml : cfg_moff_nq;

    wire gem_busy, gem_done;
    wire [16-1:0] nq_gm_cfg_ks;
    wire [16-1:0] nq_gm_cfg_mb;
    wire [16-1:0] nq_gm_cfg_nb;
    wire [16-1:0] nq_gm_cfg_nblk;
    wire [5-1:0] nq_gm_cfg_shift1;
    wire nq_gm_cfg_out8;
    wire nq_gm_cfg_int8;
    wire nq_gm_cfg_wsrc;
    wire [32-1:0] nq_gm_cfg_wbase;
    wire [16-1:0] nq_gm_cfg_mbase;
    wire nq_gm_cfg_rsrow;
    wire nq_gm_aw_we;
    wire [16-1:0] nq_gm_aw_row;
    wire [16-1:0] nq_gm_aw_addr;
    wire [C*8-1:0] nq_gm_aw_data;
    wire nq_gm_cfg_gelu;
    wire nq_gm_cfg_res;
    wire nq_gm_start;
    wire nq_gm_a_we;
    wire [16-1:0] nq_gm_a_wsel;
    wire [16-1:0] nq_gm_a_waddr;
    wire [8-1:0] nq_gm_a_wdata;
    wire nq_gm_d_we;
    wire [32-1:0] nq_gm_d_waddr;
    wire [S*C*4-1:0] nq_gm_d_wdata;
    wire nq_gm_r_we;
    wire [16-1:0] nq_gm_r_waddr;
    wire [C*16-1:0] nq_gm_r_wdata;
    wire nq_gm_rs_we;
    wire [16-1:0] nq_gm_rs_waddr;
    wire [16-1:0] nq_gm_rs_wdata;
    wire nq_gm_s2_we;
    wire [16-1:0] nq_gm_s2_waddr;
    wire [5-1:0] nq_gm_s2_wdata;
    wire nq_gm_s_we;
    wire [32-1:0] nq_gm_s_waddr;
    wire [S*C*4-1:0] nq_gm_s_wdata;
    wire nq_gm_m_we;
    wire [16-1:0] nq_gm_m_waddr;
    wire [C*16-1:0] nq_gm_m_wdata;
    wire [16-1:0] nq_gm_o_raddr;
    wire [16-1:0] at_gm_cfg_ks;
    wire [16-1:0] at_gm_cfg_mb;
    wire [16-1:0] at_gm_cfg_nb;
    wire [16-1:0] at_gm_cfg_nblk;
    wire [5-1:0] at_gm_cfg_shift1;
    wire at_gm_cfg_out8;
    wire at_gm_cfg_int8;
    wire at_gm_cfg_p14;   // N1b
    wire at_gm_cfg_wsrc;
    wire [32-1:0] at_gm_cfg_wbase;
    wire [16-1:0] at_gm_cfg_mbase;
    wire at_gm_cfg_rsrow;
    wire at_gm_aw_we;
    wire [16-1:0] at_gm_aw_row;
    wire [16-1:0] at_gm_aw_addr;
    wire [C*8-1:0] at_gm_aw_data;
    wire at_gm_cfg_gelu;
    wire at_gm_cfg_res;
    wire at_gm_start;
    wire at_gm_a_we;
    wire [16-1:0] at_gm_a_wsel;
    wire [16-1:0] at_gm_a_waddr;
    wire [8-1:0] at_gm_a_wdata;
    wire at_gm_d_we;
    wire [32-1:0] at_gm_d_waddr;
    wire [S*C*4-1:0] at_gm_d_wdata;
    wire at_gm_r_we;
    wire [16-1:0] at_gm_r_waddr;
    wire [C*16-1:0] at_gm_r_wdata;
    wire at_gm_rs_we;
    wire [16-1:0] at_gm_rs_waddr;
    wire [16-1:0] at_gm_rs_wdata;
    wire at_gm_s2_we;
    wire [16-1:0] at_gm_s2_waddr;
    wire [5-1:0] at_gm_s2_wdata;
    wire at_gm_s_we;
    wire [32-1:0] at_gm_s_waddr;
    wire [S*C*4-1:0] at_gm_s_wdata;
    wire at_gm_m_we;
    wire [16-1:0] at_gm_m_waddr;
    wire [C*16-1:0] at_gm_m_wdata;
    wire [16-1:0] at_gm_o_raddr;
    wire [16-1:0] pj_gm_cfg_ks;
    wire [16-1:0] pj_gm_cfg_mb;
    wire [16-1:0] pj_gm_cfg_nb;
    wire [16-1:0] pj_gm_cfg_nblk;
    wire [5-1:0] pj_gm_cfg_shift1;
    wire pj_gm_cfg_out8;
    wire pj_gm_cfg_int8;
    wire pj_gm_cfg_wsrc;
    wire [32-1:0] pj_gm_cfg_wbase;
    wire [16-1:0] pj_gm_cfg_mbase;
    wire pj_gm_cfg_rsrow;
    wire pj_gm_aw_we;
    wire [16-1:0] pj_gm_aw_row;
    wire [16-1:0] pj_gm_aw_addr;
    wire [C*8-1:0] pj_gm_aw_data;
    wire pj_gm_cfg_gelu;
    wire pj_gm_cfg_res;
    wire pj_gm_start;
    wire pj_gm_a_we;
    wire [16-1:0] pj_gm_a_wsel;
    wire [16-1:0] pj_gm_a_waddr;
    wire [8-1:0] pj_gm_a_wdata;
    wire pj_gm_d_we;
    wire [32-1:0] pj_gm_d_waddr;
    wire [S*C*4-1:0] pj_gm_d_wdata;
    wire pj_gm_r_we;
    wire [16-1:0] pj_gm_r_waddr;
    wire [C*16-1:0] pj_gm_r_wdata;
    wire pj_gm_rs_we;
    wire [16-1:0] pj_gm_rs_waddr;
    wire [16-1:0] pj_gm_rs_wdata;
    wire pj_gm_s2_we;
    wire [16-1:0] pj_gm_s2_waddr;
    wire [5-1:0] pj_gm_s2_wdata;
    wire pj_gm_s_we;
    wire [32-1:0] pj_gm_s_waddr;
    wire [S*C*4-1:0] pj_gm_s_wdata;
    wire pj_gm_m_we;
    wire [16-1:0] pj_gm_m_waddr;
    wire [C*16-1:0] pj_gm_m_wdata;
    wire [16-1:0] pj_gm_o_raddr;
    wire [16-1:0] ml_gm_cfg_ks;
    wire [16-1:0] ml_gm_cfg_mb;
    wire [16-1:0] ml_gm_cfg_nb;
    wire [16-1:0] ml_gm_cfg_nblk;
    wire [5-1:0] ml_gm_cfg_shift1;
    wire ml_gm_cfg_out8;
    wire ml_gm_cfg_int8;
    wire [1:0] ml_gm_cfg_acc; wire [15:0] ml_gm_cfg_abase, ml_gm_cfg_rsoff;   // R3
    wire ml_gm_cfg_wsrc;
    wire [32-1:0] ml_gm_cfg_wbase;
    wire [16-1:0] ml_gm_cfg_mbase;
    wire ml_gm_cfg_rsrow;
    wire ml_gm_aw_we;
    wire [16-1:0] ml_gm_aw_row;
    wire [16-1:0] ml_gm_aw_addr;
    wire [C*8-1:0] ml_gm_aw_data;
    wire ml_gm_aw_wide; wire [VW*C*8-1:0] ml_gm_aw_wdw;   // R3b
    wire ml_gm_cfg_gelu;
    wire ml_gm_cfg_res;
    wire ml_gm_start;
    wire ml_gm_a_we;
    wire [16-1:0] ml_gm_a_wsel;
    wire [16-1:0] ml_gm_a_waddr;
    wire [8-1:0] ml_gm_a_wdata;
    wire ml_gm_d_we;
    wire [32-1:0] ml_gm_d_waddr;
    wire [S*C*4-1:0] ml_gm_d_wdata;
    wire ml_gm_r_we;
    wire [16-1:0] ml_gm_r_waddr;
    wire [C*16-1:0] ml_gm_r_wdata;
    wire ml_gm_rs_we;
    wire [16-1:0] ml_gm_rs_waddr;
    wire [16-1:0] ml_gm_rs_wdata;
    wire ml_gm_s2_we;
    wire [16-1:0] ml_gm_s2_waddr;
    wire [5-1:0] ml_gm_s2_wdata;
    wire ml_gm_s_we;
    wire [32-1:0] ml_gm_s_waddr;
    wire [S*C*4-1:0] ml_gm_s_wdata;
    wire ml_gm_m_we;
    wire [16-1:0] ml_gm_m_waddr;
    wire [C*16-1:0] ml_gm_m_wdata;
    wire [16-1:0] ml_gm_o_raddr;

    wire nx_we = cp_we && (kind_q == 3'd6);
    wire pw0 = pw_en && pl_dst == 3'd0, pw1 = pw_en && pl_dst == 3'd1, pw2 = pw_en && pl_dst == 3'd2, pw3 = pw_en && pl_dst == 3'd3, pw4 = pw_en && pl_dst == 3'd4;
    nq_top #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .RNLUT(RNLUT), .EXT_GEMM(1)) nq (
        .clk(clk), .rst(rst), .cfg_i8(~cfg_i8[1]),
        .cfg_mb(cfg_mb), .cfg_db(cfg_db), .cfg_ks(cfg_ks_nq), .cfg_nbo(NQ_NBO),
        .cfg_kc(cfg_kc), .cfg_epsk(cfg_epsk), .cfg_sa(cfg_sa), .cfg_sg(cfg_sg),
        .cfg_nq_s2(cfg_nqs2), .cfg_s1(NQ_S1), .cfg_wbase(NQ_WB), .cfg_wsrc(cfg_wsrc),
        .cfg_out8(jb == 2'd2), .cfg_mbase(M_NQ_BASE), .cfg_skipv(jb != 2'd0),   // P2: the K / V projections reuse the A computed for Q
        .start(nq_start), .busy(nq_busy), .done(nq_done),
        .x_we((h_we && h_sel == 5'd0) || nx_we), .x_waddr(nx_we ? mlx_a32[15:0] : ha), .x_wdata(nx_we ? cp_data : hd16),
        .g_we((h_we && h_sel == 5'd1) || pw0), .g_waddr(pw0 ? pw_addr : ha), .g_wdata(pw0 ? pt_rd : hd16),
        .b_we((h_we && h_sel == 5'd2) || pw1), .b_waddr(pw1 ? pw_addr : ha), .b_wdata(pw1 ? pt_rd : hd16),
        .d_we(1'b0), .d_waddr(32'd0), .d_wdata({S*C*4{1'b0}}),
        .s_we(1'b0), .s_waddr(32'd0), .s_wdata({S*C*4{1'b0}}),
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}),
        .o_raddr(16'd0), .o_rdata(),
        .gm_cfg_ks(nq_gm_cfg_ks),
        .gm_cfg_mb(nq_gm_cfg_mb),
        .gm_cfg_nb(nq_gm_cfg_nb),
        .gm_cfg_nblk(nq_gm_cfg_nblk),
        .gm_cfg_shift1(nq_gm_cfg_shift1),
        .gm_cfg_out8(nq_gm_cfg_out8),
        .gm_cfg_int8(nq_gm_cfg_int8),
        .gm_cfg_wsrc(nq_gm_cfg_wsrc),
        .gm_cfg_wbase(nq_gm_cfg_wbase),
        .gm_cfg_mbase(nq_gm_cfg_mbase),
        .gm_cfg_rsrow(nq_gm_cfg_rsrow),
        .gm_aw_we(nq_gm_aw_we),
        .gm_aw_row(nq_gm_aw_row),
        .gm_aw_addr(nq_gm_aw_addr),
        .gm_aw_data(nq_gm_aw_data),
        .gm_cfg_gelu(nq_gm_cfg_gelu),
        .gm_cfg_res(nq_gm_cfg_res),
        .gm_start(nq_gm_start),
        .gm_a_we(nq_gm_a_we),
        .gm_a_wsel(nq_gm_a_wsel),
        .gm_a_waddr(nq_gm_a_waddr),
        .gm_a_wdata(nq_gm_a_wdata),
        .gm_d_we(nq_gm_d_we),
        .gm_d_waddr(nq_gm_d_waddr),
        .gm_d_wdata(nq_gm_d_wdata),
        .gm_r_we(nq_gm_r_we),
        .gm_r_waddr(nq_gm_r_waddr),
        .gm_r_wdata(nq_gm_r_wdata),
        .gm_rs_we(nq_gm_rs_we),
        .gm_rs_waddr(nq_gm_rs_waddr),
        .gm_rs_wdata(nq_gm_rs_wdata),
        .gm_s2_we(nq_gm_s2_we),
        .gm_s2_waddr(nq_gm_s2_waddr),
        .gm_s2_wdata(nq_gm_s2_wdata),
        .gm_s_we(nq_gm_s_we),
        .gm_s_waddr(nq_gm_s_waddr),
        .gm_s_wdata(nq_gm_s_wdata),
        .gm_m_we(nq_gm_m_we),
        .gm_m_waddr(nq_gm_m_waddr),
        .gm_m_wdata(nq_gm_m_wdata),
        .gm_o_raddr(nq_gm_o_raddr),
        .gx_busy(gem_busy), .gx_done(gem_done), .gx_o_rdata(gem_o_rdata)
    );

    wire dc_kvx; wire [31:0] dc_kxk, dc_kxs, dc_kxv;         // KV export parameters (from dec_core)
    wire at_kx_we; wire [31:0] at_kx_addr; wire [S*C*4-1:0] at_kx_data;
    attn_block #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .RNLUT(RNLUT), .LUTFILE(LUTFILE), .EXT_GEMM(1)) at (
        .clk(clk), .rst(rst),
        .cfg_mtok(M16), .cfg_ntok(M16), .cfg_db(cfg_dh), .cfg_s2q(cfg_s2q),
        .cfg_mb(cfg_mb), .cfg_ks1(cfg_ks1), .cfg_nb1(cfg_nb1), .cfg_ks2(cfg_ks2), .cfg_nb2(cfg_dh),
        .cfg_nvalid(cfg_nvalid), .cfg_s1a(cfg_s1a), .cfg_s1b(cfg_s1b), .cfg_s2b(cfg_s2b),
        .cfg_kvx(dc_kvx), .cfg_kxk(dc_kxk), .cfg_kxs(dc_kxs), .cfg_kxv(dc_kxv), .kx_we(at_kx_we), .kx_addr(at_kx_addr), .kx_data(at_kx_data),
        .cfg_wbase1(32'd0), .cfg_wbase2(cfg_nb1 * cfg_ks1), .cfg_mbase2(cfg_nb1), .cfg_wsrc(cfg_wsrc),
        .pv_ph(at_pv), .cfg_afz(cfg_vm[2]), .gx_ow_we(gem_ow_we), .gx_ow_wa(gem_ow_wa), .gx_ow_wd(gem_ow_wd), .cfg_p14(cfg_i8[2]), .gm_cfg_p14(at_gm_cfg_p14),   // N1b: cfg_i8 bit2 = 14-bit softmax probabilities
        .start(at_start), .busy(at_busy), .done(at_done),
        .pm_we(at_pm_we), .pm_sel(at_pm_sel), .pm_waddr(at_pm_waddr), .pm_wdata(at_pm_wdata),
        .h_m_we(1'b0), .h_m_waddr(16'd0), .h_m_wdata({C*16{1'b0}}),
        .o_raddr(16'd0), .o_rdata(),
        .gm_cfg_ks(at_gm_cfg_ks),
        .gm_cfg_mb(at_gm_cfg_mb),
        .gm_cfg_nb(at_gm_cfg_nb),
        .gm_cfg_nblk(at_gm_cfg_nblk),
        .gm_cfg_shift1(at_gm_cfg_shift1),
        .gm_cfg_out8(at_gm_cfg_out8),
        .gm_cfg_int8(at_gm_cfg_int8),
        .gm_cfg_wsrc(at_gm_cfg_wsrc),
        .gm_cfg_wbase(at_gm_cfg_wbase),
        .gm_cfg_mbase(at_gm_cfg_mbase),
        .gm_cfg_rsrow(at_gm_cfg_rsrow),
        .gm_aw_we(at_gm_aw_we),
        .gm_aw_row(at_gm_aw_row),
        .gm_aw_addr(at_gm_aw_addr),
        .gm_aw_data(at_gm_aw_data),
        .gm_cfg_gelu(at_gm_cfg_gelu),
        .gm_cfg_res(at_gm_cfg_res),
        .gm_start(at_gm_start),
        .gm_a_we(at_gm_a_we),
        .gm_a_wsel(at_gm_a_wsel),
        .gm_a_waddr(at_gm_a_waddr),
        .gm_a_wdata(at_gm_a_wdata),
        .gm_d_we(at_gm_d_we),
        .gm_d_waddr(at_gm_d_waddr),
        .gm_d_wdata(at_gm_d_wdata),
        .gm_r_we(at_gm_r_we),
        .gm_r_waddr(at_gm_r_waddr),
        .gm_r_wdata(at_gm_r_wdata),
        .gm_rs_we(at_gm_rs_we),
        .gm_rs_waddr(at_gm_rs_waddr),
        .gm_rs_wdata(at_gm_rs_wdata),
        .gm_s2_we(at_gm_s2_we),
        .gm_s2_waddr(at_gm_s2_waddr),
        .gm_s2_wdata(at_gm_s2_wdata),
        .gm_s_we(at_gm_s_we),
        .gm_s_waddr(at_gm_s_waddr),
        .gm_s_wdata(at_gm_s_wdata),
        .gm_m_we(at_gm_m_we),
        .gm_m_waddr(at_gm_m_waddr),
        .gm_m_wdata(at_gm_m_wdata),
        .gm_o_raddr(at_gm_o_raddr),
        .gx_busy(gem_busy), .gx_done(gem_done), .gx_o_rdata(gem_o_rdata)
    );

    pj_top #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .EXT_GEMM(1)) pj (
        .clk(clk), .rst(rst), .cfg_i8(~cfg_i8[1]),
        .cfg_mb(cfg_mb), .cfg_di(DI16), .cfg_do(cfg_db), .cfg_ks(cfg_ks_pj),
        .cfg_s2(cfg_s2o), .cfg_s1(cfg_s1o), .cfg_wbase(32'd0), .gw_ph(pj_gw), .cfg_sxm(o1b), .sx_we(sx_we), .sx_wa(sx_wa), .sx_wd(sx_wd), .sx_row(sx_row), .sx_first(sx_first), .cfg_rcm(cfg_vm[3]), .cfg_wsrc(cfg_wsrc),
        .start(pj_start), .busy(pj_busy), .done(pj_done),
        .x_we(pj_x_we), .x_waddr(pjx_a32[15:0]), .x_wdata(cp_data),
        .ri_we((h_we && h_sel == 5'd13) || nx_we), .ri_waddr(nx_we ? mlx_a32[15:0] : ha), .ri_wdata(nx_we ? cp_data : hd16),
        .d_we(1'b0), .d_waddr(32'd0), .d_wdata({S*C*4{1'b0}}),
        .s_we(1'b0), .s_waddr(32'd0), .s_wdata({S*C*4{1'b0}}),
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}),
        .o_raddr(16'd0), .o_rdata(),
        .gm_cfg_ks(pj_gm_cfg_ks),
        .gm_cfg_mb(pj_gm_cfg_mb),
        .gm_cfg_nb(pj_gm_cfg_nb),
        .gm_cfg_nblk(pj_gm_cfg_nblk),
        .gm_cfg_shift1(pj_gm_cfg_shift1),
        .gm_cfg_out8(pj_gm_cfg_out8),
        .gm_cfg_int8(pj_gm_cfg_int8),
        .gm_cfg_wsrc(pj_gm_cfg_wsrc),
        .gm_cfg_wbase(pj_gm_cfg_wbase),
        .gm_cfg_mbase(pj_gm_cfg_mbase),
        .gm_cfg_rsrow(pj_gm_cfg_rsrow),
        .gm_aw_we(pj_gm_aw_we),
        .gm_aw_row(pj_gm_aw_row),
        .gm_aw_addr(pj_gm_aw_addr),
        .gm_aw_data(pj_gm_aw_data),
        .gm_cfg_gelu(pj_gm_cfg_gelu),
        .gm_cfg_res(pj_gm_cfg_res),
        .gm_start(pj_gm_start),
        .gm_a_we(pj_gm_a_we),
        .gm_a_wsel(pj_gm_a_wsel),
        .gm_a_waddr(pj_gm_a_waddr),
        .gm_a_wdata(pj_gm_a_wdata),
        .gm_d_we(pj_gm_d_we),
        .gm_d_waddr(pj_gm_d_waddr),
        .gm_d_wdata(pj_gm_d_wdata),
        .gm_r_we(pj_gm_r_we),
        .gm_r_waddr(pj_gm_r_waddr),
        .gm_r_wdata(pj_gm_r_wdata),
        .gm_rs_we(pj_gm_rs_we),
        .gm_rs_waddr(pj_gm_rs_waddr),
        .gm_rs_wdata(pj_gm_rs_wdata),
        .gm_s2_we(pj_gm_s2_we),
        .gm_s2_waddr(pj_gm_s2_waddr),
        .gm_s2_wdata(pj_gm_s2_wdata),
        .gm_s_we(pj_gm_s_we),
        .gm_s_waddr(pj_gm_s_waddr),
        .gm_s_wdata(pj_gm_s_wdata),
        .gm_m_we(pj_gm_m_we),
        .gm_m_waddr(pj_gm_m_waddr),
        .gm_m_wdata(pj_gm_m_wdata),
        .gm_o_raddr(pj_gm_o_raddr),
        .gx_busy(gem_busy), .gx_done(gem_done), .gx_o_rdata(gem_o_rdata)
    );

    mlp_top #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .RNLUT(RNLUT), .EXT_GEMM(1), .VW(VW)) ml (
        .clk(clk), .rst(rst),
        .cfg_mb(cfg_mb), .cfg_db(cfg_db), .cfg_nbf(cfg_nbf), .cfg_ks_m(cfg_ks_m), .cfg_ks_f(cfg_ks_f),
        .cfg_kc(cfg_kc), .cfg_epsk(cfg_epsk), .cfg_sa(cfg_sa), .cfg_sg(cfg_sg),
        .cfg_nq_s2(cfg_m_nqs2), .cfg_s2h(cfg_s2h), .cfg_gsh(cfg_gsh),
        .cfg_s1g(cfg_s1g), .cfg_s1u(cfg_s1u), .cfg_s1d(cfg_s1d),
        .cfg_wbase_g(cfg_wbg), .cfg_wbase_u(cfg_wbu), .cfg_wbase_d(cfg_wbd),
        .cfg_i8(cfg_i8[0]), .cfg_wsrc(cfg_wsrc),
        .start(ml_start), .busy(ml_busy), .done(ml_done),
        .x_we(ml_x_we), .x_waddr(mlx_a32[15:0]), .x_wdata(cp_data),
        .g_we((h_we && h_sel == 5'd14) || pw2), .g_waddr(pw2 ? pw_addr : ha), .g_wdata(pw2 ? pt_rd : hd16),
        .b_we((h_we && h_sel == 5'd15) || pw3), .b_waddr(pw3 ? pw_addr : ha), .b_wdata(pw3 ? pt_rd : hd16),
        .d_we(1'b0), .d_waddr(32'd0), .d_wdata({S*C*4{1'b0}}),
        .s_we(1'b0), .s_waddr(32'd0), .s_wdata({S*C*4{1'b0}}),
        .m_we(1'b0), .m_waddr(16'd0), .m_wdata({C*16{1'b0}}),
        .o_raddr(16'd0), .o_rdata(),
        .gm_cfg_ks(ml_gm_cfg_ks),
        .gm_cfg_mb(ml_gm_cfg_mb),
        .gm_cfg_nb(ml_gm_cfg_nb),
        .gm_cfg_nblk(ml_gm_cfg_nblk),
        .gm_cfg_shift1(ml_gm_cfg_shift1),
        .gm_cfg_out8(ml_gm_cfg_out8),
        .gm_cfg_int8(ml_gm_cfg_int8),
        .cfg_fbn(cfg_fbn), .cfg_ks_fb(cfg_ks_fb), .sy_we(sy_we), .sy_wa(sy_wa), .sy_wd(sy_wd), .sy_row(sy_row), .sy_nb(sy_nb), .sy_first(sy_first), .cfg_vm(cfg_vm), .gx_ow_we(gem_ow_we), .gx_ow_wa(gem_ow_wa), .gx_ow_wd(gem_ow_wd), .gm_cfg_acc(ml_gm_cfg_acc), .gm_cfg_abase(ml_gm_cfg_abase), .gm_cfg_rsoff(ml_gm_cfg_rsoff),
        .gm_cfg_wsrc(ml_gm_cfg_wsrc),
        .gm_cfg_wbase(ml_gm_cfg_wbase),
        .gm_cfg_mbase(ml_gm_cfg_mbase),
        .gm_cfg_rsrow(ml_gm_cfg_rsrow),
        .gm_aw_we(ml_gm_aw_we),
        .gm_aw_row(ml_gm_aw_row),
        .gm_aw_addr(ml_gm_aw_addr),
        .gm_aw_data(ml_gm_aw_data), .gm_aw_wide(ml_gm_aw_wide), .gm_aw_wdw(ml_gm_aw_wdw),
        .gm_cfg_gelu(ml_gm_cfg_gelu),
        .gm_cfg_res(ml_gm_cfg_res),
        .gm_start(ml_gm_start),
        .gm_a_we(ml_gm_a_we),
        .gm_a_wsel(ml_gm_a_wsel),
        .gm_a_waddr(ml_gm_a_waddr),
        .gm_a_wdata(ml_gm_a_wdata),
        .gm_d_we(ml_gm_d_we),
        .gm_d_waddr(ml_gm_d_waddr),
        .gm_d_wdata(ml_gm_d_wdata),
        .gm_r_we(ml_gm_r_we),
        .gm_r_waddr(ml_gm_r_waddr),
        .gm_r_wdata(ml_gm_r_wdata),
        .gm_rs_we(ml_gm_rs_we),
        .gm_rs_waddr(ml_gm_rs_waddr),
        .gm_rs_wdata(ml_gm_rs_wdata),
        .gm_s2_we(ml_gm_s2_we),
        .gm_s2_waddr(ml_gm_s2_waddr),
        .gm_s2_wdata(ml_gm_s2_wdata),
        .gm_s_we(ml_gm_s_we),
        .gm_s_waddr(ml_gm_s_waddr),
        .gm_s_wdata(ml_gm_s_wdata),
        .gm_m_we(ml_gm_m_we),
        .gm_m_waddr(ml_gm_m_waddr),
        .gm_m_wdata(ml_gm_m_wdata),
        .gm_o_raddr(ml_gm_o_raddr),
        .gx_busy(gem_busy), .gx_done(gem_done), .gx_o_rdata(gem_o_rdata)
    );

    // ---------------- shared GEMM core: bus arbitration ----------------
    wire [16-1:0] gem_cfg_ks = (own == 3'd0) ? nq_gm_cfg_ks : (own == 3'd1) ? at_gm_cfg_ks : (own == 3'd2) ? pj_gm_cfg_ks : (own == 3'd3) ? ml_gm_cfg_ks : 0;
    wire [16-1:0] gem_cfg_mb = (own == 3'd0) ? nq_gm_cfg_mb : (own == 3'd1) ? at_gm_cfg_mb : (own == 3'd2) ? pj_gm_cfg_mb : (own == 3'd3) ? ml_gm_cfg_mb : 0;
    wire [16-1:0] gem_cfg_nb = (own == 3'd0) ? nq_gm_cfg_nb : (own == 3'd1) ? at_gm_cfg_nb : (own == 3'd2) ? pj_gm_cfg_nb : (own == 3'd3) ? ml_gm_cfg_nb : 0;
    wire [16-1:0] gem_cfg_nblk = (own == 3'd0) ? nq_gm_cfg_nblk : (own == 3'd1) ? at_gm_cfg_nblk : (own == 3'd2) ? pj_gm_cfg_nblk : (own == 3'd3) ? ml_gm_cfg_nblk : 0;
    wire [5-1:0] gem_cfg_shift1 = (own == 3'd0) ? nq_gm_cfg_shift1 : (own == 3'd1) ? at_gm_cfg_shift1 : (own == 3'd2) ? pj_gm_cfg_shift1 : (own == 3'd3) ? ml_gm_cfg_shift1 : 0;
    wire gem_cfg_out8 = (own == 3'd0) ? nq_gm_cfg_out8 : (own == 3'd1) ? at_gm_cfg_out8 : (own == 3'd2) ? pj_gm_cfg_out8 : (own == 3'd3) ? ml_gm_cfg_out8 : 0;
    wire gem_cfg_int8 = (own == 3'd0) ? nq_gm_cfg_int8 : (own == 3'd1) ? at_gm_cfg_int8 : (own == 3'd2) ? pj_gm_cfg_int8 : (own == 3'd3) ? ml_gm_cfg_int8 : 0;
    wire gem_cfg_wsrc = (own == 3'd0) ? nq_gm_cfg_wsrc : (own == 3'd1) ? at_gm_cfg_wsrc : (own == 3'd2) ? pj_gm_cfg_wsrc : (own == 3'd3) ? ml_gm_cfg_wsrc : 0;
    wire [32-1:0] gem_cfg_wbase = ((own == 3'd0) ? nq_gm_cfg_wbase : (own == 3'd1) ? at_gm_cfg_wbase : (own == 3'd2) ? pj_gm_cfg_wbase : (own == 3'd3) ? ml_gm_cfg_wbase : 0) + (own == 3'd4 ? 32'd0 : woff);
    wire [16-1:0] gem_cfg_mbase = ((own == 3'd0) ? nq_gm_cfg_mbase : (own == 3'd1) ? at_gm_cfg_mbase : (own == 3'd2) ? pj_gm_cfg_mbase : (own == 3'd3) ? ml_gm_cfg_mbase : 0) + (own == 3'd4 ? 16'd0 : moff);
    wire gem_cfg_rsrow = (own == 3'd0) ? nq_gm_cfg_rsrow : (own == 3'd1) ? at_gm_cfg_rsrow : (own == 3'd2) ? pj_gm_cfg_rsrow : (own == 3'd3) ? ml_gm_cfg_rsrow : 0;
    wire gem_aw_we = (own == 3'd0) ? nq_gm_aw_we : (own == 3'd1) ? at_gm_aw_we : (own == 3'd2) ? pj_gm_aw_we : (own == 3'd3) ? ml_gm_aw_we : 0;
    wire [16-1:0] gem_aw_row = (own == 3'd0) ? nq_gm_aw_row : (own == 3'd1) ? at_gm_aw_row : (own == 3'd2) ? pj_gm_aw_row : (own == 3'd3) ? ml_gm_aw_row : 0;
    wire [16-1:0] gem_aw_addr = (own == 3'd0) ? nq_gm_aw_addr : (own == 3'd1) ? at_gm_aw_addr : (own == 3'd2) ? pj_gm_aw_addr : (own == 3'd3) ? ml_gm_aw_addr : 0;
    wire [C*8-1:0] gem_aw_data = (own == 3'd0) ? nq_gm_aw_data : (own == 3'd1) ? at_gm_aw_data : (own == 3'd2) ? pj_gm_aw_data : (own == 3'd3) ? ml_gm_aw_data : 0;
    wire gem_aw_wide = (own == 3'd3) ? ml_gm_aw_wide : 1'b0; wire [VW*C*8-1:0] gem_aw_wdw = ml_gm_aw_wdw;   // R3b: only MLP does wide writes
    wire gem_cfg_gelu = (own == 3'd0) ? nq_gm_cfg_gelu : (own == 3'd1) ? at_gm_cfg_gelu : (own == 3'd2) ? pj_gm_cfg_gelu : (own == 3'd3) ? ml_gm_cfg_gelu : 0;
    wire gem_cfg_res = (own == 3'd0) ? nq_gm_cfg_res : (own == 3'd1) ? at_gm_cfg_res : (own == 3'd2) ? pj_gm_cfg_res : (own == 3'd3) ? ml_gm_cfg_res : 0;
    wire gem_start = (own == 3'd0) ? nq_gm_start : (own == 3'd1) ? at_gm_start : (own == 3'd2) ? pj_gm_start : (own == 3'd3) ? ml_gm_start : 0;
    wire gem_a_we = (own == 3'd0) ? nq_gm_a_we : (own == 3'd1) ? at_gm_a_we : (own == 3'd2) ? pj_gm_a_we : (own == 3'd3) ? ml_gm_a_we : 0;
    wire [16-1:0] gem_a_wsel = (own == 3'd0) ? nq_gm_a_wsel : (own == 3'd1) ? at_gm_a_wsel : (own == 3'd2) ? pj_gm_a_wsel : (own == 3'd3) ? ml_gm_a_wsel : 0;
    wire [16-1:0] gem_a_waddr = (own == 3'd0) ? nq_gm_a_waddr : (own == 3'd1) ? at_gm_a_waddr : (own == 3'd2) ? pj_gm_a_waddr : (own == 3'd3) ? ml_gm_a_waddr : 0;
    wire [8-1:0] gem_a_wdata = (own == 3'd0) ? nq_gm_a_wdata : (own == 3'd1) ? at_gm_a_wdata : (own == 3'd2) ? pj_gm_a_wdata : (own == 3'd3) ? ml_gm_a_wdata : 0;
    wire gem_d_we = (own == 3'd0) ? nq_gm_d_we : (own == 3'd1) ? at_gm_d_we : (own == 3'd2) ? pj_gm_d_we : (own == 3'd3) ? ml_gm_d_we : (h_we && h_sel == 5'd3);
    wire [32-1:0] gem_d_waddr = ((own == 3'd0) ? nq_gm_d_waddr : (own == 3'd1) ? at_gm_d_waddr : (own == 3'd2) ? pj_gm_d_waddr : (own == 3'd3) ? ml_gm_d_waddr : h_addr) + (own == 3'd4 ? 32'd0 : woff);
    wire [S*C*4-1:0] gem_d_wdata = (own == 3'd0) ? nq_gm_d_wdata : (own == 3'd1) ? at_gm_d_wdata : (own == 3'd2) ? pj_gm_d_wdata : (own == 3'd3) ? ml_gm_d_wdata : hd4;
    wire gem_r_we = (own == 3'd0) ? nq_gm_r_we : (own == 3'd1) ? at_gm_r_we : (own == 3'd2) ? pj_gm_r_we : (own == 3'd3) ? ml_gm_r_we : 0;
    wire [16-1:0] gem_r_waddr = (own == 3'd0) ? nq_gm_r_waddr : (own == 3'd1) ? at_gm_r_waddr : (own == 3'd2) ? pj_gm_r_waddr : (own == 3'd3) ? ml_gm_r_waddr : 0;
    wire [C*16-1:0] gem_r_wdata = (own == 3'd0) ? nq_gm_r_wdata : (own == 3'd1) ? at_gm_r_wdata : (own == 3'd2) ? pj_gm_r_wdata : (own == 3'd3) ? ml_gm_r_wdata : 0;
    wire gem_rs_we = (own == 3'd0) ? nq_gm_rs_we : (own == 3'd1) ? at_gm_rs_we : (own == 3'd2) ? pj_gm_rs_we : (own == 3'd3) ? ml_gm_rs_we : 0;
    wire [16-1:0] gem_rs_waddr = (own == 3'd0) ? nq_gm_rs_waddr : (own == 3'd1) ? at_gm_rs_waddr : (own == 3'd2) ? pj_gm_rs_waddr : (own == 3'd3) ? ml_gm_rs_waddr : 0;
    wire [16-1:0] gem_rs_wdata = (own == 3'd0) ? nq_gm_rs_wdata : (own == 3'd1) ? at_gm_rs_wdata : (own == 3'd2) ? pj_gm_rs_wdata : (own == 3'd3) ? ml_gm_rs_wdata : 0;
    wire gem_s2_we = (own == 3'd0) ? nq_gm_s2_we : (own == 3'd1) ? at_gm_s2_we : (own == 3'd2) ? pj_gm_s2_we : (own == 3'd3) ? ml_gm_s2_we : 0;
    wire [16-1:0] gem_s2_waddr = (own == 3'd0) ? nq_gm_s2_waddr : (own == 3'd1) ? at_gm_s2_waddr : (own == 3'd2) ? pj_gm_s2_waddr : (own == 3'd3) ? ml_gm_s2_waddr : 0;
    wire [5-1:0] gem_s2_wdata = (own == 3'd0) ? nq_gm_s2_wdata : (own == 3'd1) ? at_gm_s2_wdata : (own == 3'd2) ? pj_gm_s2_wdata : (own == 3'd3) ? ml_gm_s2_wdata : 0;
    wire gem_s_we = (own == 3'd0) ? nq_gm_s_we : (own == 3'd1) ? at_gm_s_we : (own == 3'd2) ? pj_gm_s_we : (own == 3'd3) ? ml_gm_s_we : (h_we && h_sel == 5'd4);
    wire [32-1:0] gem_s_waddr = ((own == 3'd0) ? nq_gm_s_waddr : (own == 3'd1) ? at_gm_s_waddr : (own == 3'd2) ? pj_gm_s_waddr : (own == 3'd3) ? ml_gm_s_waddr : h_addr) + (own == 3'd4 ? 32'd0 : woff);
    wire [S*C*4-1:0] gem_s_wdata = (own == 3'd0) ? nq_gm_s_wdata : (own == 3'd1) ? at_gm_s_wdata : (own == 3'd2) ? pj_gm_s_wdata : (own == 3'd3) ? ml_gm_s_wdata : hd4;
    wire gem_m_we = (own == 3'd0) ? nq_gm_m_we : (own == 3'd1) ? at_gm_m_we : (own == 3'd2) ? pj_gm_m_we : (own == 3'd3) ? ml_gm_m_we : ((h_we && h_sel == 5'd5) || pw4);
    wire [16-1:0] gem_m_waddr = ((own == 3'd0) ? nq_gm_m_waddr : (own == 3'd1) ? at_gm_m_waddr : (own == 3'd2) ? pj_gm_m_waddr : (own == 3'd3) ? ml_gm_m_waddr : (pw4 ? (pw_addr + cfg_moff_at) : ha)) + (own == 3'd4 ? 16'd0 : moff);
    wire [C*16-1:0] gem_m_wdata = (own == 3'd0) ? nq_gm_m_wdata : (own == 3'd1) ? at_gm_m_wdata : (own == 3'd2) ? pj_gm_m_wdata : (own == 3'd3) ? ml_gm_m_wdata : (pw4 ? pt_rd : hd16);
    wire [16-1:0] gem_o_raddr = (own == 3'd0) ? nq_gm_o_raddr : (own == 3'd1) ? at_gm_o_raddr : (own == 3'd2) ? pj_gm_o_raddr : (own == 3'd3) ? ml_gm_o_raddr : (cp_active ? src_addr : o_raddr);

    // ---------------- shared storage mem_sys (weight DRAM / SRAM): channel 0 = shared GEMM core ----------------
    // channel 0 = shared GEMM core, 1..6 = decode engine dec_core (GEMV weights / mult, K / K scale / V, read-modify-write for KV writes)
    wire ms_rq_v, ms_rq_src, ms_rq_ready, ms_rs_v; wire [31:0] ms_rq_addr; wire [S*C*4-1:0] ms_rs_d;
    wire [5:0] dc_rq_v, dc_rq_src; wire [6*32-1:0] dc_rq_addr;
    wire [6:0] all_rdy, all_rsv; wire [7*S*C*4-1:0] all_rsd;
    wire dc_dw_we; wire [31:0] dc_dw_addr; wire [S*C*4-1:0] dc_dw_data;
    assign ms_rq_ready = all_rdy[0];
    assign ms_rs_v = all_rsv[0];
    assign ms_rs_d = all_rsd[S*C*4-1:0];
    mem_sys #(.BW(S*C*4), .NCH(7), .LAT(LAT), .THR(THR), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH), .EXT_DRAM(EXT_DRAM)) msys (
        .clk(clk), .rst(rst),
        .dw_we(gem_d_we | dc_dw_we | at_kx_we), .dw_addr(dc_dw_we ? dc_dw_addr : at_kx_we ? at_kx_addr : gem_d_waddr),
        .dw_data(dc_dw_we ? dc_dw_data : at_kx_we ? at_kx_data : gem_d_wdata),
        .sw_we(gem_s_we), .sw_addr(gem_s_waddr), .sw_data(gem_s_wdata),
        .rq_v({dc_rq_v, ms_rq_v}), .rq_src({dc_rq_src, ms_rq_src}), .rq_addr({dc_rq_addr, ms_rq_addr}), .rq_ready(all_rdy),
        .rs_v(all_rsv), .rs_d(all_rsd),
        .xd_req_v(xd_req_v), .xd_req_addr(xd_req_addr), .xd_req_tag(xd_req_tag), .xd_req_ready(xd_req_ready),
        .xd_resp_v(xd_resp_v), .xd_resp_d(xd_resp_d), .xd_resp_tag(xd_resp_tag),
        .xd_we(xd_we), .xd_waddr(xd_waddr), .xd_wdata(xd_wdata)
    );

    gemm_top5 #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .EXT_MEM(1), .VW(VW), .NBUF(NBUF), .MAXNB(MAXNB), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH)) gem (
        .clk(clk), .rst(rst),
        .cfg_ks(gem_cfg_ks),
        .cfg_mb(gem_cfg_mb),
        .cfg_nb(gem_cfg_nb),
        .cfg_nblk(gem_cfg_nblk),
        .cfg_shift1(gem_cfg_shift1),
        .cfg_out8(gem_cfg_out8),
        .cfg_int8(gem_cfg_int8),
        .cfg_wsrc(gem_cfg_wsrc),
        .cfg_wbase(gem_cfg_wbase),
        .cfg_mbase(gem_cfg_mbase),
        .cfg_rsrow(gem_cfg_rsrow),
        .cfg_p14((own == 3'd1) && at_gm_cfg_p14),
        .cfg_acc((own == 3'd3) ? ml_gm_cfg_acc : 2'd0), .cfg_abase((own == 3'd3) ? ml_gm_cfg_abase : 16'd0), .cfg_rsoff((own == 3'd3) ? ml_gm_cfg_rsoff : 16'd0),
        .aw_we(gem_aw_we),
        .aw_row(gem_aw_row),
        .aw_addr(gem_aw_addr),
        .aw_data(gem_aw_data), .aw_wide(gem_aw_wide), .aw_wdw(gem_aw_wdw),
        .cfg_gelu(gem_cfg_gelu),
        .cfg_res(gem_cfg_res),
        .start(gem_start),
        .a_we(gem_a_we),
        .a_wsel(gem_a_wsel),
        .a_waddr(gem_a_waddr),
        .a_wdata(gem_a_wdata),
        .d_we(gem_d_we),
        .d_waddr(gem_d_waddr),
        .d_wdata(gem_d_wdata),
        .r_we(gem_r_we),
        .r_waddr(gem_r_waddr),
        .r_wdata(gem_r_wdata),
        .rs_we(gem_rs_we),
        .rs_waddr(gem_rs_waddr),
        .rs_wdata(gem_rs_wdata),
        .s2_we(gem_s2_we),
        .s2_waddr(gem_s2_waddr),
        .s2_wdata(gem_s2_wdata),
        .s_we(gem_s_we),
        .s_waddr(gem_s_waddr),
        .s_wdata(gem_s_wdata),
        .m_we(gem_m_we),
        .m_waddr(gem_m_waddr),
        .m_wdata(gem_m_wdata),
        .o_raddr(gem_o_raddr),
        .busy(gem_busy), .done(gem_done), .stall_cnt(),
        .o_rdata(gem_o_rdata),
        .ow_we(gem_ow_we), .ow_wa(gem_ow_wa), .ow_wd(gem_ow_wd),
        .mr_v(ms_rq_v), .mr_src(ms_rq_src), .mr_addr(ms_rq_addr), .mr_ready(ms_rq_ready),
        .ms_rv(ms_rs_v), .ms_rd(ms_rs_d)
    );

    // ---------------- decode engine dec_core ----------------
    localparam D_P1 = 24, D_W = 25;
    reg [15:0] dtok;                                  // current token position (set / incremented by the DTOK instruction, reset to 0, kept between programs)
    wire dc_busy, dc_done;
    assign dbg_dc_busy = dc_busy;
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
            .x_dw_we(dc_dw_we), .x_dw_addr(dc_dw_addr), .x_dw_data(dc_dw_data),
            .kvx_en(dc_kvx), .kvx_kb(dc_kxk), .kvx_ksb(dc_kxs), .kvx_vb(dc_kxv));
    end else begin : G_NODC
        assign dc_rq_v = 6'd0; assign dc_rq_src = 6'd0; assign dc_rq_addr = {6*32{1'b0}};
        assign dc_dw_we = 1'b0; assign dc_dw_addr = 32'd0; assign dc_dw_data = {S*C*4{1'b0}};
        assign dc_busy = 1'b0; assign dc_done = 1'b1; assign dv_rdata = {C*16{1'b0}};
        assign dc_kvx = 1'b0; assign dc_kxk = 32'd0; assign dc_kxs = 32'd0; assign dc_kxv = 32'd0;
    end endgenerate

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
            lp_depth <= 0; lp_cnt0 <= 0; lp_cnt1 <= 0; lp_idx0 <= 0; lp_idx1 <= 0; lp_st0 <= 0; lp_st1 <= 0;
            pl_dst <= 0; pl_cnt <= 0; pl_src <= 0; pl_off <= 0; pk <= 0; pc <= 0; dtok <= 0;
        end else begin
            nq_start <= 0; at_start <= 0; pj_start <= 0; ml_start <= 0;
            case (state)
                Y_IDLE: if (start) begin busy <= 1; done <= 0; jb <= 0; hh <= 0; pc <= 0; lp_depth <= 0; state <= F_F0; end
                F_F0: state <= F_DEC;
                F_DEC: begin
                    pc <= pc + 1;
                    case (insn[63:56])
                        8'd0, 8'd1, 8'd8: state <= F_F0;                             // NOP / SETREG / ADDREG
                        8'd2: begin jb <= insn[49:48]; state <= Y_NS; end             // RUN_NQ
                        8'd3: begin hh <= (insn[47:32] == 16'hFFFF) ? ((lp_depth == 2'd2) ? lp_idx1 : lp_idx0) : insn[47:32]; start_copy(insn[50:48]); end   // COPY
                        8'd4: state <= Y_AS;                                          // RUN_ATTN
                        8'd5: state <= Y_PS;                                          // RUN_PJ
                        8'd6: state <= Y_MS;                                          // RUN_MLP
                        8'd9: begin                                                   // LOOP
                            if (lp_depth == 2'd0) begin lp_st0 <= pc + 16'd1; lp_cnt0 <= insn[31:0]; lp_idx0 <= 0; lp_depth <= 2'd1; end
                            else begin lp_st1 <= pc + 16'd1; lp_cnt1 <= insn[31:0]; lp_idx1 <= 0; lp_depth <= 2'd2; end
                            state <= F_F0;
                        end
                        8'd10: begin                                                  // ENDLOOP
                            if (lp_depth == 2'd2) begin
                                if ({16'd0, lp_idx1} + 32'd1 < lp_cnt1) begin lp_idx1 <= lp_idx1 + 16'd1; pc <= lp_st1; end
                                else lp_depth <= 2'd1;
                            end else if (lp_depth == 2'd1) begin
                                if ({16'd0, lp_idx0} + 32'd1 < lp_cnt0) begin lp_idx0 <= lp_idx0 + 16'd1; pc <= lp_st0; end
                                else lp_depth <= 2'd0;
                            end
                            state <= F_F0;
                        end
                        8'd11: state <= L_R1;                                         // LDREG
                        8'd12: begin pl_dst <= insn[50:48]; pl_cnt <= insn[47:32]; pl_src <= insn[15:0]; pl_off <= insn[31:16]; pk <= 0; state <= L_PL; end // LDPAR
                        8'd13, 8'd16: state <= F_F0;                                  // DARG / DARGT (write dec_core parameters)
                        8'd14: state <= D_W;                                          // DCMD
                        8'd15: state <= D_P1;                                         // DARGP
                        8'd17: begin dtok <= insn[48] ? (dtok + insn[15:0]) : insn[15:0]; state <= F_F0; end   // DTOK
                        8'd7: begin busy <= 0; done <= 1; state <= Y_IDLE; end        // HALT
                        default: begin busy <= 0; done <= 1; state <= Y_IDLE; end
                    endcase
                end
                L_R1: state <= F_F0;
                L_PL: begin pk <= pk + 16'd1; if (pk == pl_cnt - 16'd1) state <= L_PD; end
                L_PD: state <= F_F0;
                D_P1: state <= F_F0;
                D_W: if (dc_done) state <= F_F0;
                Y_NS: begin own <= 3'd0; nq_start <= 1; state <= Y_NI1; end
                Y_NI1: state <= Y_NI2;
                Y_NI2: state <= Y_NW;
                Y_NW: if (nq_done) begin own <= 3'd4; state <= F_F0; end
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
                    if (cp_last) state <= F_F0;
                end
                Y_AS: begin own <= 3'd1; at_start <= 1; state <= Y_AI1; end
                Y_AI1: state <= Y_AI2;
                Y_AI2: state <= Y_AW;
                Y_AW: if (at_done) begin own <= 3'd4; state <= F_F0; end
                Y_PS: begin own <= 3'd2; pj_start <= 1; state <= Y_PI1; end
                Y_PI1: state <= Y_PI2;
                Y_PI2: state <= Y_PW;
                Y_PW: if (pj_done) begin own <= 3'd4; state <= F_F0; end
                Y_MS: begin own <= 3'd3; ml_start <= 1; state <= Y_MI1; end
                Y_MI1: state <= Y_MI2;
                Y_MI2: state <= Y_MW;
                Y_MW: if (ml_done) begin own <= 3'd4; state <= F_F0; end
                default: state <= Y_IDLE;
            endcase
        end
    end
endmodule
