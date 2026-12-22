`timescale 1ns/1ps
// npu_array v3b (v3 + parameter NBT, default behavior unchanged):
// npu_array v3: array built from npu_tile (NCL clusters x NB tiles per cluster). Ports identical to v2b, plus internal DRAM request flow control.
//   v2b -> v3: the chain registers next to each block (dq / decode / uq) moved into npu_tile (128 copies of the same macro, block number tied as a constant via tile_id);
//     the top level keeps only the top-level input registers + 8 cluster heads (cluster-chain forwarding registers, DRAM port registers, read-request FIFO, upstream cluster chain).
//   DRAM read-request flow control (credits): requests handed over by block 0 of each cluster enter the cluster head's CR-entry FIFO; each time the FIFO issues a request to the DRAM port (cl_mr_v & cl_mr_ready),
//     the next cycle sends a "credit return" pulse down the chain (the former ready bit), and the tile's credit counter +1. The hard block sees mr_ready = credits != 0,
//     so the FIFO never holds more than CR requests and cannot overflow; the 16 tiles of a cluster see the same return pulses and stay in sync.
//   Readback o_rdata: read after the read address / block number has been held >= RDLAT cycles. busy / done: busy = 1 / done = 0 within GUARD cycles after start.
//   v5 tile (chain repeaters): farthest tile round trip about 8 + 2x15 + 2x15 + 8 = 76 cycles, GUARD 128 (was 64).
//   v8 tile (REP = 2, one more stage on each of the three chains): readback round trip of the farthest tile (cluster 7, block 15), counted stage by stage =
//     top 1 + cluster chain 8 + downstream 3x15 + local 3 (u_dql / u_dlm / u_dl) + hard-block synchronous read 1 + upstream 3x16 + cluster head 1 + upstream cluster chain 7 + o_rdata 1 = 115 cycles
//     (v7: 83 cycles). GUARD and the host readback wait (cycles the read address / block number is held) both changed to 192 (gcnt 8 bits, max 255). ** External interface change: host readback must wait 192 cycles. **
module npu_array #(
    parameter NCL = 8, parameter NB = 16,
    parameter C = 16, parameter S = 8,
    parameter AW8 = C * 8, parameter WW = S * C * 4, parameter OW = C * 16,
    parameter GUARD = 192, parameter CR = 16,
    parameter REP = 2,                                 // passed to npu_tile (0 / 1 / 2)
    parameter NBT = NB                                 // v3b: number of tiles actually placed per cluster (default = NB). The 2-tile trial uses NBT 2:
                                                       //   the tile parameter is still NB (16), same widths as the frozen tile macro; only the first NBT are placed on the chain
) (
    input clk, input rst,
    input h_we, input [7:0] h_blk, input [3:0] h_sel, input [31:0] h_addr, input [15:0] h_aux, input h_wide, input [WW-1:0] h_data,
    input [15:0] cfg_ks, input [15:0] cfg_mb, input [15:0] cfg_nb, input [15:0] cfg_nblk, input [4:0] cfg_shift1,
    input cfg_out8, input cfg_int8, input cfg_wsrc, input [31:0] cfg_wbase, input [15:0] cfg_mbase, input cfg_rsrow,
    input cfg_gelu, input cfg_res, input [1:0] cfg_acc, input [15:0] cfg_rsoff, input [15:0] cfg_abase, input cfg_p14,
    input start, input [NCL*NB-1:0] st_mask,
    output reg busy, output reg done,
    input [15:0] o_raddr, input [7:0] o_blk, output reg [OW-1:0] o_rdata,
    output [NCL-1:0] cl_mr_v, output [NCL-1:0] cl_mr_src, output [NCL*32-1:0] cl_mr_addr, input [NCL-1:0] cl_mr_ready,
    input [NCL-1:0] cl_ms_rv, input [NCL*WW-1:0] cl_ms_rd,
    input [NCL*4-1:0] ow_blk,
    output reg [NCL-1:0] cl_ow_we, output reg [NCL*20-1:0] cl_ow_wa, output reg [NCL*OW-1:0] cl_ow_wd
);
    localparam NT = NCL * NB;
    localparam CFGW = 16*4 + 5 + 3 + 32 + 16 + 1 + 2 + 2 + 16 + 16 + 1;
    localparam DW = 1 + 1 + 8 + 4 + 32 + 16 + 1 + WW + 1 + 16 + 8 + CFGW;
    localparam BW = DW + NB + 4 + 1 + 1 + WW;
    localparam UW = OW + 1 + 20 + OW + 1 + 1;
    localparam [UW-1:0] UIDLE = {{OW{1'b0}}, 1'b0, 20'd0, {OW{1'b0}}, 1'b0, 1'b1};
    localparam LCR = $clog2(CR);

    reg [DW-1:0] t_d; reg [NT-1:0] t_mask;
    always @(posedge clk) begin
        t_d <= {rst, rst ? 1'b0 : h_we, h_blk, h_sel, h_addr, h_aux, h_wide, h_data, rst ? 1'b0 : start, o_raddr, o_blk,
                cfg_ks, cfg_mb, cfg_nb, cfg_nblk, cfg_shift1, cfg_out8, cfg_int8, cfg_wsrc, cfg_wbase, cfg_mbase, cfg_rsrow,
                cfg_gelu, cfg_res, cfg_acc, cfg_rsoff, cfg_abase, cfg_p14};
        t_mask <= st_mask;
    end
    wire t_rst = t_d[DW-1];
    wire [NCL*DW-1:0] cd_q; wire [NCL*NT-1:0] cm_q; wire [NCL*UW-1:0] cu_q;

    genvar c, b;
    generate
        for (c = 0; c < NCL; c = c + 1) begin : CL
            // ---- cluster head: cluster-chain forwarding (not merged)
            wire [DW-1:0] cd_in; wire [NT-1:0] cm_in;
            if (c == 0) begin : H0 assign cd_in = t_d; assign cm_in = t_mask; end
            else begin : HN assign cd_in = cd_q[(c-1)*DW +: DW]; assign cm_in = cm_q[(c-1)*NT +: NT]; end
            wire [DW-1:0] cd; wire [NT-1:0] cm;
            pipe_reg #(.W(DW + NT)) u_cd (.clk(clk), .d({cd_in, cm_in}), .q({cd, cm}));
            assign cd_q[c*DW +: DW] = cd; assign cm_q[c*NT +: NT] = cm;
            wire h_rst = cd[DW-1];
            // ---- cluster head: read-request FIFO (requests handed over by block 0 -> DRAM port); a credit return is sent on dequeue
            wire [NB*1-1:0] mv; wire [NB*1-1:0] ms; wire [NB*32-1:0] ma;
            reg [32:0] fq [0:CR-1];
            reg [LCR:0] fcnt; reg [LCR-1:0] fwp, frp;
            wire f_deq = (fcnt != 0) && cl_mr_ready[c];
            wire f_enq = mv[0];
            assign cl_mr_v[c] = (fcnt != 0);
            assign {cl_mr_src[c], cl_mr_addr[c*32 +: 32]} = fq[frp];
            reg k_cr, k_rv; reg [WW-1:0] k_rd; reg [3:0] k_owb;
            always @(posedge clk) begin
                if (h_rst) begin fcnt <= 0; fwp <= 0; frp <= 0; end
                else begin
                    if (f_enq) begin fq[fwp] <= {ms[0], ma[31:0]}; fwp <= fwp + 1'b1; end
                    if (f_deq) frp <= frp + 1'b1;
                    fcnt <= fcnt + f_enq - f_deq;
                end
                k_cr <= !h_rst && f_deq; k_rv <= cl_ms_rv[c]; k_rd <= cl_ms_rd[c*WW +: WW]; k_owb <= ow_blk[c*4 +: 4];
            end
            wire [BW-1:0] head = {cd, cm[c*NB +: NB], k_owb, k_cr, k_rv, k_rd};
            // ---- tile chain
            wire [NB*BW-1:0] dn; wire [NB*UW-1:0] up;
            for (b = 0; b < NBT; b = b + 1) begin : BK
                localparam [7:0] TID = c * NB + b;   // tile_id tied as a constant (8 bits, avoids width-mismatch warnings)
                wire [BW-1:0] din; wire [UW-1:0] uin;
                if (b == 0) begin : D0 assign din = head; end else begin : DN assign din = dn[(b-1)*BW +: BW]; end
                if (b == NBT - 1) begin : U0 assign uin = UIDLE; end else begin : UN assign uin = up[(b+1)*UW +: UW]; end
                npu_tile #(.NB(NB), .C(C), .S(S), .CR(CR), .REP(REP)) u_t (
                    .clk(clk), .tile_id(TID),
                    .dn_in(din), .dn_out(dn[b*BW +: BW]), .up_in(uin), .up_out(up[b*UW +: UW]),
                    .mr_v_o(mv[b]), .mr_src_o(ms[b]), .mr_addr_o(ma[b*32 +: 32]));
            end
            // ---- cluster head: upstream enters the cluster chain, output write stream leaves through the cluster port
            wire [UW-1:0] p = up[0 +: UW];
            wire [OW-1:0] p_ro, p_owd; wire p_owe, p_busy, p_done; wire [19:0] p_owa;
            assign {p_ro, p_owe, p_owa, p_owd, p_busy, p_done} = p;
            wire [UW-1:0] cuin;
            if (c == NCL - 1) begin : CU0 assign cuin = UIDLE; end else begin : CUN assign cuin = cu_q[(c+1)*UW +: UW]; end
            wire [OW-1:0] n_ro = cuin[UW-1 -: OW]; wire n_busy = cuin[1], n_done = cuin[0];
            wire [7:0] c_oblk = cd[CFGW +: 8];
            reg [UW-1:0] cu;
            always @(posedge clk) begin
                cl_ow_we[c] <= p_owe; cl_ow_wa[c*20 +: 20] <= p_owa; cl_ow_wd[c*OW +: OW] <= p_owd;
                cu <= {(c_oblk[6:4] == c) ? p_ro : n_ro, 1'b0, 20'd0, {OW{1'b0}}, p_busy | n_busy, p_done & n_done};
            end
            assign cu_q[c*UW +: UW] = cu;
        end
    endgenerate

    wire t_st = t_d[DW-1-(1+1+8+4+32+16+1+WW)];
    reg [7:0] gcnt;
    always @(posedge clk) begin
        if (rst) gcnt <= 0; else if (t_st) gcnt <= GUARD; else if (gcnt != 0) gcnt <= gcnt - 1;
        o_rdata <= cu_q[UW-1 -: OW];
        busy <= rst ? 1'b0 : (gcnt != 0) | t_st | cu_q[1];
        done <= rst ? 1'b0 : (gcnt == 0) & !t_st & cu_q[0];
    end
endmodule
