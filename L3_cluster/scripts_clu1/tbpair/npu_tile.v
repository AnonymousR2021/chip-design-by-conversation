`timescale 1ns/1ps
// npu_tile: the basic brick of the whole chip = 1 gemm_top5 hard block + the chain registers next to it (downstream forward / local decode / upstream return) + DRAM read-request credit counter.
//   All 128 tiles are the same macro: the block number is not hard-coded but tied as a constant on the tile_id pins at the top level; the start mask shifts right by one per hop (this tile looks only at bit 0).
//   All ports are registered at the tile edge: entering the tile goes straight into dq / dl / decode registers, leaving comes from dq / uq / mr registers; only a short wire runs between tiles.
//   v4 (after the first tile P&R): the downstream forward register u_dq only passes to the right; the fields used by this tile's hard block get a separate copy u_dl. In v3 u_dq drove both dn_out and the whole hard block,
//     was pulled toward the hard block, and dn_out got a long wire (-1017 ps after CTS). Cycle-by-cycle behavior same as v3; each tile gains 1262 flip-flop bits.
//   v5 (REP = 1): one more repeater register stage on each of the downstream / upstream chains inside the tile (u_dm / u_um), so one cycle covers only half a tile (v4 after routing, tile-to-tile
//     setup -347 ps @ 1 GHz: 785 um cannot be covered in one cycle). Downstream / upstream each 1 cycle longer per tile; local decode / local copies still come from dn_in,
//     so each tile only sees its input sequence shifted later as a whole; the credit round trip (only block 0 of each cluster sends requests out of the cluster) is unchanged, CR needs no change.
//     GUARD / readback wait of the top-level npu_array must cover the longer chain (farthest tile round trip about 80 cycles). REP = 0 is the same as v4.
//   v8 (REP = 2): one more stage on each of the three chains, distance per cycle drops from about 1000 um to about 600 um (tilev10c / v10f: lower metal reaches only
//     about 1100 um per cycle; longest segments u_dl 1082 / uq 1062 / u_dm 832 um, margin nearly 0). Downstream u_dq -> u_dm -> u_dm2 -> dn_out;
//     upstream uq -> u_um -> u_um2 -> up_out; local u_dql -> u_dlm -> (decode / u_dl / sel) -> hard block. Everything on the local path starts from u_dlm,
//     so write enable / data / start / mask / upstream select are still aligned in the same cycle, just one cycle later overall. Each tile gains 1292 + 535 + 1277 = 3104 flip-flop bits.
//     Farthest-tile readback round trip (incl. the hard block's 1-cycle synchronous read) goes from 83 to 115 cycles, so npu_array's GUARD / readback wait become 192.
//     REP = 0 / 1 are cycle-identical to v7 (no u_dlm).
//   DRAM read requests use credit flow control (see tile interface notes): the hard block sees mr_ready = local credits != 0; each handed-over request -1,
//   +1 when the "credit return" bit (former ready bit) in the downstream chain is 1. The 16 tiles of a cluster see the same return pulses on their own timelines, so they stay in sync.
//   Layout of the downstream fields (BW bits) and upstream fields (UW bits) is identical to npu_array v2b.
`ifndef PIPE_REG_DEFINED
`define PIPE_REG_DEFINED
(* keep_hierarchy *)
module pipe_reg #(parameter W = 1) (input clk, input [W-1:0] d, output reg [W-1:0] q);
    always @(posedge clk) q <= d;
endmodule
`endif
(* keep_hierarchy *)
module npu_tile #(
    parameter NB = 16, parameter C = 16, parameter S = 8,
    parameter AW8 = C * 8, parameter WW = S * C * 4, parameter OW = C * 16,
    parameter CR = 16,                                 // initial credits = depth of the cluster-head request FIFO
    parameter REP = 2,                                 // 0: no repeaters; 1 (v5): one stage each downstream / upstream; 2 (v8): one more stage each downstream / upstream / local
    parameter CFGW = 16*4 + 5 + 3 + 32 + 16 + 1 + 2 + 2 + 16 + 16 + 1,
    parameter DW = 1 + 1 + 8 + 4 + 32 + 16 + 1 + WW + 1 + 16 + 8 + CFGW,
    parameter BW = DW + NB + 4 + 1 + 1 + WW,            // downstream fields (same as npu_array v2b)
    parameter UW = OW + 1 + 20 + OW + 1 + 1             // upstream fields
) (
    input clk,
    input [7:0] tile_id,
    input  [BW-1:0] dn_in, output [BW-1:0] dn_out,
    input  [UW-1:0] up_in, output [UW-1:0] up_out,
    output reg mr_v_o, output reg mr_src_o, output reg [31:0] mr_addr_o   // read request handed over (only block 0 of each cluster is connected)
);
    localparam [3:0] W_AW = 4'd0, W_A = 4'd1, W_D = 4'd2, W_R = 4'd3, W_RS = 4'd4, W_S2 = 4'd5, W_S = 4'd6, W_M = 4'd7;

    // ---- v6: the cross-tile path ends at u_dq (input registered as-is, no logic in between; u_dq sits right next to the dn_in pins).
    //   Local decode / local copies / mask shift all start from dq (tile-internal paths with a full cycle). Downstream forwarded values and cycle counts are identical to v5;
    //   the local path (write enable / local copies / start) takes effect one cycle later than in v5.
    // ---- v7: u_dq duplicated. u_dq only forwards downstream (-> mask shift -> u_dm, crossing the hard block once, no branch in between);
    //   u_dql serves only local use (decode / local copies / upstream select), side by side with u_dq next to dn_in. Both connect directly to dn_in (cross-tile paths still end at a register).
    //   In v6 dq fed both u_dm on the right and u_dl on the left; buffering during placement put the branch point on the right, so the u_dl path crossed the hard block and back.
    //   Function / cycle counts identical to v6 (u_dql holds exactly the fields of dq needed locally).
    wire [BW-1:0] dq;
    pipe_reg #(.W(BW)) u_dq (.clk(clk), .d(dn_in), .q(dq));
    wire [BW-1:0] fwd;
    wire f_rst, f_we, f_wide, f_st, f_cr, f_rv; wire [7:0] f_blk, f_oblk; wire [3:0] f_sel, f_owb; wire [31:0] f_addr;
    wire [15:0] f_aux, f_oraddr; wire [WW-1:0] f_data, f_rd; wire [CFGW-1:0] f_cfg; wire [NB-1:0] f_mask;
    assign {f_rst, f_we, f_blk, f_sel, f_addr, f_aux, f_wide, f_data, f_st, f_oraddr, f_oblk, f_cfg, f_mask, f_owb, f_cr, f_rv, f_rd} = dq;
    // downstream forward: mask shifted right by one, sent to the tile on the right (wiring only)
    assign fwd = {f_rst, f_we, f_blk, f_sel, f_addr, f_aux, f_wide, f_data, f_st, f_oraddr, f_oblk, f_cfg, 1'b0, f_mask[NB-1:1], f_owb, f_cr, f_rv, f_rd};
    // ---- local copy (u_dql): fields needed locally (mask needs only bit 0)
    wire n_rst, n_we, n_wide, n_st, n_cr, n_rv; wire [7:0] n_blk, n_oblk; wire [3:0] n_sel, n_owb; wire [31:0] n_addr;
    wire [15:0] n_aux, n_oraddr; wire [WW-1:0] n_data, n_rd; wire [CFGW-1:0] n_cfg; wire [NB-1:0] n_mask;
    assign {n_rst, n_we, n_blk, n_sel, n_addr, n_aux, n_wide, n_data, n_st, n_oraddr, n_oblk, n_cfg, n_mask, n_owb, n_cr, n_rv, n_rd} = dn_in;
    localparam QW = 1 + 1 + 8 + 4 + 32 + 16 + 1 + WW + 1 + 16 + 8 + CFGW + 1 + 4 + 1 + 1 + WW;
    wire [QW-1:0] dql0, dql;
    pipe_reg #(.W(QW)) u_dql (.clk(clk), .d({n_rst, n_we, n_blk, n_sel, n_addr, n_aux, n_wide, n_data, n_st, n_oraddr, n_oblk, n_cfg, n_mask[0], n_owb, n_cr, n_rv, n_rd}), .q(dql0));
    // v8: local chain repeater (REP >= 2). Everything used locally (decode / u_dl / sel / start / mask) starts from dql, so it is all one cycle later and still aligned.
    generate if (REP >= 2) begin : LREP
        pipe_reg #(.W(QW)) u_dlm (.clk(clk), .d(dql0), .q(dql));
    end else begin : LNOREP
        assign dql = dql0;
    end endgenerate
    // ---- split fields (from dql)
    wire i_rst, i_we, i_wide, i_st, i_cr, i_rv, i_m0; wire [7:0] i_blk, i_oblk; wire [3:0] i_sel, i_owb; wire [31:0] i_addr;
    wire [15:0] i_aux, i_oraddr; wire [WW-1:0] i_data, i_rd; wire [CFGW-1:0] i_cfg;
    assign {i_rst, i_we, i_blk, i_sel, i_addr, i_aux, i_wide, i_data, i_st, i_oraddr, i_oblk, i_cfg, i_m0, i_owb, i_cr, i_rv, i_rd} = dql;
    wire hit = i_we && (i_blk == tile_id || i_blk == 8'hFF);
    // stage-1 name DREP.u_dm is the same as in v5 ~ v7; v8's stage 2 is DREP.R2.u_dm2 (nested generate, so the two branches do not share a name).
    generate if (REP >= 1) begin : DREP
        wire [BW-1:0] dm;
        pipe_reg #(.W(BW)) u_dm (.clk(clk), .d(fwd), .q(dm));             // v5: downstream repeater (v8: stage 1)
        if (REP >= 2) begin : R2
            pipe_reg #(.W(BW)) u_dm2 (.clk(clk), .d(dm), .q(dn_out));     // v8: downstream repeater stage 2
        end else begin : R1
            assign dn_out = dm;
        end
    end else begin : DNOREP
        assign dn_out = fwd;
    end endgenerate
    reg aw_we, a_we, d_we, r_we, rs_we, s2_we, s_we, m_we, st, my_mask;
    always @(posedge clk) begin
        aw_we <= hit && i_sel == W_AW; a_we <= hit && i_sel == W_A; d_we <= hit && i_sel == W_D; r_we <= hit && i_sel == W_R;
        rs_we <= hit && i_sel == W_RS; s2_we <= hit && i_sel == W_S2; s_we <= hit && i_sel == W_S; m_we <= hit && i_sel == W_M;
        st <= i_st && i_m0; my_mask <= i_m0;
    end
    // ---- local copy (v4; v6 takes it from dq, one cycle later than v5): fields used by the hard block get their own register u_dl.
    //   u_dq drives only dn_out (fanout 1, placed along a straight line, easy to buffer); u_dl drives the hard block (large fanout, placed next to it). Both are inside keep_hierarchy
    //   pipe_reg, so synthesis does not merge them for having "identical inputs". Fields this tile does not use (we / blk / sel / st / mask) are not in the local copy (decode has its own registers).
    //   v7: oblk / owb no longer go into u_dl; they are only compared with tile_id to select upstream data. The comparison result is registered directly (sel_ro / sel_ow, same cycle as u_dl),
    //   placed next to uq -- in v6 "oblk == tile_id" was a select wire that crossed the hard block and then fanned out to 256 bits. Function unchanged (tile_id is a constant).
    localparam LW = 1 + 32 + 16 + 1 + WW + 16 + CFGW + 1 + 1 + WW;
    wire [LW-1:0] lq;
    pipe_reg #(.W(LW)) u_dl (.clk(clk), .d({i_rst, i_addr, i_aux, i_wide, i_data, i_oraddr, i_cfg, i_cr, i_rv, i_rd}), .q(lq));
    wire brst, wide, cr, rv; wire [31:0] addr;
    wire [15:0] aux, oraddr; wire [WW-1:0] data, rd; wire [CFGW-1:0] cfg;
    assign {brst, addr, aux, wide, data, oraddr, cfg, cr, rv, rd} = lq;
    reg sel_ro, sel_ow;
    always @(posedge clk) begin sel_ro <= (i_oblk == tile_id); sel_ow <= (i_owb == tile_id[3:0]); end
    wire [15:0] f_ks, f_mb, f_nb, f_nblk, f_mbase, f_rsoff, f_abase; wire [4:0] f_shift1; wire [31:0] f_wbase; wire [1:0] f_acc;
    wire f_out8, f_int8, f_wsrc, f_rsrow, f_gelu, f_res, f_p14;
    assign {f_ks, f_mb, f_nb, f_nblk, f_shift1, f_out8, f_int8, f_wsrc, f_wbase, f_mbase, f_rsrow,
            f_gelu, f_res, f_acc, f_rsoff, f_abase, f_p14} = cfg;
    // ---- DRAM read-request credits
    reg [5:0] credit;
    wire g_mr_v, g_mr_src; wire [31:0] g_mr_addr;
    wire g_rdy = (credit != 0);
    wire acc = g_mr_v & g_rdy;
    always @(posedge clk) begin
        if (brst) credit <= CR;
        else credit <= credit - {5'd0, acc} + {5'd0, cr};
        mr_v_o <= !brst && acc; mr_src_o <= g_mr_src; mr_addr_o <= g_mr_addr;
    end
    // ---- hard block
    wire [31:0] stall_unused; wire b_busy, b_done, ow_we_w;
    wire [OW-1:0] b_ordata, ow_wd_w; wire [19:0] ow_wa_w;
    gemm_top5 u (
        .clk(clk), .rst(brst),
        .cfg_ks(f_ks), .cfg_mb(f_mb), .cfg_nb(f_nb), .cfg_nblk(f_nblk), .cfg_shift1(f_shift1), .cfg_out8(f_out8), .cfg_int8(f_int8),
        .cfg_wsrc(f_wsrc), .cfg_wbase(f_wbase), .cfg_mbase(f_mbase), .cfg_rsrow(f_rsrow),
        .aw_we(aw_we), .aw_row(aux), .aw_addr(addr[15:0]), .aw_data(data[AW8-1:0]), .aw_wide(wide), .aw_wdw(data[AW8-1:0]),
        .cfg_gelu(f_gelu), .cfg_res(f_res), .start(st), .cfg_acc(f_acc), .cfg_rsoff(f_rsoff), .cfg_abase(f_abase), .cfg_p14(f_p14),
        .busy(b_busy), .done(b_done), .stall_cnt(stall_unused),
        .a_we(a_we), .a_wsel(aux), .a_waddr(addr[15:0]), .a_wdata(data[7:0]),
        .d_we(d_we), .d_waddr(addr), .d_wdata(data),
        .r_we(r_we), .r_waddr(addr[15:0]), .r_wdata(data[OW-1:0]),
        .rs_we(rs_we), .rs_waddr(addr[15:0]), .rs_wdata(data[15:0]),
        .s2_we(s2_we), .s2_waddr(addr[15:0]), .s2_wdata(data[4:0]),
        .s_we(s_we), .s_waddr(addr), .s_wdata(data),
        .m_we(m_we), .m_waddr(addr[15:0]), .m_wdata(data[OW-1:0]),
        .o_raddr(oraddr), .o_rdata(b_ordata),
        .ow_we(ow_we_w), .ow_wa(ow_wa_w), .ow_wd(ow_wd_w),
        .mr_v(g_mr_v), .mr_src(g_mr_src), .mr_addr(g_mr_addr), .mr_ready(g_rdy),
        .ms_rv(rv), .ms_rd(rd));
    // ---- upstream: right tile -> this tile -> left
    wire [OW-1:0] u_ro, u_owd; wire u_owe, u_busy, u_done; wire [19:0] u_owa;
    assign {u_ro, u_owe, u_owa, u_owd, u_busy, u_done} = up_in;
    reg [UW-1:0] uq;
    always @(posedge clk)
        uq <= {sel_ro ? b_ordata : u_ro,
               sel_ow ? {ow_we_w, ow_wa_w, ow_wd_w} : {u_owe, u_owa, u_owd},
               b_busy | u_busy, (b_done | ~my_mask) & u_done};
    // stage-1 name UREP.u_um unchanged; v8's stage 2 is UREP.R2.u_um2.
    generate if (REP >= 1) begin : UREP
        wire [UW-1:0] um;
        pipe_reg #(.W(UW)) u_um (.clk(clk), .d(uq), .q(um));              // v5: upstream repeater (v8: stage 1)
        if (REP >= 2) begin : R2
            pipe_reg #(.W(UW)) u_um2 (.clk(clk), .d(um), .q(up_out));     // v8: upstream repeater stage 2
        end else begin : R1
            assign up_out = um;
        end
    end else begin : UNOREP
        assign up_out = uq;
    end endgenerate
endmodule
