`timescale 1ns/1ps
// v3 (12-12): glue_s2 gets a falling-edge lockup stage s3 (see glue_s2 notes). Glue flip-flops 24,497 + 8 x 767 = 30,633 (6,136 of them falling-edge).
// npu_chip v2 (12-10, plan A+, confirmed by user): 128-tile chip = 8 frozen 16-tile cores (npu_array NCL 1, NBT 16; clu_frozen_v1) + top-level glue.
//   v1 (12-07) glue: broadcast s1 (chip center) -> s2 (per core, next to the core); readback / busy / done collected in one stage at the center. Chip clock tree (36757018) + measurement (36778183):
//     repeated top-level long wires: SS about 0.8 ~ 1.2 ns/mm, FF about 0.55 ns/mm; one 1.429 ns cycle reaches at most about 1 mm. s1 -> farthest s2 is 3.2 ~ 4.4 mm
//     (SS setup -3.7 / -4.1 ns, FF also -1.8 ns); core select s1_oblk -> o_rdata detours 15.8 mm (-12.9 ns); core -> center busy / done / o_rdata -2.9 / -3.5 ns.
//   v2 (industry practice: pipeline long top-level signals every ~0.5 mm; capture slow signals coming out of a core next to the core):
//     Broadcast: s1 (center) splits into an upper and a lower repeater chain; one repeater R_k next to each core, one repeater M_k midway between adjacent cores (segment about 0.5 ~ 0.75 mm),
//       s2 of core k takes from R_k (same location). Lower chain (cores 0 ~ H-1): s1 -> R_{H-1} -> M_{H-2} -> R_{H-2} -> ... -> M_0 -> R_0;
//       upper (cores H ~ NCL-1): s1 -> R_H -> M_{H+1} -> R_{H+1} -> ... -> M_{NCL-1} -> R_{NCL-1}. (H = NCL / 2)
//       The lower chain carries only the lower cores' st_mask, likewise the upper. Stages seen by core k (incl. s1, s2): 3 + 2 * |cores from k to center| -> 8 cores: 3 / 5 / 7 / 9.
//       Different per-core latency is functionally fine: each core's writes arrive in order; broadcast write / start / cfg reach far cores a few cycles later; done is masked by GUARD (see below).
//     Readback / busy / done: u_loc next to each core: readback l_rd <= (this core selected) ? core o_rdata : 0 (select bit osel computed in this core's s2; no core-select wire from the center any more);
//       busy / done two-stage synchronized (b1 -> b2). Then collected toward the center along the same locations (R_k merges this core, M_k only pipelines): readback OR-ed (only one core is selected,
//       the rest are 0), busy OR, done AND. Center: o_rdata <= lower | upper; busy / done written as in v1 (cgcnt start guard).
//     Constraints (chip SDC): core o_rdata -> u_loc.l_rd multicycle (block number / address held RDW = 192 cycles during host readback, core output constant; see step_chip.sh);
//       core busy / done -> u_loc first synchronizer stage is a false path (treated as asynchronous, two-stage sync). All other glue <-> glue paths are single-cycle.
//   Readback round trip (farthest block, core 0 or core NCL-1): in-core 2 + 2 x 3 x 16 + 3 = 101, + broadcast 9 stages + collect 9 stages (u_loc + 7 chain positions + center o_rdata) = 119 cycles
//     < RDW = GUARD = 192. Nearest cores (H-1 / H): 101 + 3 + 3 = 107.
//   GUARD: number of cycles the chip done stays 0 after start (cgcnt). The farthest core sees start 9 cycles late; its done falling then passes 2 sync stages + 8 chain stages back to the center,
//     all far below 192, so as in v1 it is masked by cgcnt.
//   External ports identical to npu_array (NCL 8, NB 16) -> tb_array.v only changes the theoretical round-trip value.
//   Hierarchy: all repeaters / collectors / per-core registers are in keep_hierarchy modules (stops synthesis from merging copies with identical inputs; they must be placed apart),
//     names (placement hooks place by name): K[k].u_r (R_k broadcast repeater), K[k].RM.MD.u_m / K[k].RM.MU.u_m (M_k), K[k].u_s2, K[k].u_loc,
//       K[k].u_cr (collect at R_k), K[k].CM.u_cm (collect at M_k). Glue flip-flops (hand count): s1 886 + R 8 x 822 + M 6 x 822 + s2 8 x 768
//       + u_loc 8 x 260 + u_cr 8 x 258 + u_cm 6 x 258 + center 267 = 24,497.
//     M_k exists only for k != H-1 and k != H (the two cores nearest the center have no M).
module npu_chip #(
    parameter NCL = 8, parameter NB = 16,
    parameter C = 16, parameter S = 8,
    parameter AW8 = C * 8, parameter WW = S * C * 4, parameter OW = C * 16,
    parameter GUARD = 192, parameter CR = 16,
    parameter REP = 2,
    parameter NBT = NB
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
    output [NCL-1:0] cl_ow_we, output [NCL*20-1:0] cl_ow_wa, output [NCL*OW-1:0] cl_ow_wd
);
    localparam CFGW = 16*4 + 5 + 3 + 32 + 16 + 1 + 2 + 2 + 16 + 16 + 1;
    // Broadcast fields (except h_we / h_blk / o_blk / st_mask / rst / start, which are handled separately)
    localparam BCW = 4 + 32 + 16 + 1 + WW + 16 + CFGW;
    localparam H = NCL / 2;                              // lower cores 0 ~ H-1, upper cores H ~ NCL-1
    localparam MW = H * NB;                              // st_mask bits carried by each chain
    localparam RW = BCW + 3 + 8 + 8 + MW;                // broadcast repeater word: {bc, rst, we, st, blk, oblk, half mask}
    localparam CW = OW + 2;                              // collect word: {rd, busy, done}
    wire [BCW-1:0] bc_in = {h_sel, h_addr, h_aux, h_wide, h_data, o_raddr,
                            cfg_ks, cfg_mb, cfg_nb, cfg_nblk, cfg_shift1, cfg_out8, cfg_int8, cfg_wsrc, cfg_wbase, cfg_mbase, cfg_rsrow,
                            cfg_gelu, cfg_res, cfg_acc, cfg_rsoff, cfg_abase, cfg_p14};
    // ---- stage 1 (one copy at chip center)
    reg [BCW-1:0] s1_bc; reg s1_rst, s1_we, s1_st; reg [7:0] s1_blk, s1_oblk; reg [NCL*NB-1:0] s1_mask;
    always @(posedge clk) begin
        s1_bc <= bc_in; s1_rst <= rst; s1_we <= h_we; s1_st <= start; s1_blk <= h_blk; s1_oblk <= o_blk; s1_mask <= st_mask;
    end
    wire [RW-1:0] s1_dn = {s1_bc, s1_rst, s1_we, s1_st, s1_blk, s1_oblk, s1_mask[0 +: MW]};
    wire [RW-1:0] s1_up = {s1_bc, s1_rst, s1_we, s1_st, s1_blk, s1_oblk, s1_mask[MW +: MW]};
    // outputs of each chain position (indexed by core number; unused positions are unused)
    wire [NCL*RW-1:0] r_q, m_q;          // broadcast: R_k / M_k
    wire [NCL*CW-1:0] cr_q, cm_q;        // collect: R_k / M_k
    // ---- chip's own start guard + busy / done (same as v1; core busy-OR / done-AND now come from the two collect chains)
    reg cst; reg [7:0] cgcnt;
    always @(posedge clk) cst <= rst ? 1'b0 : start;
    wire [CW-1:0] c_dn = cr_q[(H-1)*CW +: CW], c_up = cr_q[H*CW +: CW];
    wire busy_any = c_dn[1] | c_up[1];
    wire done_all = c_dn[0] & c_up[0];
    always @(posedge clk) begin
        if (rst) cgcnt <= 0; else if (cst) cgcnt <= GUARD; else if (cgcnt != 0) cgcnt <= cgcnt - 1;
        busy <= rst ? 1'b0 : (cgcnt != 0) | cst | busy_any;
        done <= rst ? 1'b0 : (cgcnt == 0) & !cst & done_all;
        o_rdata <= c_dn[CW-1 -: OW] | c_up[CW-1 -: OW];
    end
    // ---- 8 cores
    genvar k;
    generate
        for (k = 0; k < NCL; k = k + 1) begin : K
            localparam [2:0] KID = k;
            localparam DN = (k < H);                     // lower half?
            localparam NEARMID = (k == H - 1) || (k == H);
            localparam J = DN ? k : k - H;               // index of this core within the half mask
            // -- broadcast repeater R_k: input = s1 for the core nearest the center, otherwise the M_k on the center side
            wire [RW-1:0] r_in;
            if (NEARMID) begin : RS
                assign r_in = DN ? s1_dn : s1_up;
            end else begin : RM
                assign r_in = m_q[k*RW +: RW];
                // M_k: between R_k and the next R toward the center; input = output of that center-side R
                // (two directions written separately: the other branch of a ternary would index out of range at the end points)
                if (DN) begin : MD
                    glue_rly #(.W(RW)) u_m (.clk(clk), .d(r_q[(k+1)*RW +: RW]), .q(m_q[k*RW +: RW]));
                end else begin : MU
                    glue_rly #(.W(RW)) u_m (.clk(clk), .d(r_q[(k-1)*RW +: RW]), .q(m_q[k*RW +: RW]));
                end
            end
            glue_rly #(.W(RW)) u_r (.clk(clk), .d(r_in), .q(r_q[k*RW +: RW]));
            // -- stage 2 (next to the core): taken from R_k
            wire [RW-1:0] rk = r_q[k*RW +: RW];
            wire [BCW-1:0] f_bc = rk[RW-1 -: BCW];
            wire f_rst = rk[MW + 18], f_we = rk[MW + 17], f_st = rk[MW + 16];
            wire [7:0] f_blk = rk[MW + 8 +: 8], f_oblk = rk[MW +: 8];
            wire [NB-1:0] f_mask = rk[J*NB +: NB];
            wire [BCW-1:0] s2_bc; wire s2_rst, s2_we, s2_st, s2_osel; wire [7:0] s2_blk, s2_oblk; wire [NB-1:0] s2_mask;
            glue_s2 #(.BCW(BCW), .NB(NB)) u_s2 (.clk(clk), .kid(KID), .s1_bc(f_bc), .s1_rst(f_rst), .s1_we(f_we), .s1_st(f_st),
                .s1_blk(f_blk), .s1_oblk(f_oblk), .s1_mask(f_mask),
                .s2_bc(s2_bc), .s2_rst(s2_rst), .s2_we(s2_we), .s2_st(s2_st), .s2_blk(s2_blk), .s2_oblk(s2_oblk), .s2_mask(s2_mask),
                .s2_osel(s2_osel));
            wire [3:0] q_sel; wire [31:0] q_addr; wire [15:0] q_aux; wire q_wide; wire [WW-1:0] q_data; wire [15:0] q_raddr;
            wire [15:0] q_ks, q_mb, q_nb, q_nblk; wire [4:0] q_shift1; wire q_out8, q_int8, q_wsrc; wire [31:0] q_wbase; wire [15:0] q_mbase;
            wire q_rsrow, q_gelu, q_res; wire [1:0] q_acc; wire [15:0] q_rsoff, q_abase; wire q_p14;
            assign {q_sel, q_addr, q_aux, q_wide, q_data, q_raddr,
                    q_ks, q_mb, q_nb, q_nblk, q_shift1, q_out8, q_int8, q_wsrc, q_wbase, q_mbase, q_rsrow,
                    q_gelu, q_res, q_acc, q_rsoff, q_abase, q_p14} = s2_bc;
            wire k_busy, k_done; wire [OW-1:0] k_rdata;
            npu_array #(.NCL(1), .NB(NB), .NBT(NB), .C(C), .S(S), .GUARD(GUARD), .CR(CR), .REP(REP)) u_core (
                .clk(clk), .rst(s2_rst),
                .h_we(s2_we), .h_blk(s2_blk), .h_sel(q_sel), .h_addr(q_addr), .h_aux(q_aux), .h_wide(q_wide), .h_data(q_data),
                .cfg_ks(q_ks), .cfg_mb(q_mb), .cfg_nb(q_nb), .cfg_nblk(q_nblk), .cfg_shift1(q_shift1), .cfg_out8(q_out8), .cfg_int8(q_int8),
                .cfg_wsrc(q_wsrc), .cfg_wbase(q_wbase), .cfg_mbase(q_mbase), .cfg_rsrow(q_rsrow), .cfg_gelu(q_gelu), .cfg_res(q_res),
                .cfg_acc(q_acc), .cfg_rsoff(q_rsoff), .cfg_abase(q_abase), .cfg_p14(q_p14),
                .start(s2_st), .st_mask(s2_mask), .busy(k_busy), .done(k_done),
                .o_raddr(q_raddr), .o_blk(s2_oblk), .o_rdata(k_rdata),
                .cl_mr_v(cl_mr_v[k]), .cl_mr_src(cl_mr_src[k]), .cl_mr_addr(cl_mr_addr[k*32 +: 32]), .cl_mr_ready(cl_mr_ready[k]),
                .cl_ms_rv(cl_ms_rv[k]), .cl_ms_rd(cl_ms_rd[k*WW +: WW]),
                .ow_blk(ow_blk[k*4 +: 4]),
                .cl_ow_we(cl_ow_we[k]), .cl_ow_wa(cl_ow_wa[k*20 +: 20]), .cl_ow_wd(cl_ow_wd[k*OW +: OW]));
            // -- collect next to the core: readback (passed only when selected) + busy / done two-stage sync
            wire [CW-1:0] loc;
            glue_loc #(.OW(OW)) u_loc (.clk(clk), .osel(s2_osel), .rdata(k_rdata), .busy(k_busy), .done(k_done), .q(loc));
            // -- collect chain: R_k merges this core; in front of the far-end R is "empty" (readback 0, busy 0, done 1)
            wire [CW-1:0] c_prev;
            if ((DN && k == 0) || (!DN && k == NCL - 1)) begin : CE
                assign c_prev = {{OW{1'b0}}, 1'b0, 1'b1};
            end else if (DN) begin : CPD
                assign c_prev = cm_q[(k-1)*CW +: CW];
            end else begin : CPU
                assign c_prev = cm_q[(k+1)*CW +: CW];
            end
            glue_colr #(.OW(OW)) u_cr (.clk(clk), .prev(c_prev), .loc(loc), .q(cr_q[k*CW +: CW]));
            // collect at M_k (pipeline only): input = collect at this core's R_k (moving toward the center)
            if (!NEARMID) begin : CM
                glue_rly #(.W(CW)) u_cm (.clk(clk), .d(cr_q[k*CW +: CW]), .q(cm_q[k*CW +: CW]));
            end
        end
    endgenerate
endmodule

// repeater register (broadcast / collect chains). keep_hierarchy: not merged (the first repeaters of the upper and lower chains have nearly identical inputs); placed by name.
(* keep_hierarchy *)
module glue_rly #(parameter W = 8) (input clk, input [W-1:0] d, output reg [W-1:0] q);
    always @(posedge clk) q <= d;
endmodule

// stage-2 broadcast register (one per core, next to the core). v2: adds s2_osel (readback selects this core: o_blk[6:4] == core id), used by this core's u_loc.
// v3 (12-12, plan B', confirmed by user): right after s2 (rising edge) add a falling-edge register stage s3 (lockup); s3 drives the core inputs.
//   Reason (36899578 / bchk 36923515, global-route parasitics): core-internal clock latency (FF about 2.5 ns) is later than the glue clock; glue -> core FF hold -927 ps.
//   s3 launches on the falling edge, so the core sees data half a cycle later (714.5 ps in both corners): hold + 714.5, setup - 714.5; plus the 17-stage serpentine delay, about +349 on each side.
//   Why not make s2 falling-edge directly: R_k -> s2 is up to about 540 um, SS full-cycle margin is only +275 ~ +424, half a cycle would give -439 (measured by bchk).
//   s2 -> s3 at the same location (s2pre pins the s3 that drives a core pin next to that pin, s2 follows the s3 it drives), so half a cycle is enough.
//   Function (per cycle): s2 samples on the rising edge of cycle k, s3 at k + 0.5, the core at k + 1 -> exactly as in v2 where the core samples s2 at k + 1; round trip unchanged (119).
//   s2_osel does not go through s3 (used by u_loc, rising edge as in v2; readback block number is held RDW cycles, half a cycle earlier or later does not matter).
//   Port names unchanged (s2_*), now driven by s3; each core gets 767 more falling-edge flip-flops (the 768 bits of s2 except osel; synthesis merging / constant removal same as s2).
(* keep_hierarchy *)
module glue_s2 #(parameter BCW = 8, parameter NB = 16) (
    input clk, input [2:0] kid,
    input [BCW-1:0] s1_bc, input s1_rst, input s1_we, input s1_st, input [7:0] s1_blk, input [7:0] s1_oblk, input [NB-1:0] s1_mask,
    output reg [BCW-1:0] s2_bc, output reg s2_rst, output reg s2_we, output reg s2_st, output reg [7:0] s2_blk, output reg [7:0] s2_oblk,
    output reg [NB-1:0] s2_mask, output reg s2_osel
);
    // s2 (rising edge): same as v2
    reg [BCW-1:0] p_bc; reg p_rst, p_we, p_st; reg [7:0] p_blk, p_oblk; reg [NB-1:0] p_mask;
    always @(posedge clk) begin
        p_bc <= s1_bc; p_rst <= s1_rst; p_st <= s1_st;
        p_we <= s1_we & ((s1_blk == 8'hFF) | (s1_blk[7:4] == {1'b0, kid}));
        p_blk <= (s1_blk == 8'hFF) ? 8'hFF : {4'b0, s1_blk[3:0]};
        p_oblk <= {4'b0, s1_oblk[3:0]};
        p_mask <= s1_mask;
        s2_osel <= (s1_oblk[6:4] == kid);          // core select uses only [6:4] as in v1; does not go through s3
    end
    // s3 (falling edge, lockup): drives the core
    always @(negedge clk) begin
        s2_bc <= p_bc; s2_rst <= p_rst; s2_we <= p_we; s2_st <= p_st; s2_blk <= p_blk; s2_oblk <= p_oblk; s2_mask <= p_mask;
    end
endmodule

// collect next to the core: readback (passed only when this core is selected, else 0) + busy / done two-stage sync. Output {rd, busy, done}.
//   core o_rdata -> l_rd: multicycle constraint (constant during host readback); core busy / done -> b1 / d1: first synchronizer stage (false path).
(* keep_hierarchy *)
module glue_loc #(parameter OW = 256) (
    input clk, input osel, input [OW-1:0] rdata, input busy, input done, output [OW+1:0] q
);
    reg [OW-1:0] l_rd; reg b1, b2, d1, d2;
    always @(posedge clk) begin
        l_rd <= osel ? rdata : {OW{1'b0}};
        b1 <= busy; b2 <= b1; d1 <= done; d2 <= d1;
    end
    assign q = {l_rd, b2, d2};
endmodule

// collect at R_k: chain toward the center + this core: readback OR, busy OR, done AND.
(* keep_hierarchy *)
module glue_colr #(parameter OW = 256) (input clk, input [OW+1:0] prev, input [OW+1:0] loc, output reg [OW+1:0] q);
    always @(posedge clk) q <= {prev[OW+1:2] | loc[OW+1:2], prev[1] | loc[1], prev[0] & loc[0]};
endmodule
