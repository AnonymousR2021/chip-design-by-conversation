`timescale 1ns/1ps
// npu_array v3 (built from npu_tile) connectivity test (12-07: added `define CHIP -> tests npu_chip, same ports) (gemm_top5 replaced by the gemm_stub.v v3 stand-in, whose read port is a 1-cycle synchronous read like the real hard block):
//   1) write / read back each block individually  1b) measure the readback round trip (farthest block 127 / nearest block 0)  2) broadcast write
//   3) start all; each block issues KS read requests (more than the credits CR = 16); the DRAM model randomly drops ready and returns after LAT cycles;
//      checks: each cluster's DRAM port receives exactly KS requests with consecutive addresses (no duplicates, none lost), the in-order fold of all 128 blocks equals the cluster's expected value, the stand-in reports no STUB_ERROR.
//   4) v8: run item 3 again (second start; done is already 1 before it): functional regression, checks the requests / results of the second start,
//      and that in the cycle done = 1 all requests have been handed over and all returns delivered.
//   Whether GUARD is large enough is checked by 1b: "start -> farthest block -> done back at the top" and "read address -> farthest block -> o_rdata back at the top" go through exactly the same number of stages
//     (the local chain reaches the decode register st / u_dl at the same stage; stand-in / hard block both give done / o_rdata 1 cycle later; then the same upstream chain), so the requirement is measured round trip < GUARD.
//     (Item 4 itself cannot detect a too-small GUARD: done is the AND of all blocks, and the nearest block restarts and pulls done to 0 after about 11 cycles. GUARD matters only when st_mask enables only far
//      blocks, and the stand-in can finish only through DRAM requests from block 0 of each cluster, so the tb cannot create that case.)
//   Parameters can be changed with iverilog -P: REP (passed to npu_array / npu_tile), RDW (host readback wait), GUARD (passed to npu_array).
//   Self-test: with REP = 2, deliberately setting RDW or GUARD to 64 must FAIL (see SELFTEST in run_tile_tb.sh).
module tb_array;
    parameter REP = 2, RDW = 192, GUARD = 192;
    parameter NCL = 8, NB = 16, NBT = NB;   // tbpair: 2-tile = NCL 1, NBT 2 (tile parameter NB stays 16, same as the frozen tile)
    localparam NT = NCL * NBT, WW = 512, OW = 256, KS = 40, LAT = 7, QD = 256;
    // theoretical readback round trip of the farthest block (stage count, see top of npu_array.v): REP = 2 -> 115, REP = 1 -> 83, REP = 0 -> 51
    // general form (K = REP + 1): 2 NCL + 2 K NB + 3  (8 x 16: REP 2 -> 115, 1 -> 83, 0 -> 51; 1 x 2, REP 2 -> 17)
`ifdef CHIP
    // npu_chip v2 (12-10): 8 cores with NCL 1 + top-level glue (repeater chains). Farthest block (core 0 / core NCL-1) round trip = in-core (2 x 1 + 2 K NB + 3)
    //   + broadcast (s1 + 2 x (NCL/2 - 1) repeater positions + R + s2 = 2 NCL / 2 + 1 = NCL + 1) + collect (u_loc + chain + center o_rdata = NCL + 1). 8 cores: 101 + 9 + 9 = 119
    //   (v1: broadcast 2 stages + core select 1 stage = 104)
    localparam RTEXP = 2 * 1 + 2 * (REP + 1) * NBT + 3 + 2 * (NCL + 1);
`else
    localparam RTEXP = 2 * NCL + 2 * (REP + 1) * NBT + 3;
`endif
    reg clk = 0, rst = 1; always #1 clk = ~clk;
    reg h_we = 0; reg [7:0] h_blk = 0; reg [3:0] h_sel = 0; reg [31:0] h_addr = 0; reg [15:0] h_aux = 0; reg h_wide = 0; reg [WW-1:0] h_data = 0;
    reg start = 0; reg [NT-1:0] st_mask = {NT{1'b1}};
    reg [15:0] o_raddr = 0; reg [7:0] o_blk = 0;
    reg [NCL-1:0] mr_ready = 0, ms_rv = 0; reg [NCL*WW-1:0] ms_rd = 0; reg [NCL*4-1:0] ow_blk = 0;
    wire busy, done; wire [OW-1:0] o_rdata;
    wire [NCL-1:0] mr_v, mr_src, ow_we; wire [NCL*32-1:0] mr_addr; wire [NCL*20-1:0] ow_wa; wire [NCL*OW-1:0] ow_wd;
`ifdef CHIP
    npu_chip  #(.NCL(NCL), .NB(NB), .NBT(NBT), .GUARD(GUARD), .REP(REP)) dut (
`else
    npu_array #(.NCL(NCL), .NB(NB), .NBT(NBT), .GUARD(GUARD), .REP(REP)) dut (
`endif
        .clk(clk), .rst(rst), .h_we(h_we), .h_blk(h_blk), .h_sel(h_sel), .h_addr(h_addr), .h_aux(h_aux), .h_wide(h_wide), .h_data(h_data),
        .cfg_ks(KS[15:0]), .cfg_mb(16'd1), .cfg_nb(16'd1), .cfg_nblk(16'd1), .cfg_shift1(5'd0), .cfg_out8(1'b0), .cfg_int8(1'b1), .cfg_wsrc(1'b0),
        .cfg_wbase(32'h0000_1234), .cfg_mbase(16'd0), .cfg_rsrow(1'b0), .cfg_gelu(1'b0), .cfg_res(1'b0), .cfg_acc(2'd0), .cfg_rsoff(16'd0),
        .cfg_abase(16'd0), .cfg_p14(1'b0), .start(start), .st_mask(st_mask), .busy(busy), .done(done),
        .o_raddr(o_raddr), .o_blk(o_blk), .o_rdata(o_rdata),
        .cl_mr_v(mr_v), .cl_mr_src(mr_src), .cl_mr_addr(mr_addr), .cl_mr_ready(mr_ready), .cl_ms_rv(ms_rv), .cl_ms_rd(ms_rd),
        .ow_blk(ow_blk), .cl_ow_we(ow_we), .cl_ow_wa(ow_wa), .cl_ow_wd(ow_wd));
    integer i, c, err = 0, seen, rt_far, rt_near, early;
    function [OW-1:0] pat(input integer k); pat = {8{k[7:0], 8'hA5, k[7:0] ^ 8'h3C, 8'h5A}}; endfunction
    function [WW-1:0] dpat(input integer k); dpat = {16{8'hC0 + k[7:0], 8'h11, k[7:0], 8'hEE}}; endfunction
    task wr(input [7:0] blk, input [OW-1:0] d); begin
        @(negedge clk); h_we = 1; h_blk = blk; h_sel = 4'd3; h_data = {256'd0, d}; @(negedge clk); h_we = 0; end endtask
    task rd(input [7:0] blk, output [OW-1:0] q); begin
        @(negedge clk); o_blk = blk; o_raddr = 16'd0; repeat (RDW) @(negedge clk); q = o_rdata; end endtask
    // measured round trip: first read the from block (for a full RDW cycles, so o_rdata already holds its value), then switch to the to block on a falling edge and count the falling edges until o_rdata becomes the to block's value.
    task rtt(input [7:0] from, input [7:0] to, output integer n); reg [OW-1:0] qq; begin
        rd(from, qq);
        @(negedge clk); o_blk = to; n = 0;
        while (o_rdata !== pat(to) && n < 255) begin @(negedge clk); n = n + 1; end
    end endtask
    reg [OW-1:0] q; reg [WW-1:0] dq;
    integer nacc [0:NCL-1], qh [0:NCL-1], qt [0:NCL-1], tnow; reg [31:0] qaddr [0:NCL*QD-1]; integer qtime [0:NCL*QD-1]; reg [OW-1:0] exp [0:NCL-1];
    function [WW-1:0] rdat(input [31:0] a, input integer cc); rdat = {8{a ^ (cc * 32'h0100_0193), ~a + cc}}; endfunction
    // whether all clusters have handed over KS requests and all returns are delivered when done = 1
    function all_finished(input integer dummy); integer cc; begin
        all_finished = 1;
        for (cc = 0; cc < NCL; cc = cc + 1) if (nacc[cc] != KS || qh[cc] != qt[cc]) all_finished = 0;
    end endfunction
    // items 3 / 4: start once, run KS requests, check request count / addresses / fold result / done timing
    task run_ks(input integer round); begin
        for (c = 0; c < NCL; c = c + 1) begin nacc[c] = 0; qh[c] = 0; qt[c] = 0; end
        @(negedge clk); start = 1; @(negedge clk); start = 0;
        fork begin : GCHK integer g; for (g = 0; g < GUARD; g = g + 1) begin @(negedge clk); if (done) begin err = err + 1; $display("ERR round %0d cycle %0d after start: done = 1 (should stay 0)", round, g); disable GCHK; end end end join_none
        tnow = 0; i = 0; early = 0;
        while (!(done && tnow > GUARD) && i < 20000) begin
            @(negedge clk); tnow = tnow + 1; i = i + 1;
            if (done && !all_finished(0) && !early) begin
                early = 1; err = err + 1;
                $display("ERR round %0d cycle %0d after start: done = 1, but requests / returns are not finished (cluster 0 handed over %0d / %0d) <<<", round, tnow, nacc[0], KS);
            end
            for (c = 0; c < NCL; c = c + 1) begin
                // returns: the head of the queue is delivered for one cycle when its time comes
                if (qh[c] != qt[c] && qtime[c*QD + qh[c] % QD] <= tnow) begin
                    ms_rv[c] = 1; ms_rd[c*WW +: WW] = rdat(qaddr[c*QD + qh[c] % QD], c); qh[c] = qh[c] + 1;
                end else ms_rv[c] = 0;
                // requests: this cycle's ready, together with the current mr_v (register output, constant until the next rising edge), decides whether a request is handed over
                mr_ready[c] = ($random & 3) != 0;
                if (mr_v[c] && mr_ready[c]) begin
                    if (mr_addr[c*32 +: 32] !== 32'h1234 + nacc[c]) begin err = err + 1; if (err < 10) $display("ERR round %0d cluster %0d request %0d address %h (expected %h)", round, c, nacc[c], mr_addr[c*32 +: 32], 32'h1234 + nacc[c]); end
                    qaddr[c*QD + qt[c] % QD] = mr_addr[c*32 +: 32]; qtime[c*QD + qt[c] % QD] = tnow + LAT; qt[c] = qt[c] + 1; nacc[c] = nacc[c] + 1;
                end
            end
        end
        ms_rv = 0; mr_ready = {NCL{1'b1}};
        repeat (100) @(negedge clk);
        if (!done) begin err = err + 1; $display("ERR round %0d done did not go high", round); end
        for (c = 0; c < NCL; c = c + 1) if (nacc[c] != KS || mr_v[c]) begin err = err + 1; $display("ERR round %0d cluster %0d DRAM port received %0d requests (expected %0d), now mr_v = %b", round, c, nacc[c], KS, mr_v[c]); end
        $write("   round %0d requests received per cluster DRAM port:", round); for (c = 0; c < NCL; c = c + 1) $write(" %0d", nacc[c]);
        $display(" (expected %0d each); done went high %0d cycles after start", KS, tnow);
        for (i = 0; i < NT; i = i + 1) begin rd(i, q); if (q !== exp[i / NB]) begin err = err + 1; if (err < 10) $display("ERR round %0d block %0d fold result %h (expected %h)", round, i, q[31:0], exp[i / NB][31:0]); end end
    end endtask
    initial begin
        if (NBT != NB && NCL != 1) begin $display("ARRAY_TB FAIL: NBT < NB is only supported with NCL = 1 (block number = c * NB + b)"); $finish; end
`ifdef CHIP
        $display("DUT: npu_chip (8 cores with NCL 1 + top-level glue)");
`else
        $display("DUT: npu_array");
`endif
        $display("parameters: NCL %0d, NBT %0d (tile NB %0d), REP %0d, RDW %0d, GUARD %0d (theoretical farthest-block round trip %0d cycles)", NCL, NBT, NB, REP, RDW, GUARD, RTEXP);
        repeat (4) @(negedge clk); rst = 0; repeat (2) @(negedge clk);
        // 1) write each block individually, read back (also checks that no other block was written)
        for (i = 0; i < NT; i = i + 1) wr(i, pat(i));
        repeat (60) @(negedge clk);
        for (i = 0; i < NT; i = i + 1) begin rd(i, q); if (q !== pat(i)) begin err = err + 1; if (err < 5) $display("ERR single-block write block %0d read back %h", i, q[31:0]); end end
        $display("1) single-block write/read: %0d blocks, errors %0d", NT, err);
        // 1b) measured round trip (values just written by item 1 are still there: o_rdata = pat(block))
        rtt(8'd0, NT - 1, rt_far); rtt(NT - 1, 8'd0, rt_near);
        $display("1b) measured readback round trip: farthest block (last block) = %0d cycles (theory %0d), nearest block 0 = %0d cycles; host readback wait RDW = %0d", rt_far, RTEXP, rt_near, RDW);
        if (rt_far >= RDW) begin err = err + 1; $display("ERR farthest-block round trip %0d cycles >= RDW %0d, host readback would read a stale value <<<", rt_far, RDW); end
        if (rt_far >= GUARD) begin err = err + 1; $display("ERR farthest-block round trip %0d cycles >= GUARD %0d <<<", rt_far, GUARD); end
        if (rt_far < RTEXP - 1 || rt_far > RTEXP + 1) $display("   [note] measured %0d and theory %0d differ by more than 1 cycle; recheck the stage count <<<", rt_far, RTEXP);
        // 2) broadcast write
        wr(8'hFF, {32{8'h77}}); repeat (60) @(negedge clk);
        for (i = 0; i < NT; i = i + 17) begin rd(i, q); if (q !== {32{8'h77}}) begin err = err + 1; $display("ERR broadcast block %0d", i); end end
        $display("2) broadcast write: cumulative errors %0d", err);
        // 3) start all; per-cluster DRAM model: random ready each cycle (about 70%), handed-over requests return rdat(address, cluster) in order after LAT cycles
        for (c = 0; c < NCL; c = c + 1) exp[c] = 0;
        for (c = 0; c < NCL; c = c + 1) for (i = 0; i < KS; i = i + 1) begin dq = rdat(32'h1234 + i, c); exp[c] = {exp[c][OW-2:0], exp[c][OW-1]} ^ dq[OW-1:0]; end
        run_ks(1);
        $display("3) credit flow control + in-cluster weight broadcast: KS = %0d requests, all 128 fold results correct, cumulative errors %0d", KS, err);
        // 4) start again (done is already 1 before start). The stand-in clears on start, so the expected values are the same as item 3.
        run_ks(2);
        $display("4) second start: cumulative errors %0d", err);
        if (err == 0) $display("ARRAY_TB PASS"); else $display("ARRAY_TB FAIL");
        $finish;
    end
    initial begin #2000000; $display("ARRAY_TB TIMEOUT"); $finish; end
endmodule
