`timescale 1ns/1ps
// behavioral stand-in for gemm_top5, v3 (only for testing npu_array / npu_tile wiring): ports identical to the 8b netlist (C = 16, S = 8).
//   Same DRAM read-port protocol as the real hard block: mr_v is a combinational output (1 throughout the request phase); a request is handed over only when mr_v & mr_ready in the same cycle;
//   hands over cfg_ks requests (addresses cfg_wbase, cfg_wbase+1, ...) and receives cfg_ks returns (ms_rv), no more and no less.
//   Returns are folded into rlast in order: rlast = {rlast[254:0], rlast[255]} ^ ms_rd[255:0]; after all arrive done = 1 and ow pulses for one cycle.
//   r_we writes rlast; o_rdata = rlast ^ o_raddr. Extra requests / extra returns print STUB_ERROR.
module gemm_top5 (
    input clk, input rst,
    input [15:0] cfg_ks, input [15:0] cfg_mb, input [15:0] cfg_nb, input [15:0] cfg_nblk, input [4:0] cfg_shift1,
    input cfg_out8, input cfg_int8, input cfg_wsrc, input [31:0] cfg_wbase, input [15:0] cfg_mbase, input cfg_rsrow,
    input aw_we, input [15:0] aw_row, input [15:0] aw_addr, input [127:0] aw_data, input aw_wide, input [127:0] aw_wdw,
    input cfg_gelu, input cfg_res, input start, input [1:0] cfg_acc, input [15:0] cfg_rsoff, input [15:0] cfg_abase, input cfg_p14,
    output reg busy, output reg done, output [31:0] stall_cnt,
    input a_we, input [15:0] a_wsel, input [15:0] a_waddr, input [7:0] a_wdata,
    input d_we, input [31:0] d_waddr, input [511:0] d_wdata,
    input r_we, input [15:0] r_waddr, input [255:0] r_wdata,
    input rs_we, input [15:0] rs_waddr, input [15:0] rs_wdata,
    input s2_we, input [15:0] s2_waddr, input [4:0] s2_wdata,
    input s_we, input [31:0] s_waddr, input [511:0] s_wdata,
    input m_we, input [15:0] m_waddr, input [255:0] m_wdata,
    input [15:0] o_raddr, output [255:0] o_rdata,
    output reg ow_we, output reg [19:0] ow_wa, output reg [255:0] ow_wd,
    output mr_v, output mr_src, output [31:0] mr_addr, input mr_ready,
    input ms_rv, input [511:0] ms_rd
);
    reg [255:0] rlast; reg [19:0] dcnt; reg [15:0] nreq, nresp, ks; reg [31:0] base; reg run;
    // v3: read port changed to match the real hard block (chip3/gemm_top5.v F2-n, omem synchronous read, re = 1): o_rdata is valid one cycle after o_raddr is issued.
    //   v2 used a combinational read (0 cycles), so the round trip measured by the tb would be 1 cycle shorter than the real hard block.
    reg [255:0] ordq;
    always @(posedge clk) ordq <= rlast ^ {240'd0, o_raddr};
    assign o_rdata = ordq;
    assign stall_cnt = 32'd0; assign mr_src = 1'b0;
    assign mr_v = run && (nreq < ks);
    assign mr_addr = base + nreq;
    always @(posedge clk) begin
        ow_we <= 1'b0;
        if (rst) begin rlast <= 0; dcnt <= 0; busy <= 0; done <= 0; run <= 0; nreq <= 0; nresp <= 0; ks <= 0; base <= 0; end
        else begin
            if (r_we) rlast <= r_wdata;
            if (d_we) dcnt <= dcnt + 1;
            if (start) begin run <= 1; busy <= 1; done <= 0; nreq <= 0; nresp <= 0; ks <= cfg_ks; base <= cfg_wbase; rlast <= 0; end
            else begin
                if (mr_v && mr_ready) nreq <= nreq + 1;
                if (ms_rv) begin
                    if (!run || nresp >= ks) $display("STUB_ERROR %m extra return");
                    rlast <= {rlast[254:0], rlast[255]} ^ ms_rd[255:0]; nresp <= nresp + 1;
                    if (nresp + 1 == ks) begin run <= 0; busy <= 0; done <= 1; ow_we <= 1; ow_wa <= dcnt; ow_wd <= {rlast[254:0], rlast[255]} ^ ms_rd[255:0]; end
                end
            end
        end
    end
endmodule
