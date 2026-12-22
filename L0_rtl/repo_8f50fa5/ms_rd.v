`timescale 1ns/1ps
// ms_rd: sequential read channel of mem_sys (stream reader). At start it latches cfg_base / cfg_cnt / cfg_src, then reads cnt beats consecutively from base
//   (storage src: 0 DRAM, 1 SRAM); data goes into an FD-deep FIFO, every PK beats are joined into one output word (beat i at bits [i*BW +: BW]), delivered as a valid/ready stream.
//   cfg_* is sampled only in the start cycle; changing cfg_* during a run or between tasks does not affect the read in progress.
//   Credit control: outstanding requests + beats in the FIFO never exceed FD, so the FIFO cannot overflow; FD >= LAT + PK + 1 gives full bandwidth.
//   Requirement: before the next start, all cnt beats of the previous one have been taken (users consume a fixed number of beats, so this holds naturally).
module ms_rd #(parameter BW = 32, parameter PK = 1, parameter FD = 16) (
    input clk, input rst,
    input start, input [31:0] cfg_base, input [31:0] cfg_cnt, input cfg_src,
    output rq_v, output rq_src, output [31:0] rq_addr, input rq_ready,
    input rs_v, input [BW-1:0] rs_d,
    output o_valid, input o_ready, output [PK*BW-1:0] o_data
);
    localparam AW = $clog2(FD);
    reg [BW-1:0] fifo [0:FD-1];
    reg [AW-1:0] wp, rp;
    reg [AW:0] cnt, outst;
    reg [31:0] issued, r_base, r_cnt;
    reg r_src;

    assign rq_v = (issued < r_cnt) && ({1'b0, cnt} + {1'b0, outst} < FD);
    assign rq_src = r_src;
    assign rq_addr = r_base + issued;
    wire acc = rq_v & rq_ready;

    assign o_valid = (cnt >= PK);
    wire pop = o_valid & o_ready;
    genvar gi;
    generate for (gi = 0; gi < PK; gi = gi + 1) begin : OD
        wire [AW-1:0] ra = rp + gi;
        assign o_data[gi*BW +: BW] = fifo[ra];
    end endgenerate

    always @(posedge clk) begin
        if (rs_v) fifo[wp] <= rs_d;
        if (rst) begin
            wp <= 0; rp <= 0; cnt <= 0; outst <= 0; issued <= 0; r_cnt <= 0; r_base <= 0; r_src <= 0;
        end else begin
            if (start) begin issued <= 0; r_base <= cfg_base; r_cnt <= cfg_cnt; r_src <= cfg_src; end
            else if (acc) issued <= issued + 1;
            if (rs_v) wp <= wp + 1'b1;
            if (pop) rp <= rp + PK;
            cnt <= cnt + (rs_v ? 1 : 0) - (pop ? PK : 0);
            outst <= outst + (acc ? 1 : 0) - (rs_v ? 1 : 0);
        end
    end
endmodule
