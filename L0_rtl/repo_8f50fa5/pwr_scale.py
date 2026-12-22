"""Shrinks the VCD time axis by a factor F (simulation clock 10 ns -> 1 ns, i.e. running at 1 GHz), outputs the total cycle count.
Usage: python3 pwr_scale.py in.vcd out.vcd F sim_clock_period(ns)"""
import re
import sys

src, dst, F, per = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
mult = {"s": 1e9, "ms": 1e6, "us": 1e3, "ns": 1.0, "ps": 1e-3, "fs": 1e-6}
unit_ns, ts_buf, in_ts, last, first = 1e-3, "", False, 0, None
with open(src) as fi, open(dst, "w") as fo:
    for line in fi:
        if line.startswith("#"):
            last = int(line[1:])
            if first is None:
                first = last
            fo.write(f"#{last // F}\n")
            continue
        if "$timescale" in line:
            in_ts = True
        if in_ts:
            ts_buf += line
            if "$end" in line:
                in_ts = False
                m = re.search(r"(\d+)\s*(fs|ps|ns|us|ms|s)\b", ts_buf)
                if m:
                    unit_ns = int(m.group(1)) * mult[m.group(2)]
        fo.write(line)
print(int(round((last - (first or 0)) * unit_ns / per)))
