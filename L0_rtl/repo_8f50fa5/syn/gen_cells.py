"""Generates Verilog functional models of the standard cells from Liberty (for gate-level simulation), only for cells used in the netlists; then generates wrapper modules for the SRAM macros.
Flip-flops initialized to 0 (avoids X pessimism in gate-level simulation). Usage: python3 gen_cells.py out.v lib1.lib,lib2.lib netlist1.v [netlist2.v ...]"""
import re
import sys

out, libs, nets = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
used, srams = set(), set()
for n in nets:
    t = open(n).read()
    for m in re.finditer(r"^\s*(\w+)\s+\\?\S+\s*\(", t, re.M):
        used.add(m.group(1))
    for m in re.finditer(r"\bsram_(\d+)x(\d+)_m(\d+)\b", t):
        srams.add(tuple(map(int, m.groups())))


def bexpr(f):
    f = f.strip().strip('"')
    f = re.sub(r"([A-Za-z_]\w*)'", r"(!\1)", f)
    f = f.replace("!", "~").replace("*", "&").replace("+", "|")
    f = re.sub(r"(?<=[\w)])\s+(?=[\w(~])", " & ", f)     # implicit AND (space)
    f = re.sub(r"\b1\b", "1'b1", f) if f.strip() in ("1",) else f
    if f.strip() == "0":
        f = "1'b0"
    return f


cells = {}
for lf in libs:
    txt = open(lf).read()
    for m in re.finditer(r"\bcell\s*\(\s*\"?(\w+)\"?\s*\)\s*\{", txt):
        name = m.group(1)
        if name not in used:
            continue
        # find the end of this cell group (matching parentheses)
        i, d = m.end(), 1
        while d and i < len(txt):
            d += {"{": 1, "}": -1}.get(txt[i], 0)
            i += 1
        body = txt[m.end():i - 1]
        pins = []
        for pm in re.finditer(r"\bpin\s*\(\s*\"?(\w+)\"?\s*\)\s*\{", body):
            j, dd = pm.end(), 1
            while dd:
                dd += {"{": 1, "}": -1}.get(body[j], 0)
                j += 1
            pb = body[pm.end():j - 1]
            dr = re.search(r"direction\s*:\s*\"?(\w+)", pb)
            fn = re.search(r"\bfunction\s*:\s*\"([^\"]*)\"", pb)
            pins.append((pm.group(1), dr.group(1) if dr else "input", fn.group(1) if fn else None))
        ff = re.search(r"\bff\s*\(\s*\"?(\w+)\"?\s*,\s*\"?(\w+)\"?\s*\)\s*\{([^}]*)\}", body)
        cells[name] = (pins, ff)

L = ["`timescale 1ns/1ps", "// generated automatically: ASAP7 standard-cell functional models (for gate-level simulation)", '`include "sram_1r1w.v"']
for name, (pins, ff) in sorted(cells.items()):
    if name.startswith("ICG"):
        # clock-gating cell (latch_posedge): latches ENA|SE while the clock is low, GCLK = CLK & latched value. In zero-delay simulation GCLK rises at the same time as CLK, just after it,
        # so the gated flip-flops still sample the previous cycle's value (non-blocking assignments update afterwards), same behavior as ungated
        L += [f"module {name} (CLK, ENA, SE, GCLK);", "  input CLK, ENA, SE; output GCLK;", "  reg en_l = 1'b0;",
              "  always @(CLK or ENA or SE) if (!CLK) en_l = ENA | SE;", "  assign GCLK = CLK & en_l;", "endmodule"]
        continue
    ports = [p for p, _, _ in pins]
    L.append(f"module {name} ({', '.join(ports)});")
    for p, d, f in pins:
        L.append(f"  {'output' if d == 'output' else 'input'} {p};")
    if ff:
        q, qn, g = ff.group(1), ff.group(2), ff.group(3)
        ck = re.search(r"clocked_on\s*:\s*\"([^\"]*)\"", g).group(1)
        ns = re.search(r"next_state\s*:\s*\"([^\"]*)\"", g).group(1)
        clr = re.search(r"\bclear\s*:\s*\"([^\"]*)\"", g)
        pre = re.search(r"\bpreset\s*:\s*\"([^\"]*)\"", g)
        L += [f"  reg {q} = 1'b0;", f"  wire {qn} = ~{q};", f"  wire _ck = {bexpr(ck)};", f"  wire _ns = {bexpr(ns)};"]
        sens = "posedge _ck"
        body = f"{q} <= _ns;"
        if clr:
            L.append(f"  wire _clr = {bexpr(clr.group(1))};"); sens += " or posedge _clr"
        if pre:
            L.append(f"  wire _pre = {bexpr(pre.group(1))};"); sens += " or posedge _pre"
        if pre:
            body = f"if (_pre) {q} <= 1'b1; else {body}"
        if clr:
            body = f"if (_clr) {q} <= 1'b0; else {body}"
        L.append(f"  always @({sens}) {body}")
    for p, d, f in pins:
        if d == "output" and f is not None:
            L.append(f"  assign {p} = {bexpr(f)};")
    L.append("endmodule")
for w, d, m in sorted(srams):
    L += [f"module sram_{w}x{d}_m{m} (clk, re, ra, rd, we, wa, wd, wm);",
          f"  input clk, re, we; input [15:0] ra, wa; output [{w - 1}:0] rd; input [{w - 1}:0] wd; input [{w // m - 1}:0] wm;",
          f"  sram_1r1w #(.W({w}), .D({d}), .MW({m})) u (.clk(clk), .re(re), .ra(ra), .rd(rd), .we(we), .wa(wa), .wd(wd), .wm(wm));",
          "endmodule"]
missing = sorted(c for c in used if c.endswith("_ASAP7_75t_R") and c not in cells)
open(out, "w").write("\n".join(L) + "\n")
print(f"cell models {len(cells)}, SRAM wrappers {len(srams)}" + (f"; missing: {missing}" if missing else ""))
