"""Simulation VCD -> toggle-rate annotation of a gate-level netlist (OpenSTA tcl). Reads the VCD once and produces annotations for several modules at the same time.
The VCD can be from RTL simulation (only named registers / wires match) or gate-level simulation (every wire matches).
Naming: hierarchy below an instance in the VCD is joined with '.' (same as Yosys flattened names, e.g. rn.acc[3] / EW[0].s0[1] / _123_).
Output: for each net, set_power_activity -pins ... -density (toggles per second) -duty on the driving cell's output pin; input ports use -input_ports.
Usage: python3 pwr_annot.py VCD lib1.lib,lib2.lib sim_clock_period(ns) inst_path1 netlist1.v out1.tcl [inst_path2 netlist2.v out2.tcl ...]
      (instance paths dot-separated, e.g. dec_core.vu)"""
import re
import sys
from collections import defaultdict

vcd, libs, period = sys.argv[1], sys.argv[2].split(","), float(sys.argv[3])
jobs = [sys.argv[i:i + 3] for i in range(4, len(sys.argv), 3)]
scopes = [j[0].split(".") for j in jobs]

# ---------- 1. VCD ----------
ids = defaultdict(list)          # id -> [(job, name, msb, lsb, isbus)]
width = {}
stack, in_defs = [], True
cur_t, start_t = 0, None
last, tog, high, pend = {}, defaultdict(int), defaultdict(int), {}


def upd(i, v, t):
    w = width[i]
    pad = v[0] if v[0] in "xz" else "0"
    v = v.rjust(w, pad)[-w:]
    if i in last:
        ov, t0 = last[i]
        if ov == v:
            return
        for b in range(w):
            co, cn = ov[w - 1 - b], v[w - 1 - b]
            if co == "1":
                high[(i, b)] += t - t0
            if co != cn and co in "01" and cn in "01":
                tog[(i, b)] += 1
        # bits with the same value: time at 1 already accumulated above, start updated to t
    last[i] = (v, t)


with open(vcd) as f:
    for line in f:
        if in_defs:
            s = line.split()
            if not s:
                continue
            if s[0] == "$scope":
                stack.append(s[2].lstrip("\\"))
            elif s[0] == "$upscope":
                stack.pop()
            elif s[0] == "$var":
                w, i, nm = int(s[2]), s[3], s[4].lstrip("\\")
                rng = s[5] if len(s) > 6 and s[5].startswith("[") else ""
                for k, sc in enumerate(scopes):
                    if stack[:len(sc)] == sc:
                        msb, lsb = w - 1, 0
                        m = re.match(r"\[(-?\d+)(?::(-?\d+))?\]", rng)
                        if m:
                            msb = int(m.group(1)); lsb = int(m.group(2)) if m.group(2) is not None else msb
                        ids[i].append((k, ".".join(stack[len(sc):] + [nm]), msb, lsb, bool(rng)))
                        width[i] = w
            elif s[0] == "$enddefinitions":
                in_defs = False
            continue
        c = line[:1]
        if c == "#":
            # several changes at the same time (delta glitches in zero-delay simulation): only the last value counts
            for i, v in pend.items():
                upd(i, v, cur_t)
            pend.clear()
            cur_t = int(line[1:])
            if start_t is None:
                start_t = cur_t
        elif c in "01xzXZ":
            i = line[1:].strip()
            if i in width:
                pend[i] = c.lower()
        elif c in "bB":
            v, i = line[1:].split()
            if i in width:
                pend[i] = v.lower()
for i, v in pend.items():
    upd(i, v, cur_t)
end_t = cur_t
start_t = start_t or 0
for i, (v, t0) in list(last.items()):
    w = width[i]
    for b in range(w):
        if v[w - 1 - b] == "1":
            high[(i, b)] += end_t - t0
dur_units = max(1, end_t - start_t)

# VCD time unit: read from the header
unit_ns = 1e-3
with open(vcd) as f:
    head = f.read(4000)
m = re.search(r"\$timescale\s*(\d+)\s*(fs|ps|ns|us|ms|s)", head)
if m:
    unit_ns = int(m.group(1)) * {"fs": 1e-6, "ps": 1e-3, "ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}[m.group(2)]
cycles = dur_units * unit_ns / period          # simulated cycles (period = simulation clock period)
T = cycles * 1e-9                               # duration scaled to running at 1 GHz (toggle rate = toggles per cycle x 1e9)

act = [dict() for _ in jobs]
for i, lst in ids.items():
    for k, nm, msb, lsb, isbus in lst:
        for b in range(width[i]):
            idx = lsb + b if msb >= lsb else lsb - b
            act[k][f"{nm}[{idx}]" if isbus else nm] = (tog[(i, b)], high[(i, b)])

# ---------- 2. libraries: output pins of each cell ----------
outs = defaultdict(set)
for lf in libs:
    txt = open(lf).read()
    for cm in re.finditer(r"\bcell\s*\(\s*\"?(\w+)\"?\s*\)", txt):
        pass
    cell = None
    for line in txt.splitlines():
        m = re.search(r"\bcell\s*\(\s*\"?(\w+)\"?\s*\)", line)
        if m:
            cell = m.group(1); pend = None
        m = re.search(r"\b(pin|bus)\s*\(\s*\"?(\w+)\"?\s*\)", line)
        if m and cell:
            pend = m.group(2)
        if cell and pend and re.search(r"direction\s*:\s*\"?output", line):
            outs[cell].add(pend)


def norm(n):
    n = n.strip()
    if n.startswith("\\"):
        m = re.match(r"\\(\S+)\s*(\[\d+\])?$", n)
        if m:
            return m.group(1) + (m.group(2) or "")
    return n.replace(" ", "")


# ---------- 3/4. each module: netlist drivers + output ----------
for k, (scope, netlist, out) in enumerate(jobs):
    txt = open(netlist).read()
    for lf in [f"{netlist.rsplit('/', 2)[0]}/sram"]:
        pass
    drv, ins = {}, set()
    for m in re.finditer(r"^\s*input\s+(?:\[(\d+):(\d+)\]\s*)?(\\?\S+)\s*;", txt, re.M):
        nm = m.group(3).lstrip("\\")
        if m.group(1):
            for b in range(int(m.group(2)), int(m.group(1)) + 1):
                ins.add(f"{nm}[{b}]")
        else:
            ins.add(nm)
    for m in re.finditer(r"^\s*(\\?\S+)\s+(\\?\S+)\s*\((.*?)\);", txt, re.S | re.M):
        cell, inst = m.group(1), m.group(2).lstrip("\\")
        if cell.startswith("sram_"):
            for pm in re.finditer(r"\.rd\s*\(\s*\{(.*?)\}\s*\)", m.group(3), re.S):
                items = [norm(x) for x in pm.group(1).split(",")]
                W = len(items)
                for j, it in enumerate(items):
                    drv.setdefault(it, f"{inst}/rd[{W - 1 - j}]")
            continue
        if cell not in outs:
            continue
        for pm in re.finditer(r"\.(\w+)\s*\(([^()]*)\)", m.group(3)):
            pin, expr = pm.group(1), pm.group(2).strip()
            if pin in outs[cell] and expr and not expr.startswith("{"):
                drv[norm(expr)] = f"{inst}/{pin}"
    for m in re.finditer(r"^\s*assign\s+(\\?[^=;{}]+?)\s*=\s*(\\?[^=;{}]+?)\s*;", txt, re.M):
        a, b = norm(m.group(1)), norm(m.group(2))
        if b in drv and a not in drv:
            drv[a] = drv[b]
    n_pin = n_in = 0
    done = set()
    tsum = 0.0
    with open(out, "w") as fo:
        # OpenSTA's -density unit is "toggles per library time unit" (ps for the ASAP7 libraries), not per second.
        # Per-second values are written here and multiplied by PU (= seconds per library time unit); earlier per-second values were written directly, read as per ps, then clamped to the slew limit, inflating power about 100x.
        fo.write("if {[catch {set PU [sta::time_ui_sta 1.0]}]} { set PU 1e-12 }\nputs \"density unit conversion PU=$PU\"\n")
        for net, (tc, hi) in act[k].items():
            dens, duty = tc / T, min(1.0, hi / dur_units)
            if net in ins:
                fo.write(f"catch {{set_power_activity -input_ports [get_ports {{{net}}}] -density [expr {{{dens:.6g}*$PU}}] -duty {duty:.4f}}}\n")
                n_in += 1
                continue
            p = drv.get(net)
            if not p or p in done:
                continue
            done.add(p)
            tsum += tc / cycles
            if "[" in p.split("/")[0] or "." in p.split("/")[0]:
                p = p.replace("[", "\\[").replace("]", "\\]")
                pin = p.split("/")[-1].replace("\\[", "[").replace("\\]", "]")
                p = "/".join(p.split("/")[:-1]) + "/" + pin
            fo.write(f"catch {{set_power_activity -pins [get_pins {{{p}}}] -density [expr {{{dens:.6g}*$PU}}] -duty {duty:.4f}}}\n")
            n_pin += 1
    print(f"{scope}: VCD bits {len(act[k])}, netlist driven nets {len(drv)}, annotated pins {n_pin}, input ports {n_in}; duration {cycles:.0f} cycles; mean toggles per wire per cycle {tsum / max(1, n_pin):.3f}")
