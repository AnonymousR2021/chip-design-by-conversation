#!/usr/bin/env python3
"""mpin.py -- real chip coordinates of the core (macro) pins: pin rectangles from the LEF + core instance position / orientation from the DEF, cross-checked with the wires already routed in the DEF.
Usage: mpin.py <eco5_sel.txt> <npu_array.lef> <6_final.def> <output eco5_mpin.txt>
N lines of eco5_sel.txt: N|net|load pin|limit|slew|driver instance|driver type|load count|driver is core|load is core|hold bc|hold wc
Output MP lines: MP|net|core instance|core pin|direction(out/in)|pin x|pin y|repeater x|repeater y|distance to routing|ok(1/0)
  Check: ok only if the nearest routing point of this net in the DEF (ROUTED coordinates) is <= TOL um from the computed pin center
"""
import re, sys

TOL = 5.0      # um
OFF = 3.0      # repeater placed 3 um outside the core edge
MAC = "npu_array"

def norm(s):
    return s.replace("\\", "")

def lef_pins(path):
    """returns (width, height, {pin name: (cx, cy, direction)}), in um, relative to the core's bottom-left corner (orientation N)"""
    w = h = None; pins = {}; inmac = False; pin = None; d = "?"; got = False
    for ln in open(path, errors="replace"):
        t = ln.split()
        if not t: continue
        if t[0] == "MACRO" and len(t) > 1: inmac = (t[1] == MAC); continue
        if not inmac: continue
        if t[0] == "END" and len(t) > 1 and t[1] == MAC: inmac = False; continue
        if t[0] == "SIZE" and len(t) >= 4: w, h = float(t[1]), float(t[3]); continue
        if t[0] == "PIN" and len(t) > 1: pin = norm(t[1]); d = "?"; got = False; continue
        if pin is None: continue
        if t[0] == "DIRECTION" and len(t) > 1: d = t[1].lower(); continue
        if t[0] == "RECT" and not got:
            nums = [float(x) for x in t[1:] if re.match(r"^-?[\d.]+$", x)][-4:]
            if len(nums) == 4:
                pins[pin] = ((nums[0] + nums[2]) / 2, (nums[1] + nums[3]) / 2, d); got = True
            continue
        if t[0] == "END" and len(t) > 1 and norm(t[1]) == pin: pin = None
    return w, h, pins

def xform(x, y, X, Y, o, w, h):
    if o == "N": return X + x, Y + y
    if o == "FN": return X + w - x, Y + y
    if o == "S": return X + w - x, Y + h - y
    if o == "FS": return X + x, Y + h - y
    raise ValueError(f"orientation {o} not supported (core should be N / FN / S / FS)")

def main(selp, lefp, defp, outp):
    N = [l.rstrip("\n").split("|") for l in open(selp) if l.startswith("N|")]
    M = [n for n in N if n[8] == "1" or n[9] == "1"]
    print(f"   nets connected to cores {len(M)}")
    if not M:
        open(outp, "w").close(); return
    w, h, pins = lef_pins(lefp)
    if w is None: sys.exit(f"   SIZE of MACRO {MAC} not found in the LEF <<<")
    xs = {p[0] for p in pins.values()}; ys = {p[1] for p in pins.values()}
    print(f"   LEF: {MAC} {w:.2f} x {h:.2f} um, {len(pins)} pins ({len(xs)} distinct x, {len(ys)} distinct y)")
    want = {norm(n[1]): n for n in M}
    dbu = 1000.0; comp = {}; nets = {}; sec = None; stmt = ""; cur = None; buf = []
    for ln in open(defp, errors="replace"):
        s = ln.strip()
        if s.startswith("UNITS DISTANCE MICRONS"): dbu = float(s.split()[3]); continue
        if sec is None:
            if s.startswith("COMPONENTS "): sec = "C"; stmt = ""
            elif s.startswith("NETS "): sec = "N"
            continue
        if sec == "C":
            if s.startswith("END COMPONENTS"): sec = None; continue
            stmt += " " + s
            if s.endswith(";"):
                if f" {MAC} " in stmt + " ":
                    m = re.search(r"-\s+(\S+)\s+" + MAC + r"\b.*?(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\w+)", stmt)
                    if m: comp[norm(m.group(1))] = (int(m.group(2)) / dbu, int(m.group(3)) / dbu, m.group(4))
                stmt = ""
            continue
        if sec == "N":
            if s.startswith("END NETS"): break
            if s.startswith("- "):
                nm = norm(s.split()[1]); cur = nm if nm in want else None; buf = []
            if cur is not None:
                buf.append(s)
                if s.endswith(";"): nets[cur] = " ".join(buf); cur = None
    print(f"   DEF: {len(comp)} core instances, found {len(nets)} / {len(want)} of the needed nets")
    out = open(outp, "w"); nok = 0
    for key, n in want.items():
        txt = nets.get(key)
        if txt is None: print(f"   {n[1]}: net not found in the DEF"); continue
        conn = txt.split("+")[0]
        mp = [(norm(a), norm(b)) for a, b in re.findall(r"\(\s*(\S+)\s+(\S+)\s*\)", conn) if norm(a) in comp]
        if len(mp) != 1: print(f"   {n[1]}: {len(mp)} core pins on the net (need exactly 1), left alone"); continue
        inst, pin = mp[0]
        if pin not in pins: print(f"   {n[1]}: no pin {pin} in the LEF"); continue
        X, Y, o = comp[inst]; cx, cy, d = pins[pin]
        px, py = xform(cx, cy, X, Y, o, w, h)
        pts = []; lx = ly = None
        rt = txt.split("ROUTED", 1)[1] if "ROUTED" in txt else ""
        for seg in re.split(r"\bNEW\b", rt):
            lx = ly = None
            for a, b in re.findall(r"\(\s*(-?\d+|\*)\s+(-?\d+|\*)(?:\s+-?\d+)?\s*\)", seg):
                x = lx if a == "*" else int(a) / dbu; y = ly if b == "*" else int(b) / dbu
                if x is None or y is None: continue
                pts.append((x, y)); lx, ly = x, y
        dist = min(((x - px) ** 2 + (y - py) ** 2) ** 0.5 for x, y in pts) if pts else 1e9
        ok = dist <= TOL
        x0, y0, x1, y1 = X, Y, X + w, Y + h
        e = min((abs(px - x0), "L"), (abs(px - x1), "R"), (abs(py - y0), "B"), (abs(py - y1), "T"))[1]
        bx, by = {"L": (x0 - OFF, py), "R": (x1 + OFF, py), "B": (px, y0 - OFF), "T": (px, y1 + OFF)}[e]
        io = "out" if n[8] == "1" else "in"
        out.write(f"MP|{n[1]}|{inst}|{pin}|{io}|{px:.3f}|{py:.3f}|{bx:.3f}|{by:.3f}|{dist:.2f}|{int(ok)}\n"); nok += ok
        print(f"   {n[1][:44]:44s} {inst}/{pin} ({io}) pin ({px:.1f}, {py:.1f}) edge {e} -> repeater ({bx:.1f}, {by:.1f}); distance to routing {dist:.2f} um {'ok' if ok else '<<< mismatch, left alone'}")
    out.close()
    print(f"   core pin coordinates verified {nok} / {len(want)}")

if __name__ == "__main__":
    main(*sys.argv[1:5])
