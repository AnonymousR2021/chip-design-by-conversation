"""SRAM macro LEF in ORFS's FakeRAM 2.0 format (asap7), for full place-and-route / GDS.
Area / timing / power models are exactly those of gen_sram.py (calls its model / lib directly); only the LEF changes:
  - signal pins: M4, left edge (right edge too when they do not fit), 0.024 x 0.024, y aligned to M4 tracks (multiples of 0.048), pitch >= 2 tracks
  - power: M4 horizontal stripes alternating VSS / VDD, width 0.096, pitch 0.768 (same as fakeram7), connected by ORFS's macro power grid (M4-M5)
  - obstructions: M1-M4 over the whole macro (same as fakeram7)
If the height is not enough for the pins it is increased automatically (rounded to the 0.270 row height) and the area is updated.
Usage: python3 gen_sram_fr.py output_dir W D MW [W D MW ...]"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_sram as G

TRK, PW, PP, PWID = 0.048, 0.024, 0.768, 0.096
MG = 0.48   # round 5: minimum distance of pins from the top/bottom macro edges (10 M4 tracks)

def pins(W, MW):
    L = []
    for pn, d, w in G.ports(W, MW):
        L += [(pn if w == 0 else f"{pn}[{i}]", d) for i in range(max(w, 1))]
    return L

def plan(W, D, MW):
    m = dict(G.model(W, D, MW)); P = pins(W, MW); n = len(P)
    # use the left edge only first; each pin gets at least 2 tracks (0.096); leave 1 track at top and bottom
    def fit(h, sides):
        per = math.ceil(n / sides); slots = int(round((h - 2 * MG) / TRK, 6))
        return per, (slots // per if per else 0)
    h, sides = m["h"], 1
    per, step = fit(h, 1)
    if step < 2:
        per, step = fit(h, 2); sides = 2
    if step < 2:                                      # does not fit on either edge: increase height
        h = math.ceil((math.ceil(n / 2) * 2 * TRK + 2 * MG) / G.ROW_H) * G.ROW_H; sides = 2
        per, step = fit(h, 2)
    m["h"] = round(h, 3); m["area"] = round(m["w"] * m["h"], 3)
    pos = []
    for k, (pn, d) in enumerate(P):
        side, idx = (0, k) if sides == 1 else (k % 2, k // 2)
        y = MG + TRK * idx * step
        x = 0.0 if side == 0 else round(m["w"] - PW, 3)
        pos.append((pn, d, round(x, 3), round(y, 3)))
    return m, pos

def lef(W, D, MW):
    m, pos = plan(W, D, MW); n = G.name(W, D, MW); w, h = m["w"], m["h"]
    L = ["VERSION 5.7 ;", 'BUSBITCHARS "[]" ;', f"MACRO {n}", f"  FOREIGN {n} 0 0 ;", "  SYMMETRY X Y R90 ;",
         f"  SIZE {w:.3f} BY {h:.3f} ;", "  CLASS BLOCK ;"]
    for pn, d, x, y in pos:
        L += [f"  PIN {pn}", f"    DIRECTION {'INPUT' if d == 'input' else 'OUTPUT'} ;", "    USE SIGNAL ;", "    SHAPE ABUTMENT ;",
              "    PORT", "      LAYER M4 ;", f"      RECT {x:.3f} {y:.3f} {x + PW:.3f} {y + PW:.3f} ;", "    END", f"  END {pn}"]
    for net, use, off in (("VSS", "GROUND", 0.0), ("VDD", "POWER", PP / 2)):
        L += [f"  PIN {net}", "    DIRECTION INOUT ;", f"    USE {use} ;", "    PORT", "      LAYER M4 ;"]
        y = off
        while y + PWID <= h + 1e-9:
            L.append(f"      RECT {2 * TRK:.3f} {y:.3f} {w - 2 * TRK:.3f} {y + PWID:.3f} ;"); y += PP
        L += ["    END", f"  END {net}"]
    L += ["  OBS"] + sum(([f"    LAYER {ly} ;", f"    RECT 0 0 {w:.3f} {h:.3f} ;"] for ly in ("M1", "M2", "M3", "M4")), []) + ["  END", f"END {n}", "", "END LIBRARY"]
    return "\n".join(L) + "\n", m

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    a = list(map(int, sys.argv[2:]))
    for i in range(0, len(a), 3):
        W, D, MW = a[i:i + 3]
        txt, m = lef(W, D, MW)
        open(f"{out}/{G.name(W, D, MW)}.lef", "w").write(txt)
        open(f"{out}/{G.name(W, D, MW)}.lib", "w").write(G.lib(W, D, MW, m).replace(f"area : {G.model(W, D, MW)['area']};", f"area : {m['area']};"))
        print(f"{G.name(W, D, MW)}: {m['w']} x {m['h']} um = {m['area']} um^2 ({len(pins(W, MW))} pins)")
