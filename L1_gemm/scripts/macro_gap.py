"""Minimum spacing between macros (checks after floorplanning that the halos took effect).
Usage: python3 macro_gap.py <2_2_floorplan_macro.tcl> <netlist.v> <sram dir>
  Placement: place_macro -macro_name {name} -location {x y} -orientation O   (location = bottom-left corner of the outline)
  Size: SRAM kind used by the instance in the netlist -> SIZE in sram/<kind>.lef; width and height swapped for R90 / R270 / MXR90 / MYR90.
  Spacing: when two macros overlap in projection in one direction, take the edge-to-edge distance in the other direction (diagonal pairs not counted)."""
import re, sys, os
tcl, net, sd = sys.argv[1:4]
size = {}
for f in os.listdir(sd):
    if f.endswith(".lef"):
        m = re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", open(os.path.join(sd, f)).read())
        if m: size[f[:-4]] = (float(m.group(1)), float(m.group(2)))
want = {}
for l in open(tcl):
    m = re.search(r"-macro_name\s+\{([^}]*)\}\s+-location\s+\{([-\d.]+)\s+([-\d.]+)\}\s+-orientation\s+(\S+)", l)
    if m: want[m.group(1).replace("\\", "")] = (float(m.group(2)), float(m.group(3)), m.group(4))
master = {}
pat = re.compile(r"^\s*(" + "|".join(map(re.escape, size)) + r")\s+\\?(\S+)\s*\(") if size else None
with open(net) as f:
    for l in f:
        if "sram_" in l and pat:
            m = pat.match(l)
            if m and m.group(2) in want: master[m.group(2)] = m.group(1)
box = []
for n, (x, y, o) in want.items():
    if n not in master: continue
    w, h = size[master[n]]
    if "90" in o or "270" in o: w, h = h, w
    box.append((n, x, y, x + w, y + h, master[n]))
miss = len(want) - len(box)
best = (1e9, None, None)
for i in range(len(box)):
    a = box[i]
    for b in box[i + 1:]:
        dx = max(b[1] - a[3], a[1] - b[3]); dy = max(b[2] - a[4], a[2] - b[4])
        if dx < 0 and dy < 0: g = min(dx, dy)          # overlap
        elif dx < 0: g = dy
        elif dy < 0: g = dx
        else: continue
        if g < best[0]: best = (g, a, b)
print(f"MACROS {len(want)} placed, {len(box)} with sizes found (missing {miss})")
if best[1]:
    g, a, b = best
    print(f"MINGAP {g:.3f}")
    print(f"   closest pair: {a[0]} ({a[5]}) and {b[0]} ({b[5]}), spacing {g:.3f} um")
