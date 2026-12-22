# tile size / hard-block placement / pin positions. Usage: python3 tile_pins.py <hard-block width um> <hard-block height um> <MX> <MY> <output dir> [x of the hard-block clk pin (relative to the hard block, um)]
#   h6: with a 6th argument -> the tile clk pin goes on the bottom edge facing the hard-block clk pin (hard-block clk is on the bottom edge); other bottom-edge pins keep +-8 um away.
#   Writes <output dir>/area.txt ("W H"), macro_place.tcl, io_pins.tcl.
#   Left/right pairs: dn_in[k] (left) / dn_out[k] (right) at the same y, M4; up_out[k] (left) / up_in[k] (right) at the same y, M6 -- they line up automatically when tiles abut.
#   Bottom edge (M5): tile_id[0..7], mr_v_o, mr_src_o, mr_addr_o[0..31]; top edge (M5): clk.
#   v11: (1) top and bottom channels can differ in width: MY written as "bottom/top" (e.g. 90/50); a single number = same top and bottom.
#        (2) pins in bands (pinplan.py: farthest segment downstream 831 -> 416, upstream 1062 -> 662 um): dn only in the lower PINDN fraction of the left/right edges (default 0.27),
#            up only in the upper PINUP (default 0.15); with PINUPREV=1 (default) up bit 0 is at the top. PINDN=1 PINUP=1 PINUPREV=0 = v10's uniform fill.
import sys, math, os
bw, bh, mx, g = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[5]
myb, myt = (float(v) for v in sys.argv[4].split('/')) if '/' in sys.argv[4] else (float(sys.argv[4]), float(sys.argv[4]))
my = myb
FDN = float(os.environ.get('PINDN', '0.27')); FUP = float(os.environ.get('PINUP', '0.15')); UPREV = os.environ.get('PINUPREV', '1') == '1'
CX = float(sys.argv[6]) if len(sys.argv) > 6 else None
SX, SY = 0.054, 0.27                       # asap7 site width / row height
NDN, NUP = 1292, 535
W = math.ceil((bw + 2 * mx) / SY) * SY; H = math.ceil((bh + myb + myt) / SY) * SY
open(f"{g}/area.txt", "w").write(f"{W:.3f} {H:.3f}\n")
x0 = round(round(mx / SX) * SX, 3); y0 = round(round(my / SY) * SY, 3)
open(f"{g}/macro_place.tcl", "w").write(f"place_macro -macro_name u -location {{{x0} {y0}}} -orientation R0\n")
E = 4.0                                     # pin distance from the top/bottom corners, um
def span(n, lo, hi):
    p = (hi - lo) / n
    return [round(lo + p * (k + 0.5), 3) for k in range(n)], p
L = []
yd, pd = span(NDN, E, E + FDN * (H - 2 * E))
yu, pu = span(NUP, H - E - FUP * (H - 2 * E), H - E)
if UPREV: yu = yu[::-1]
for k in range(NDN):
    L.append(f"place_pin -pin_name {{dn_in[{k}]}} -layer M4 -location {{0 {yd[k]}}} -force_to_die_boundary")
    L.append(f"place_pin -pin_name {{dn_out[{k}]}} -layer M4 -location {{{W:.3f} {yd[k]}}} -force_to_die_boundary")
for k in range(NUP):
    L.append(f"place_pin -pin_name {{up_out[{k}]}} -layer M6 -location {{0 {yu[k]}}} -force_to_die_boundary")
    L.append(f"place_pin -pin_name {{up_in[{k}]}} -layer M6 -location {{{W:.3f} {yu[k]}}} -force_to_die_boundary")
bot = [f"tile_id[{k}]" for k in range(8)] + ["mr_v_o", "mr_src_o"] + [f"mr_addr_o[{k}]" for k in range(32)]
if CX is None:
    pb = (W - 2 * mx) / len(bot); xs = [round(mx + pb * (k + 0.5), 3) for k in range(len(bot))]
    clk = (round(W / 2, 3), round(H, 3)); cs = "the center of the top edge"
else:
    xc = round(round((x0 + CX) / SX) * SX, 3); clk = (xc, 0.0); cs = f"the bottom edge x = {xc} (facing the hard-block clk)"
    slots = [x for x in [mx + 0.5 * k for k in range(int((W - 2 * mx) / 0.5))] if abs(x - xc) > 8.0]
    st = len(slots) / len(bot); xs = [round(slots[int(st * (k + 0.5))], 3) for k in range(len(bot))]
for n, x in zip(bot, xs):
    L.append(f"place_pin -pin_name {{{n}}} -layer M5 -location {{{x} 0}} -force_to_die_boundary")
L.append(f"place_pin -pin_name {{clk}} -layer M5 -location {{{clk[0]} {clk[1]:.3f}}} -force_to_die_boundary")
open(f"{g}/io_pins.tcl", "w").write("\n".join(L) + "\n")
print(f"   tile {W:.3f} x {H:.3f} um (hard block {bw} x {bh}, left/right {mx} each, bottom {myb} / top {myt}); hard block placed at ({x0}, {y0})")
print(f"   {len(L)} pins: left/right pairs dn {NDN} (M4, pitch {pd:.3f} um, y {min(yd):.1f} ~ {max(yd):.1f}), up {NUP} (M6, pitch {pu:.3f} um, y {min(yu):.1f} ~ {max(yu):.1f}{', bit 0 at the top' if UPREV else ''}); bottom edge {len(bot)}; clk at {cs}")
# minimum pitch: 3x the M4 track 0.048 / M6 track 0.064 um (after v11 banding dn ~0.19, up ~0.25)
if pd < 0.144 or pu < 0.192: print("   [note] pin pitch below 3 tracks <<<")
