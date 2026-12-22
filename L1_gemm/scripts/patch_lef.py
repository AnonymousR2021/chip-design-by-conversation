# round 5 (5c): SRAM LEF pins kept away from the top/bottom macro edges (industry: memory compilers do not put pins at macro corners).
#   Fallback round, 19 DRC: WMB placed edge to edge vertically in the array (the placer rtl_macro_placer does not support halos: MPL-0074 -halo_* deprecated),
#   clock pins only 0.048 um from the edge -> directly facing the M4 blockage of the neighboring macro. Changed to pins >= MG (0.48 um = 10 M4 tracks) from the top/bottom edges.
#   Macro size / area / timing models unchanged (only made taller under the original rule if the pins do not fit, and MG is included when making it taller).
import sys
p = sys.argv[1]; s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, ("gen_sram_fr.py differs from what was expected", a[:60]); s = s.replace(a, b)
rep("TRK, PW, PP, PWID = 0.048, 0.024, 0.768, 0.096\n",
    "TRK, PW, PP, PWID = 0.048, 0.024, 0.768, 0.096\nMG = 0.48   # round 5: minimum distance of pins from the top/bottom macro edges (10 M4 tracks)\n")
rep("        per = math.ceil(n / sides); slots = int((h - 2 * TRK) / TRK)\n",
    "        per = math.ceil(n / sides); slots = int(round((h - 2 * MG) / TRK, 6))\n")
rep("        h = math.ceil(((math.ceil(n / 2) * 2 + 2) * TRK) / G.ROW_H) * G.ROW_H; sides = 2\n",
    "        h = math.ceil((math.ceil(n / 2) * 2 * TRK + 2 * MG) / G.ROW_H) * G.ROW_H; sides = 2\n")
rep("        y = TRK * (1 + idx * step)\n", "        y = MG + TRK * idx * step\n")
open(p, "w").write(s)
print("gen_sram_fr.py: pins from top/bottom edges >= %.2f um" % 0.48)
