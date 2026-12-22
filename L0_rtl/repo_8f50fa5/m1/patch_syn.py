# A1: adds 4 MAC array slices of different sizes to run_syn.py (other parameters same as pf_gemm), used to separate "per PE" and "per column / C^2" area
import sys
p = "syn/run_syn.py"; s = open(p).read()
if '"a1_44"' in s: print("run_syn.py already has the A1 tasks"); sys.exit(0)
a = '''        "pf_attn": ("attn_top", ["softmax.v", "attn_top.v"], {"R": 8, "C": 8, "S": 2, "EXT_GEMM": 1, "NMAX": 1024}),\n'''
assert s.count(a) == 1, "pf_attn task line not found"
add = ""
for nm, r, c in (("a1_44", 4, 4), ("a1_168", 16, 8), ("a1_816", 8, 16), ("a1_1616", 16, 16)):
    add += (f'        "{nm}": ("gemm_top5", ["array_ov3.v", "array_sk3.v", "outfuse3.v", "tile5.v", "gemm_top5.v", "syn/sync_ram_macro.v"],\n'
            f'                    {{"R": {r}, "C": {c}, "S": 2, "EXT_MEM": 1, "NBUF": 4, "AMAXD": 1024, "WMAXD": 256, "MAXNB": 256, "MAXBR": 1024}}),\n')
s = s.replace(a, a + "        # A1 (architecture review): MAC array slices of different sizes, for area breakdown\n" + add)
open(p, "w").write(s); print("run_syn.py: added a1_44 / a1_168 / a1_816 / a1_1616")
