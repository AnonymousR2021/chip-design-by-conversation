# count flip-flops in a hierarchical netlist (read-only): flip-flops in each module x times it is instantiated, accumulated from the top down. Usage: python3 hier_ff.py <netlist> <top module>
import re, sys
txt = open(sys.argv[1], errors="replace").read(); top = sys.argv[2]
mods = {}
for m in re.finditer(r"^\s*module\s+(\\\S+|\w+)\s*[(#;](.*?)^\s*endmodule", txt, re.S | re.M):
    mods[m.group(1)] = m.group(2)
ff = {}; sub = {}
for n, body in mods.items():
    ff[n] = len(re.findall(r"^\s*(?:\\\$_)?\S*DFF\S*\s+\S", body, re.M))
    cnt = {}
    for k in mods:
        if k == n: continue
        c = len(re.findall(r"^\s*" + re.escape(k) + r"\s+\S", body, re.M))
        if c: cnt[k] = c
    sub[n] = cnt
memo = {}
def tot(n):
    if n not in memo: memo[n] = ff[n] + sum(c * tot(k) for k, c in sub[n].items())
    return memo[n]
if top not in mods: print(f"no module {top}"); sys.exit(1)
print(f"FFTOTAL {tot(top)}")
for k, c in sub[top].items(): print(f"   {c} x {k} ({tot(k)} bits each)")
print(f"   top level itself {ff[top]} bits")
