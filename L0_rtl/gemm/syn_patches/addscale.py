# add scaled synthesis tasks to syn/run_syn.py: copy the pf_gemm / pf_mlp entries, change only the size parameters (R / C / S / VW), insert before the original entries (same dict)
import ast, re
p = "syn/run_syn.py"; s = open(p).read()
JOBS = {
    "pf_gemm": [("sg_r8c8s4", dict(R=8, C=8, S=4)), ("sg_r16c16s4", dict(R=16, C=16, S=4)),
                ("sg_r32c32s4", dict(R=32, C=32, S=4)), ("sg_r16c16s8", dict(R=16, C=16, S=8))],
    "pf_mlp":  [("sm_c8", dict(C=8, VW=1)), ("sm_c16", dict(C=16, VW=1)), ("sm_c32", dict(C=32, VW=1)), ("sm_c32v4", dict(C=32, VW=4))],
}
n = 0
for name, variants in JOBS.items():
    ms = list(re.finditer(r'\n([ \t]*)"' + name + r'"\s*:\s*\(', s))
    for m in reversed(ms):
        i = m.end() - 1; d = 0; j = i
        while True:
            if s[j] == "(": d += 1
            elif s[j] == ")":
                d -= 1
                if d == 0: break
            j += 1
        ent = ast.literal_eval(s[i:j + 1])
        add = ""
        for nm, ov in variants:
            e = list(ent); par = dict(e[2]); par.update(ov); e[2] = par
            add += "\n" + m.group(1) + repr(nm) + ": " + repr(tuple(e)) + ","
            n += 1
        s = s[:m.start()] + add + s[m.start():]
open(p, "w").write(s); print("scaled synthesis tasks added:", n, "items")
