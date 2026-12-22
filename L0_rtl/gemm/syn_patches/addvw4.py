# add VW=4 synthesis tasks to syn/run_syn.py (pf_gemm4 / pf_mlp4): copy the pf_gemm / pf_mlp entries, add "VW": 4 to the parameters, insert before the original entries (same dict)
import re, sys
p = "syn/run_syn.py"; s = open(p).read(); n = 0
for name in ("pf_gemm", "pf_mlp"):
    for m in reversed(list(re.finditer(r'\n([ \t]*)"' + name + r'"\s*:\s*\(', s))):
        i = m.end() - 1; d = 0; j = i
        while True:
            if s[j] == "(": d += 1
            elif s[j] == ")":
                d -= 1
                if d == 0: break
            j += 1
        ent = s[i:j + 1]
        a = ent.index("{"); b = ent.index("}", a)
        ent4 = ent[:b] + ', "VW": 4' + ent[b:]
        s = s[:m.start()] + "\n" + m.group(1) + '"' + name + '4": ' + ent4 + "," + s[m.start():]
        n += 1
open(p, "w").write(s); print("added VW=4 synthesis tasks:", n)
