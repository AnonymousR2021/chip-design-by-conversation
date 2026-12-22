s = open("test_dc.py").read()
rep = [
("    noise = {\"on\": False, \"n\": 0}\n", "    noise = {\"on\": False, \"n\": 0}\n    nrng = random.Random(SEED + 7777)               # separate random numbers for noise, model data independent of timing\n"),
("            if pend == 0 and rng.random() < 0.05:", "            if pend == 0 and nrng.random() < 0.05:"),
("            v = 1 if (noise[\"on\"] and rng.random() < NOISE) else 0", "            v = 1 if (noise[\"on\"] and nrng.random() < NOISE) else 0"),
("dut.n_addr.value = rng.randrange(4096)", "dut.n_addr.value = nrng.randrange(4096)"),
("""        await Timer(1, "ns")
        return int(dut.hs_rdata.value)
""", """        await Timer(1, "ns")
        v = int(dut.hs_rdata.value)
        await FallingEdge(dut.clk)                   # back to the falling edge; otherwise after several reads in a row it crosses a rising edge and the first cycle of the next rd_vmem reads the old address
        return v
"""),
]
for a, b in rep:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open("test_dc.py", "w").write(s)
print("test_dc.py modified")
