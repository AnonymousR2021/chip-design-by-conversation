"""Generates the rsqrt lookup table (1024 entries, 16 bits): index = {lowest bit of e, top 9 bits of the mantissa fraction}.
t = (1+f) * 2^e (e = 2h + e0), rsqrt(t) = L / 2^15 / 2^h, where L = round(2^15 / sqrt((1+f_mid) * 2^e0))."""
import math


def rsqrt_lut():
    lut = []
    for e0 in (0, 1):
        for j in range(512):
            m = (1.0 + (j + 0.5) / 512.0) * (2.0 if e0 else 1.0)
            lut.append(min(65535, int(round(32768.0 / math.sqrt(m)))))
    return lut


if __name__ == "__main__":
    with open("rsqrt_lut.hex", "w") as f:
        for v in rsqrt_lut():
            f.write("%04x\n" % v)
    print("wrote rsqrt_lut.hex (1024 entries)")
