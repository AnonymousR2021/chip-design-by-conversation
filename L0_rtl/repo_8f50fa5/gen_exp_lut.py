"""Generates the exp lookup table (112 entries, 17 bits): first 48 entries T1[hi] = round(65536*exp(-hi/4)), last 64 entries T2[lo] = round(65536*exp(-lo/256)).
exp(-d/256) = T1[d>>6] * T2[d&63] / 2^32  (d is max - x in Q8 fixed point; d >= 48*64=3072, i.e. below exp(-12), treated as 0)."""
import math


def exp_lut():
    t1 = [int(round(65536.0 * math.exp(-hi / 4.0))) for hi in range(48)]
    t2 = [int(round(65536.0 * math.exp(-lo / 256.0))) for lo in range(64)]
    return t1 + t2


if __name__ == "__main__":
    with open("exp_lut.hex", "w") as f:
        for v in exp_lut():
            f.write("%05x\n" % v)
    print("wrote exp_lut.hex (112 entries)")
