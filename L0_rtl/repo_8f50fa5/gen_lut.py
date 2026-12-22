"""GELU lookup table: input INT8 q (real value q/16), output INT8 (real value/16). Written as gelu_lut.hex for Verilog $readmemh."""
import math

SC = 16.0


def gelu_lut():
    t = []
    for q in range(-128, 128):
        x = q / SC
        y = 0.5 * x * (1 + math.erf(x / math.sqrt(2)))
        t.append(max(-128, min(127, int(round(y * SC)))))
    return t          # index = q + 128


if __name__ == "__main__":
    with open("gelu_lut.hex", "w") as f:
        for v in gelu_lut():
            f.write(f"{v & 0xFF:02x}\n")
    print("gelu_lut.hex generated (256 entries)")
