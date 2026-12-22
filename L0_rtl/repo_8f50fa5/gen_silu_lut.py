"""SiLU lookup table (SwiGLU gate of Qwen / Llama): input INT8 q (real value q/16), output INT8 (real value/16), same scale as the GELU table of gen_lut.py.
Written as silu_lut.hex (256 entries, index = q + 128)."""
import math

SC = 16.0


def silu_lut():
    t = []
    for q in range(-128, 128):
        x = q / SC
        y = x / (1.0 + math.exp(-x))
        t.append(max(-128, min(127, int(round(y * SC)))))
    return t          # index = q + 128


if __name__ == "__main__":
    with open("silu_lut.hex", "w") as f:
        for v in silu_lut():
            f.write(f"{v & 0xFF:02x}\n")
    print("silu_lut.hex generated (256 entries)")
