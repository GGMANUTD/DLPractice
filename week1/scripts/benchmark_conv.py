import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simple_nn import Conv2D  # noqa: E402


def conv_forward_slow(x, w, b, stride=1, padding=1):
    n, c, h, width = x.shape
    f, _, kh, kw = w.shape
    out_h = (h + 2 * padding - kh) // stride + 1
    out_w = (width + 2 * padding - kw) // stride + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    out = np.zeros((n, f, out_h, out_w), dtype=x.dtype)

    for i in range(out_h):
        for j in range(out_w):
            patch = x_pad[:, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[:, :, i, j] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3])) + b
    return out


def time_it(fn, repeat=5):
    best = 10 ** 9
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def main():
    np.random.seed(1)
    x = np.random.randn(16, 3, 32, 32).astype(np.float32)
    conv = Conv2D(3, 16, kernel_size=3, padding=1)

    y_fast = conv.forward(x)
    y_slow = conv_forward_slow(x, conv.w, conv.b, stride=1, padding=1)
    print("max diff:", float(np.abs(y_fast - y_slow).max()))

    t_fast = time_it(lambda: conv.forward(x), repeat=8)
    t_slow = time_it(lambda: conv_forward_slow(x, conv.w, conv.b, 1, 1), repeat=3)
    print(f"im2col conv: {t_fast * 1000:.2f} ms")
    print(f"loop conv  : {t_slow * 1000:.2f} ms")
    print(f"speedup    : {t_slow / t_fast:.1f}x")


if __name__ == "__main__":
    main()
