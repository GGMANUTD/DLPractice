import numpy as np


def one_hot(y, num_classes):
    out = np.zeros((len(y), num_classes), dtype=np.float32)
    out[np.arange(len(y)), y] = 1.0
    return out


def iterate_minibatches(x, y, batch_size, shuffle=True, seed=None):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(x))
    if shuffle:
        # 每个epoch打乱一下，训练会稳一点
        rng.shuffle(idx)

    for start in range(0, len(x), batch_size):
        batch_idx = idx[start:start + batch_size]
        yield x[batch_idx], y[batch_idx]


def im2col(x, kernel_h, kernel_w, padding=0, stride=1):
    n, c, h, w = x.shape
    out_h = (h + 2 * padding - kernel_h) // stride + 1
    out_w = (w + 2 * padding - kernel_w) // stride + 1

    x_pad = np.pad(
        x,
        ((0, 0), (0, 0), (padding, padding), (padding, padding)),
        mode="constant",
    )

    # 下面这些下标就是一次性列出所有卷积窗口的位置
    i0 = np.repeat(np.arange(kernel_h), kernel_w)
    i0 = np.tile(i0, c)
    i1 = stride * np.repeat(np.arange(out_h), out_w)
    j0 = np.tile(np.arange(kernel_w), kernel_h)
    j0 = np.tile(j0, c)
    j1 = stride * np.tile(np.arange(out_w), out_h)
    k = np.repeat(np.arange(c), kernel_h * kernel_w)

    cols = x_pad[:, k[:, None], i0[:, None] + i1[None, :], j0[:, None] + j1[None, :]]
    # 最后整理成二维矩阵，卷积层就可以用矩阵乘法来算
    return cols.transpose(1, 2, 0).reshape(c * kernel_h * kernel_w, -1)


def col2im(cols, x_shape, kernel_h, kernel_w, padding=0, stride=1):
    n, c, h, w = x_shape
    out_h = (h + 2 * padding - kernel_h) // stride + 1
    out_w = (w + 2 * padding - kernel_w) // stride + 1
    x_pad = np.zeros((n, c, h + 2 * padding, w + 2 * padding), dtype=cols.dtype)

    i0 = np.repeat(np.arange(kernel_h), kernel_w)
    i0 = np.tile(i0, c)
    i1 = stride * np.repeat(np.arange(out_h), out_w)
    j0 = np.tile(np.arange(kernel_w), kernel_h)
    j0 = np.tile(j0, c)
    j1 = stride * np.tile(np.arange(out_w), out_h)
    k = np.repeat(np.arange(c), kernel_h * kernel_w)

    cols_reshaped = cols.reshape(c * kernel_h * kernel_w, out_h * out_w, n)
    cols_reshaped = cols_reshaped.transpose(2, 0, 1)
    # 窗口之间会重叠，所以这里不能直接赋值，要把梯度累加回去
    np.add.at(
        x_pad,
        (slice(None), k[:, None], i0[:, None] + i1[None, :], j0[:, None] + j1[None, :]),
        cols_reshaped,
    )

    if padding == 0:
        return x_pad
    return x_pad[:, :, padding:-padding, padding:-padding]
