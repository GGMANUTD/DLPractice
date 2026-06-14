import numpy as np

from .utils import col2im, im2col


class Linear:
    def __init__(self, in_features, out_features, weight_scale=None):
        if weight_scale is None:
            weight_scale = np.sqrt(2.0 / in_features)
        self.w = (np.random.randn(in_features, out_features) * weight_scale).astype(np.float32)
        self.b = np.zeros(out_features, dtype=np.float32)
        self.dw = np.zeros_like(self.w)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x, training=True):
        # 反向传播要用到原来的输入，所以这里先存一下
        self.x = x
        return x @ self.w + self.b

    def backward(self, dout):
        # dout是后一层传回来的梯度，按链式法则往前算
        self.dw[...] = self.x.T @ dout
        self.db[...] = dout.sum(axis=0)
        return dout @ self.w.T

    def params_and_grads(self):
        return [(self.w, self.dw), (self.b, self.db)]


class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, x, training=True):
        # 记住哪些位置大于0，反向时小于0的地方梯度直接清掉
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask

    def params_and_grads(self):
        return []


class Flatten:
    def __init__(self):
        self.old_shape = None

    def forward(self, x, training=True):
        # Flatten只是改形状，反向时要改回原来的图片形状
        self.old_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.old_shape)

    def params_and_grads(self):
        return []


class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_h, self.kernel_w = kernel_size
        self.stride = stride
        self.padding = padding

        fan_in = in_channels * self.kernel_h * self.kernel_w
        scale = np.sqrt(2.0 / fan_in)
        self.w = (np.random.randn(out_channels, in_channels, self.kernel_h, self.kernel_w) * scale).astype(np.float32)
        self.b = np.zeros(out_channels, dtype=np.float32)
        self.dw = np.zeros_like(self.w)
        self.db = np.zeros_like(self.b)

        self.x_shape = None
        self.cols = None
        self.out_hw = None

    def forward(self, x, training=True):
        n, _, h, w = x.shape
        out_h = (h + 2 * self.padding - self.kernel_h) // self.stride + 1
        out_w = (w + 2 * self.padding - self.kernel_w) // self.stride + 1

        self.x_shape = x.shape
        self.out_hw = (out_h, out_w)
        # 把每个卷积窗口拉成一列，后面就可以直接做矩阵乘法
        self.cols = im2col(x, self.kernel_h, self.kernel_w, self.padding, self.stride)

        w_col = self.w.reshape(self.out_channels, -1)
        out = w_col @ self.cols + self.b[:, None]
        # 前面矩阵乘法算出来不是NCHW，这里换回常见的图片格式
        out = out.reshape(self.out_channels, out_h, out_w, n)
        return out.transpose(3, 0, 1, 2)

    def backward(self, dout):
        out_h, out_w = self.out_hw
        # 和forward里的im2col对齐，先把dout 也整理成二维矩阵
        dout_col = dout.transpose(1, 2, 3, 0).reshape(self.out_channels, -1)

        self.db[...] = dout_col.sum(axis=1)
        self.dw[...] = (dout_col @ self.cols.T).reshape(self.w.shape)

        w_col = self.w.reshape(self.out_channels, -1)
        dcols = w_col.T @ dout_col
        # dcols是展开后的梯度，最后还要折回输入图片的形状
        return col2im(dcols, self.x_shape, self.kernel_h, self.kernel_w, self.padding, self.stride)

    def params_and_grads(self):
        return [(self.w, self.dw), (self.b, self.db)]


class BatchNorm:
    def __init__(self, num_features, eps=1e-5, momentum=0.9):
        self.gamma = np.ones(num_features, dtype=np.float32)
        self.beta = np.zeros(num_features, dtype=np.float32)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var = np.ones(num_features, dtype=np.float32)
        self.eps = eps
        self.momentum = momentum

        self.x_hat = None
        self.inv_std = None
        self.axes = None
        self.param_shape = None

    def _shape_for(self, x):
        # 全连接和卷积的输入维度不一样，gamma/beta的广播形状也不一样
        if x.ndim == 2:
            return (1, x.shape[1]), (0,)
        if x.ndim == 4:
            return (1, x.shape[1], 1, 1), (0, 2, 3)
        raise ValueError("BatchNorm only supports 2D or 4D input")

    def forward(self, x, training=True):
        self.param_shape, self.axes = self._shape_for(x)
        gamma = self.gamma.reshape(self.param_shape)
        beta = self.beta.reshape(self.param_shape)

        if training:
            mean = x.mean(axis=self.axes, keepdims=True)
            var = x.var(axis=self.axes, keepdims=True)
            flat_mean = mean.reshape(-1)
            flat_var = var.reshape(-1)
            # 测试时不能再用当前batch的均值方差，所以训练时顺手维护一份
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * flat_mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * flat_var
        else:
            mean = self.running_mean.reshape(self.param_shape)
            var = self.running_var.reshape(self.param_shape)

        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.x_hat = (x - mean) * self.inv_std
        return gamma * self.x_hat + beta

    def backward(self, dout):
        gamma = self.gamma.reshape(self.param_shape)
        dx_hat = dout * gamma
        m = 1
        for axis in self.axes:
            m *= dout.shape[axis]

        self.dgamma[...] = np.sum(dout * self.x_hat, axis=self.axes)
        self.dbeta[...] = np.sum(dout, axis=self.axes)
        # 这里用的是batchnorm反向传播的合并公式
        dx = dx_hat - np.sum(dx_hat, axis=self.axes, keepdims=True)
        dx -= self.x_hat * np.sum(dx_hat * self.x_hat, axis=self.axes, keepdims=True)
        return dx * self.inv_std / m

    def params_and_grads(self):
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]


class MaxPool2D:
    def __init__(self, kernel_size=2, stride=2):
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.kernel_h, self.kernel_w = kernel_size
        self.stride = stride
        self.x_shape = None
        self.cols = None
        self.max_idx = None

    def forward(self, x, training=True):
        n, c, h, w = x.shape
        out_h = (h - self.kernel_h) // self.stride + 1
        out_w = (w - self.kernel_w) // self.stride + 1
        self.x_shape = x.shape

        # 池化也可以借im2col，把每个池化窗口摊平后直接取最大值
        x_reshaped = x.reshape(n * c, 1, h, w)
        cols = im2col(x_reshaped, self.kernel_h, self.kernel_w, padding=0, stride=self.stride)
        self.cols = cols
        self.max_idx = np.argmax(cols, axis=0)
        out = cols[self.max_idx, np.arange(cols.shape[1])]
        return out.reshape(out_h, out_w, n, c).transpose(2, 3, 0, 1)

    def backward(self, dout):
        n, c, h, w = self.x_shape
        dmax = np.zeros_like(self.cols)
        dout_flat = dout.transpose(2, 3, 0, 1).ravel()
        # 最大池化的梯度只传给当时取到最大值的位置
        dmax[self.max_idx, np.arange(self.cols.shape[1])] = dout_flat
        dx = col2im(dmax, (n * c, 1, h, w), self.kernel_h, self.kernel_w, padding=0, stride=self.stride)
        return dx.reshape(self.x_shape)

    def params_and_grads(self):
        return []


class SoftmaxCrossEntropyLoss:
    def __init__(self, eps=1e-12):
        self.eps = eps
        self.probs = None
        self.y = None

    def forward(self, logits, y):
        # 先减最大值，避免exp太大溢出
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        self.probs = exp / exp.sum(axis=1, keepdims=True)
        self.y = y
        picked = self.probs[np.arange(len(y)), y]
        # eps防止极端情况下log(0)
        return -np.log(picked + self.eps).mean()

    def backward(self):
        dx = self.probs.copy()
        # softmax+CE合在一起后，梯度就是概率减one-hot
        dx[np.arange(len(self.y)), self.y] -= 1.0
        return dx / len(self.y)
