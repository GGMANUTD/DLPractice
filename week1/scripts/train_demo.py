import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simple_nn import (  # noqa: E402
    BatchNorm,
    Conv2D,
    Flatten,
    Linear,
    MaxPool2D,
    ReLU,
    SGD,
    Sequential,
    SoftmaxCrossEntropyLoss,
)
from simple_nn.data import load_cifar10_small_split  # noqa: E402
from simple_nn.utils import iterate_minibatches  # noqa: E402


def accuracy(model, x, y, batch_size=64):
    hits = 0
    total = 0
    for xb, yb in iterate_minibatches(x, y, batch_size, shuffle=False):
        # 算准确率时不用更新 BatchNorm 的 running mean/var
        logits = model.forward(xb, training=False)
        hits += (logits.argmax(axis=1) == yb).sum()
        total += len(yb)
    return hits / total


def build_model(num_classes):
    return Sequential([
        Conv2D(3, 8, kernel_size=3, padding=1),
        BatchNorm(8),
        ReLU(),
        MaxPool2D(2, 2),
        Flatten(),
        Linear(8 * 8 * 8, 32),
        ReLU(),
        Linear(32, num_classes),
    ])


def main():
    parser = argparse.ArgumentParser()
    default_data = os.path.join(ROOT, "cifar10_small.npz")
    parser.add_argument("--data-file", default=default_data, help="prepared CIFAR-10 npz file")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)

    x_train, y_train, x_test, y_test = load_cifar10_small_split(args.data_file)
    dataset_name = "CIFAR-10 small(3 classes, 16x16)"
    # 这里只取 3 类，所以最后输出维度也按数据里的类别数来定
    model = build_model(num_classes=int(max(y_train.max(), y_test.max())) + 1)
    loss_fn = SoftmaxCrossEntropyLoss()
    optim = SGD(model.params_and_grads(), lr=args.lr, weight_decay=1e-4)

    print(f"dataset: {dataset_name}, train={len(x_train)}, test={len(x_test)}")
    for epoch in range(1, args.epochs + 1):
        losses = []
        for xb, yb in iterate_minibatches(x_train, y_train, args.batch_size, shuffle=True, seed=args.seed + epoch):
            logits = model.forward(xb, training=True)
            loss = loss_fn.forward(logits, yb)
            # 先从 loss 拿到最后一层梯度，再一路反传回去
            model.backward(loss_fn.backward())
            optim.step()
            losses.append(loss)

        train_acc = accuracy(model, x_train, y_train, args.batch_size)
        test_acc = accuracy(model, x_test, y_test, args.batch_size)
        print(
            f"epoch {epoch:02d} | loss {np.mean(losses):.4f} | "
            f"train_acc {train_acc:.3f} | test_acc {test_acc:.3f}"
        )


if __name__ == "__main__":
    main()
