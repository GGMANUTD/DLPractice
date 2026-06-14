class SGD:
    def __init__(self, params_and_grads, lr=1e-2, weight_decay=0.0):
        self.params_and_grads = list(params_and_grads)
        self.lr = lr
        self.weight_decay = weight_decay

    def step(self):
        for p, g in self.params_and_grads:
            if self.weight_decay:
                g = g + self.weight_decay * p
            p -= self.lr * g
