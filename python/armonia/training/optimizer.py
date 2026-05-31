import torch
import torch.nn as nn
import math


class AdamW:
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.95), eps=1e-8,
                 weight_decay=0.1, warmup_steps=1000, total_steps=100000, min_lr_ratio=0.1):
        self.params = list(params)
        self.defaults = {"lr": lr, "betas": betas, "eps": eps,
                         "weight_decay": weight_decay}
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        self.state = [{"exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
                      for p in self.params if p.requires_grad]
        self.param_groups = [[p for p in self.params if p.requires_grad]]
        self.step_num = 0

    def get_lr(self):
        if self.step_num < self.warmup_steps:
            return self.defaults["lr"] * (self.step_num + 1) / self.warmup_steps
        progress = (self.step_num - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.defaults["lr"] * (self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine_decay)

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        self.step_num += 1
        lr = self.get_lr()
        beta1, beta2 = self.defaults["betas"]
        eps = self.defaults["eps"]
        wd = self.defaults["weight_decay"]

        for i, p in enumerate(self.param_groups[0]):
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[i]

            state["exp_avg"] = beta1 * state["exp_avg"] + (1 - beta1) * grad
            state["exp_avg_sq"] = beta2 * state["exp_avg_sq"] + (1 - beta2) * grad * grad

            bias_corr1 = 1 - beta1 ** self.step_num
            bias_corr2 = 1 - beta2 ** self.step_num

            denom = (state["exp_avg_sq"] / bias_corr2).sqrt() + eps
            update = (state["exp_avg"] / bias_corr1) / denom

            if wd > 0:
                p.data.mul_(1 - lr * wd)
            p.data.add_(-lr * update)

    def state_dict(self):
        return {
            "step": self.step_num,
            "state": self.state,
            "defaults": self.defaults,
        }

    def load_state_dict(self, state_dict):
        self.step_num = state_dict["step"]
        self.state = state_dict["state"]
        self.defaults.update(state_dict["defaults"])
