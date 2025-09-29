import torch
import math

# SGD 类定义 (同上)
class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)
    
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1
        return loss

# 训练和可视化
weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr=1e3)
losses = []

print("训练进度:")
print("-" * 50)

for t in range(10):
    opt.zero_grad()
    loss = (weights**2).mean()
    loss_val = loss.cpu().item()
    losses.append(loss_val)
    
    # 实时显示进度条
    progress = int((t + 1) / 10 * 30)
    bar = "█" * progress + "░" * (30 - progress)
    print(f"\rEpoch {t+1:2d}/10 |{bar}| Loss: {loss_val:.4f}", end="")
    
    loss.backward()
    opt.step()

# 最终结果
print(f"\n\n最终结果:")
print(f"初始损失: {losses[0]:.4f}")
print(f"最终损失: {losses[-1]:.4f}")
print(f"改善程度: {((losses[0] - losses[-1]) / losses[0] * 100):.1f}%")

# 简单的ASCII图表
print(f"\n损失曲线 (每个'*'代表一个epoch):")
max_loss = max(losses)
for i, loss in enumerate(losses):
    height = int(loss / max_loss * 10)
    print(f"Epoch {i+1:2d}: {'*' * height} ({loss:.4f})")

