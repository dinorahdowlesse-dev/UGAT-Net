"""
训练演示：用合成的多用户负荷数据跑通 UGAT-Net 的完整训练流程。
运行方式：python train_demo.py
真实场景：把 generate_synthetic_data 换成你自己的负荷数据加载即可。
"""

import torch
import torch.nn as nn
from model import UGATNet


def generate_synthetic_data(n_users=10, seq_len=96, pred_len=24, n_samples=600, seed=42):
    """生成合成负荷数据：每个用户有不同基线、日周期和噪声。"""
    torch.manual_seed(seed)
    t = torch.arange(seq_len + pred_len).float()
    X, Y = [], []
    for _ in range(n_samples):
        base = 30 + 20 * torch.rand(n_users)               # 用户基线各异
        phase = 2 * torch.pi * torch.rand(n_users)         # 相位各异
        users = []
        for i in range(n_users):
            series = base[i] + 10 * torch.sin(2 * torch.pi * t / 24 + phase[i])
            series = series + 2 * torch.randn(seq_len + pred_len)
            users.append(series)
        series = torch.stack(users, dim=1)                 # [T, N]
        X.append(series[:seq_len])
        Y.append(series[seq_len:])
    return torch.stack(X), torch.stack(Y)


def main():
    seq_len, pred_len, n_users = 96, 24, 10
    X, Y = generate_synthetic_data(n_users, seq_len, pred_len)
    print(f"训练数据: X={tuple(X.shape)}, Y={tuple(Y.shape)}")

    model = UGATNet(seq_len=seq_len, pred_len=pred_len, n_users=n_users)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 30
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, Y)
        loss.backward()
        optimizer.step()
        if ep == 1 or ep % 5 == 0:
            print(f"epoch {ep:2d}/{epochs}  loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        mae = (model(X) - Y).abs().mean().item()
    print(f"训练完成，最终 MAE = {mae:.4f}")


if __name__ == "__main__":
    main()
