"""
UGAT-Net: User-aware Grouped Attention Network
多用户电力负荷预测 —— 用户感知分组注意力网络

核心思路（基于 iTransformer 范式）：
1. iTransformer 把"变量"当作 token，这里把"用户"当作 token；
2. GroupAttention 学习用户的软分组，把同组相似性作为注意力偏置注入；
3. 这样既捕捉跨用户的相关模式，又保留每个用户自身的特征。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupAttention(nn.Module):
    """用户感知分组注意力：学习软分组，并将分组关系注入自注意力。"""

    def __init__(self, d_model, n_groups=4, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        # 可学习的分组中心，用于计算每个用户属于各组的概率
        self.group_centers = nn.Parameter(torch.randn(n_groups, d_model) * 0.1)
        # 分组偏置强度（可学习）
        self.bias_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        # x: [B, N, D]  B=batch, N=用户数, D=特征维度
        B, N, D = x.shape

        # 用户 -> 分组的软分配 [B, N, K]
        assign = F.softmax(torch.einsum("bnd,kd->bnk", x, self.group_centers), dim=-1)
        # 同组相似度 [B, N, N]
        bias = torch.bmm(assign, assign.transpose(1, 2))

        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(2)                       # each [B, N, H, d]
        q, k, v = (t.permute(0, 2, 1, 3) for t in (q, k, v))  # [B, H, N, d]

        score = torch.matmul(q, k.transpose(-1, -2)) / (self.d_head ** 0.5)
        score = score + self.bias_scale * bias.unsqueeze(1)   # 注入分组偏置
        attn = F.softmax(score, dim=-1)
        out = torch.matmul(attn, v)                           # [B, H, N, d]
        out = out.permute(0, 2, 1, 3).reshape(B, N, D)
        return self.proj(out)


class UGATNet(nn.Module):
    """完整网络：用户序列嵌入 -> 多层分组注意力 -> 预测未来负荷。"""

    def __init__(self, seq_len, pred_len, n_users, d_model=64,
                 n_groups=4, n_heads=4, e_layers=2):
        super().__init__()
        # 把每个用户的整条历史序列投影成一个 token
        self.embed = nn.Linear(seq_len, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn": GroupAttention(d_model, n_groups, n_heads),
                "norm1": nn.LayerNorm(d_model),
                "ffn": nn.Sequential(
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Linear(d_model * 2, d_model),
                ),
                "norm2": nn.LayerNorm(d_model),
            })
            for _ in range(e_layers)
        ])
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x):
        # x: [B, T, N]  T=历史长度, N=用户数
        z = self.embed(x.transpose(1, 2))            # [B, N, D]
        for layer in self.layers:
            z = layer["norm1"](z + layer["attn"](z))  # 残差 + 分组注意力
            z = layer["norm2"](z + layer["ffn"](z))   # 残差 + FFN
        out = self.head(z)                            # [B, N, pred_len]
        return out.transpose(1, 2)                    # [B, pred_len, N]


if __name__ == "__main__":
    model = UGATNet(seq_len=96, pred_len=24, n_users=10)
    x = torch.randn(4, 96, 10)
    y = model(x)
    print("模型输出形状:", tuple(y.shape))  # 期望 (4, 24, 10)
    print("参数量:", sum(p.numel() for p in model.parameters()))
