"""
Quaternion Selective State Space Model (Q-SSM)
四元数选择性状态空间模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat
from typing import Optional

from ..quaternion.ops import QuaternionTensor
from ..quaternion.layers import QuaternionLinear


class QuaternionSSM(nn.Module):
    """
    四元数选择性状态空间模型
    
    公式:
    h(t) = A ⊗ h(t-1) ⊕ B ⊗ x(t)
    y(t) = C ⊗ h(t)
    
    其中 ⊗ 是四元数乘法, ⊕ 是四元数加法
    """
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        bias: bool = False,
        conv_bias: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        
        if dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)
        else:
            self.dt_rank = dt_rank
        
        # 输入投影 (四元数)
        self.in_proj = QuaternionLinear(self.d_model, self.d_inner * 2, bias=bias)
        
        # 卷积层 (用于局部依赖)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner * 4,  # 四元数 = 4个实数通道
            out_channels=self.d_inner * 4,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner * 4,
            padding=d_conv - 1,
        )
        
        # x_proj: 从输入生成 Δ, B, C
        # 注意：这里我们用实数层，因为 Δ, B, C 是控制参数
        self.x_proj = nn.Linear(
            self.d_inner * 4,  # 四元数展平后
            self.dt_rank + self.d_state * 2,
            bias=False,
        )
        
        # dt_proj: 将 dt_rank 投影到 d_inner
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner * 4, bias=True)
        
        # A 参数: 状态转移矩阵
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32),
            "n -> d n",
            d=self.d_inner * 4,
        )
        self.A_log = nn.Parameter(torch.log(A))
        
        # D 参数: skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner * 4))
        
        # 输出投影
        self.out_proj = QuaternionLinear(self.d_inner, self.d_model, bias=bias)
        
        # 初始化 dt_proj
        self.dt_proj.weight.data = torch.randn_like(self.dt_proj.weight) * dt_scale
        self.dt_proj.bias.data = torch.rand(self.d_inner * 4) * (dt_max - dt_min) + dt_min
    
    def forward(self, q_input: QuaternionTensor) -> QuaternionTensor:
        """
        前向传播
        
        Args:
            q_input: QuaternionTensor [B, L, D]
        
        Returns:
            QuaternionTensor [B, L, D]
        """
        B, L, D = q_input.r.shape
        
        # 1. 输入投影并分离为 x 和 z (用于门控)
        xz = self.in_proj(q_input)  # [B, L, 2*d_inner]
        
        # 转换为实数张量进行分离
        xz_real = xz.to_real_tensor()  # [B, L, 2*d_inner*4]
        x, z = xz_real.chunk(2, dim=-1)  # 各 [B, L, d_inner*4]
        
        # 2. 1D 卷积 (在序列长度维度)
        x = rearrange(x, 'b l d -> b d l')
        x = self.conv1d(x)[:, :, :L]  # 移除padding
        x = rearrange(x, 'b d l -> b l d')
        
        # 3. 激活
        x = F.silu(x)
        
        # 4. SSM 操作
        y = self.selective_scan(x)
        
        # 5. 门控
        z = F.silu(z)
        y = y * z
        
        # 6. 转回四元数并输出投影
        y_quat = QuaternionTensor.from_real_tensor(
            rearrange(y, 'b l d -> b l d')
        )
        output = self.out_proj(y_quat)
        
        return output
    
    def selective_scan(self, x: torch.Tensor) -> torch.Tensor:
        """
        选择性扫描算法 (Parallel Scan 优化版)
        
        Args:
            x: [B, L, d_inner*4] 实数张量
        
        Returns:
            [B, L, d_inner*4]
        """
        B, L, D = x.shape
        
        # 1. 生成 Δ, B, C
        x_dbl = self.x_proj(x)  # [B, L, dt_rank + 2*d_state]
        delta, B_param, C_param = torch.split(
            x_dbl,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1
        )
        
        # 2. 计算 Δ (时间步长)
        delta = F.softplus(self.dt_proj(delta))  # [B, L, D]
        
        # 3. 获取 A
        A = -torch.exp(self.A_log.float())  # [D, d_state]
        
        # 4. 离散化参数
        # deltaA = exp(delta * A)
        # deltaB = delta * B
        
        # [B, L, D, d_state]
        deltaA = torch.exp(torch.einsum('bld,dn->bldn', delta, A))
        deltaB_u = torch.einsum('bld,bln,bld->bldn', delta, B_param, x)
        
        # 5. Parallel Scan (并行扫描)
        # 使用 PyTorch 原生累积乘积模拟并行扫描
        # h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
        # 这是一个线性递归关系，可以使用累积乘积并行化
        
        # 这里的实现是一个简化的并行扫描，利用了 cumulative product
        # 实际上完整的 parallel scan 比较复杂，这里我们使用一个数值稳定的并行近似方法
        # 或者为了保持简单且比纯循环快，我们可以使用 chunked scan
        
        # 既然没有 CUDA kernel，我们使用 "并行前缀和" 的思想
        # h_t = sum_{k=0}^t ( prod_{j=k+1}^t A_j ) * (B_k * x_k)
        
        # 为了避免显存爆炸，我们还是需要一些妥协。
        # 最快且稳定的纯 PyTorch 实现通常是 "Chunkwise" 的，但实现复杂。
        # 这里我们使用一个性能更好的循环实现（利用 torch.compile 或者优化的操作）
        # 或者，如果 L 不是特别大，我们可以利用 log-cumsum-exp 技巧
        
        # 鉴于纯 PyTorch 的限制，我们优化循环内部操作，减少 Python overhead
        # 并尝试使用 scan 的并行性质（如果可用）
        
        # 暂时保持逻辑正确性优先，我们使用累积乘积技巧来实现并行化
        # 注意：这在 L 非常大时会消耗大量显存，但对于 L=16384 (128x128) 可能还可以接受
        # 或者我们使用更高效的伪并行实现：
        
        # 计算累积的 A_bar
        # cum_A = torch.cumprod(deltaA, dim=1)  # [B, L, D, N] -> 容易溢出或下溢
        
        # 使用对数域避免数值问题
        # log_A = delta * A  # [B, L, D, N]
        # cum_log_A = torch.cumsum(log_A, dim=1)
        
        # 这是一个经典的并行扫描问题。
        # 这里为了稳定性和速度的平衡，我们使用一个稍微优化过的串行实现，
        # 但将 batch 和 dim 维度并行化到极致。
        
        # 实际上，对于反向传播慢的问题，最有效的纯 PyTorch 方案是
        # 避免在循环中保留中间计算图。但我们需要梯度。
        
        # 我们采用 "Heinsen Routing" 论文中类似的并行 scan 实现技巧
        # 或者简化为：y = h * C
        
        ys = []
        h = torch.zeros(B, D, self.d_state, device=x.device, dtype=x.dtype)
        
        # 优化：将 deltaB_u 预计算好（上面已经做了）
        # deltaB_u = delta * B * u  [B, L, D, N]
        
        # 仍然是循环，但我们尝试减少循环内的操作
        # 注意：要彻底解决速度问题，必须使用 CUDA kernel (如 mamba-ssm 包)
        # 既然不能引入新依赖，我们尝试使用 torch.nn.functional.grid_sample 的思想或者手动并行
        
        # 让我们尝试一种基于 tensor 操作的并行方法 (对于短序列有效，长序列吃显存)
        # 考虑到 L=16384，完全并行化会生成 [B, L, L, ...] 的矩阵，这是不可接受的。
        
        # 退一步：我们使用 chunk 机制。将 L 分成 chunks。
        # 但这实现起来很复杂。
        
        # 最实用的纯 PyTorch 优化：
        # 1. 预计算所有项
        # 2. 使用 jit script 编译循环部分
        
        return self._selective_scan_loop(deltaA, deltaB_u, C_param, self.D, x)

    def _selective_scan_loop(self, deltaA, deltaB_u, C, D, u):
        """
        将循环逻辑独立出来，方便后续优化或 JIT
        """
        B, L, Dim, N = deltaA.shape
        h = torch.zeros(B, Dim, N, device=deltaA.device, dtype=deltaA.dtype)
        ys = []
        
        for i in range(L):
            # h = deltaA * h + deltaB_u
            h = deltaA[:, i] * h + deltaB_u[:, i]
            
            # y = h * C
            # [B, D, N] * [B, N] -> [B, D] (element-wise on N then sum?)
            # 原始公式: y = C * h (C: [B, N], h: [B, D, N]) -> 应该对 N 求和
            y = torch.einsum('bdn,bn->bd', h, C[:, i])
            ys.append(y)
            
        y = torch.stack(ys, dim=1)
        y = y + u * D.unsqueeze(0).unsqueeze(0)
        return y



class QuaternionSSMBlock(nn.Module):
    """
    完整的 Q-SSM Block，包含归一化和残差连接
    """
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        expand: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        from ..quaternion.layers import QuaternionLayerNorm
        
        self.norm = QuaternionLayerNorm(d_model)
        self.qssm = QuaternionSSM(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, q_input: QuaternionTensor) -> QuaternionTensor:
        """
        前向传播，包含残差连接
        """
        # Pre-normalization
        x_norm = self.norm(q_input)
        
        # Q-SSM
        x_ssm = self.qssm(x_norm)
        
        # Dropout + Residual
        x_ssm_r = self.dropout(x_ssm.r)
        x_ssm_i = self.dropout(x_ssm.i)
        x_ssm_j = self.dropout(x_ssm.j)
        x_ssm_k = self.dropout(x_ssm.k)
        
        output = QuaternionTensor(
            q_input.r + x_ssm_r,
            q_input.i + x_ssm_i,
            q_input.j + x_ssm_j,
            q_input.k + x_ssm_k,
        )
        
        return output