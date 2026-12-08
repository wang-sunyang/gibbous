"""几望 Gibbous —— 纯 numpy 手搓 GPT（DeepSeek 架构版）。

从零实现一个最小的大语言模型：
- 多头因果注意力（CausalSelfAttention）+ RoPE 旋转位置编码
- RMSNorm（替代 LayerNorm）
- SwiGLU 前馈网络（替代 GELU MLP）
- 残差连接，全部 forward / backward 均手写，无任何自动微分

命名由来：几望（waxing gibbous），月相"将满未满"，
寓意一个正在从零长成、接近圆满的模型。

架构借鉴自 DeepSeek-V3 技术报告（arXiv:2412.19437）中验证过的组件：
RMSNorm、RoPE（decoupled RoPE 的核心思想）、SwiGLU。
参数量经严格对照保持与 0.1 基线相当（0.21M），收益来自架构而非堆参数。
"""
import numpy as np


# --------------------------------------------------------------------------
# 激活函数
# --------------------------------------------------------------------------
def silu(x):
    """SiLU / Swish：x * sigmoid(x)，SwiGLU 的门控激活"""
    return x / (1.0 + np.exp(-x))


def silu_backward(x):
    s = 1.0 / (1.0 + np.exp(-x))
    return s + x * s * (1.0 - s)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


# --------------------------------------------------------------------------
# RMSNorm（DeepSeek 用，替代 LayerNorm）
# --------------------------------------------------------------------------
class RMSNorm:
    """均方根归一化：x / sqrt(mean(x^2)+eps) * gamma

    相比 LayerNorm 去掉了均值中心化和 beta 参数，
    保留特征尺度信息，参数更少。
    """
    def __init__(self, dim, eps=1e-6):
        self.gamma = np.ones(dim)
        self.eps = eps
        self.cache = None

    def forward(self, x):
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + self.eps)
        x_hat = x / rms
        self.cache = (x, rms, x_hat)
        return x_hat * self.gamma

    def backward(self, dout):
        x, rms, x_hat = self.cache
        D = x.shape[-1]
        dgamma = (dout * x_hat).sum(axis=tuple(range(x.ndim - 1)))
        dx_hat = dout * self.gamma
        dx = dx_hat / rms - x * (dx_hat * x).sum(axis=-1, keepdims=True) / (D * rms ** 3)
        return dx, {"gamma": dgamma}


# --------------------------------------------------------------------------
# 线性层
# --------------------------------------------------------------------------
class Linear:
    def __init__(self, in_dim, out_dim):
        self.W = np.random.randn(in_dim, out_dim) * 0.02
        self.b = np.zeros(out_dim)
        self.cache = None

    def forward(self, x):
        self.cache = x
        return x @ self.W + self.b

    def backward(self, dout):
        x = self.cache
        B, T, _ = x.shape
        x2 = x.reshape(-1, x.shape[-1])
        d2 = dout.reshape(-1, dout.shape[-1])
        dx = d2 @ self.W.T
        dW = x2.T @ d2
        db = d2.sum(axis=0)
        return dx.reshape(B, T, -1), {"w": dW, "b": db}


# --------------------------------------------------------------------------
# RoPE（旋转位置编码，DeepSeek 招牌组件的核心思想）
# --------------------------------------------------------------------------
def rotate_half(x):
    """把最后一维劈两半，做 (-x2, x1) 旋转"""
    d = x.shape[-1]
    x1, x2 = x[..., :d // 2], x[..., d // 2:]
    return np.concatenate([-x2, x1], axis=-1)


class RotaryEmbedding:
    """q' = q*cos(pos*θ) + R(q)*sin(pos*θ)，R 为旋转矩阵。

    位置信息乘性注入 q/k，相对位置天然编码。
    DeepSeek-V3 的 decoupled RoPE 在此基础上把位置分支解耦以兼容 MLA；
    本模型无 MLA，用标准 RoPE 吸收其核心思想。
    """
    def __init__(self, head_dim, max_seq=512, base=10000.0):
        assert head_dim % 2 == 0
        self.head_dim = head_dim
        inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2) / head_dim))
        pos = np.arange(max_seq)
        freqs = np.outer(pos, inv_freq)
        self.cos = np.tile(np.cos(freqs), 2)
        self.sin = np.tile(np.sin(freqs), 2)
        self.cache = None

    def forward(self, q, k):
        T = q.shape[2]
        cos = self.cos[:T][None, None, :, :]
        sin = self.sin[:T][None, None, :, :]
        q_ = q * cos + rotate_half(q) * sin
        k_ = k * cos + rotate_half(k) * sin
        self.cache = (cos, sin)
        return q_, k_

    def backward(self, dq, dk):
        # RoPE 是正交变换，R^T = -R，反向为 dq*cos - R(dq*sin)
        cos, sin = self.cache
        dq_out = dq * cos - rotate_half(dq * sin)
        dk_out = dk * cos - rotate_half(dk * sin)
        return dq_out, dk_out


# --------------------------------------------------------------------------
# 多头因果注意力
# --------------------------------------------------------------------------
class CausalSelfAttention:
    def __init__(self, n_embd, n_head, block_size):
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.n_embd = n_embd
        self.Wqkv = np.random.randn(n_embd, 3 * n_embd) * 0.02
        self.bqkv = np.zeros(3 * n_embd)
        self.Wo = np.random.randn(n_embd, n_embd) * 0.02
        self.bo = np.zeros(n_embd)
        self.mask = np.tril(np.ones((block_size, block_size)))
        self.rope = RotaryEmbedding(self.head_size, max_seq=block_size)
        self.cache = None

    def forward(self, x):
        B, T, C = x.shape
        nh, hs = self.n_head, self.head_size
        qkv = x @ self.Wqkv + self.bqkv
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, nh, hs).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, nh, hs).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, nh, hs).transpose(0, 2, 1, 3)
        q, k = self.rope.forward(q, k)              # RoPE 旋转
        scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hs)
        scores = np.where(self.mask[:T, :T][None, None] == 0, -1e9, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        e = np.exp(scores)
        att = e / e.sum(axis=-1, keepdims=True)
        y = att @ v
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        out = y @ self.Wo + self.bo
        self.cache = (x, q, k, v, att, y)
        return out

    def backward(self, dout):
        B, T, C = dout.shape
        nh, hs = self.n_head, self.head_size
        x, q, k, v, att, y = self.cache
        dy = dout @ self.Wo.T
        dWo = y.reshape(-1, C).T @ dout.reshape(-1, C)
        dbo = dout.reshape(-1, C).sum(axis=0)
        dy = dy.reshape(B, T, nh, hs).transpose(0, 2, 1, 3)
        datt = dy @ v.transpose(0, 1, 3, 2)
        dv = att.transpose(0, 1, 3, 2) @ dy
        dscores = att * (datt - (datt * att).sum(axis=-1, keepdims=True))
        dscores = dscores / np.sqrt(hs)
        dq = dscores @ k
        dk = dscores.transpose(0, 1, 3, 2) @ q
        dq, dk = self.rope.backward(dq, dk)          # RoPE 反向
        dq = dq.transpose(0, 2, 1, 3).reshape(B, T, C)
        dk = dk.transpose(0, 2, 1, 3).reshape(B, T, C)
        dv = dv.transpose(0, 2, 1, 3).reshape(B, T, C)
        dqkv = np.concatenate([dq, dk, dv], axis=-1)
        dx = dqkv @ self.Wqkv.T
        dWqkv = x.reshape(-1, C).T @ dqkv.reshape(-1, 3 * C)
        dbqkv = dqkv.reshape(-1, 3 * C).sum(axis=0)
        return dx, {"wqkv": dWqkv, "bqkv": dbqkv, "wo": dWo, "bo": dbo}


# --------------------------------------------------------------------------
# SwiGLU 前馈网络（DeepSeek FFN 用，替代 GELU MLP）
# --------------------------------------------------------------------------
class SwiGLU:
    """out = (silu(xW1) ⊙ (xW2)) @ W3

    门控激活，表达力强于单一 GELU。中间维度按 8n/3 缩放以对齐参数量。
    """
    def __init__(self, n_embd, hidden_dim):
        self.W1 = np.random.randn(n_embd, hidden_dim) * 0.02
        self.W2 = np.random.randn(n_embd, hidden_dim) * 0.02
        self.W3 = np.random.randn(hidden_dim, n_embd) * 0.02
        self.cache = None

    def forward(self, x):
        a = x @ self.W1      # 被门控的值
        b = x @ self.W2      # 门
        h = silu(a) * b
        self.cache = (x, a, b, h)
        return h @ self.W3

    def backward(self, dout):
        x, a, b, h = self.cache
        B, T, C = x.shape
        x2 = x.reshape(-1, C)
        dout2 = dout.reshape(-1, C)
        dW3 = h.reshape(-1, h.shape[-1]).T @ dout2
        dh = dout @ self.W3.T
        da = dh * b * silu_backward(a)
        db = dh * silu(a)
        dW1 = x2.T @ da.reshape(-1, da.shape[-1])
        dW2 = x2.T @ db.reshape(-1, db.shape[-1])
        dx = da @ self.W1.T + db @ self.W2.T
        return dx, {"fc1_w": dW1, "fc2_w": dW2, "fc3_w": dW3}


# --------------------------------------------------------------------------
# Transformer Block
# --------------------------------------------------------------------------
class Block:
    def __init__(self, n_embd, n_head, block_size):
        self.ln1 = RMSNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln2 = RMSNorm(n_embd)
        # SwiGLU 中间维度 ~8n/3，与基线 GELU MLP 参数量相当
        self.mlp = SwiGLU(n_embd, int(8 * n_embd / 3))

    def forward(self, x):
        a = self.attn.forward(self.ln1.forward(x))
        x = x + a
        m = self.mlp.forward(self.ln2.forward(x))
        return x + m

    def backward(self, dout):
        dm = dout
        dx1_res = dout
        d_ln2, g_mlp = self.mlp.backward(dm)
        dx1_mlp, g_ln2 = self.ln2.backward(d_ln2)
        dx1 = dx1_res + dx1_mlp
        da = dx1
        dx_res = dx1
        d_ln1, g_attn = self.attn.backward(da)
        dx_attn, g_ln1 = self.ln1.backward(d_ln1)
        dx = dx_res + dx_attn
        grads = {
            "ln1_g": g_ln1["gamma"],
            "attn_wqkv": g_attn["wqkv"], "attn_bqkv": g_attn["bqkv"],
            "attn_wo": g_attn["wo"], "attn_bo": g_attn["bo"],
            "ln2_g": g_ln2["gamma"],
            "fc1_w": g_mlp["fc1_w"], "fc2_w": g_mlp["fc2_w"], "fc3_w": g_mlp["fc3_w"],
        }
        return dx, grads


# --------------------------------------------------------------------------
# GPT 模型
# --------------------------------------------------------------------------
class GPT:
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size):
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.block_size = block_size
        self.wte = np.random.randn(vocab_size, n_embd) * 0.02
        # 保留绝对位置 embedding（与 RoPE 叠加，参数量与基线对齐）
        self.wpe = np.random.randn(block_size, n_embd) * 0.02
        self.blocks = [Block(n_embd, n_head, block_size) for _ in range(n_layer)]
        self.ln_f = RMSNorm(n_embd)
        self.lm_head = Linear(n_embd, vocab_size)
        self.grads = {}

    def forward(self, idx):
        self.idx = idx
        B, T = idx.shape
        x = self.wte[idx] + self.wpe[:T]
        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_f.forward(x)
        return self.lm_head.forward(x)

    def backward(self, dlogits):
        dx, g_lm = self.lm_head.backward(dlogits)
        d_lnf, g_lnf = self.ln_f.backward(dx)
        grads = {"lm_head_w": g_lm["w"], "lm_head_b": g_lm["b"], "ln_f_g": g_lnf["gamma"]}
        dx = d_lnf
        for i in range(len(self.blocks) - 1, -1, -1):
            dx, g_blk = self.blocks[i].backward(dx)
            for k, v in g_blk.items():
                grads[f"blocks_{i}_{k}"] = v
        idx = self.idx
        B, T = idx.shape
        dwte = np.zeros_like(self.wte)
        np.add.at(dwte, idx, dx)
        grads["wte"] = dwte
        grads["wpe"] = np.zeros_like(self.wpe)
        grads["wpe"][:T] += dx.sum(axis=0)
        self.grads = grads
        return grads
