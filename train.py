"""几望 Gibbous —— 训练脚本。

流程：
1. 读入语料 + 构建字符级 tokenizer
2. 梯度检查（数值梯度 vs 手写解析梯度，验证反向传播正确性）
3. 训练（AdamW + cosine 学习率衰减）
4. 定期存档 + 定期生成样本
5. 训练结束生成文本样本
"""
import argparse
import os
import time

import numpy as np

from model import GPT, softmax
from tokenizer import CharTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
# 兼容两种语料位置：data/input.txt（仓库布局）与根目录 input.txt（压缩包扁平布局）
DATA_PATH = os.path.join(HERE, "data", "input.txt")
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(HERE, "input.txt")


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def get_batch(data, block_size, batch_size):
    ix = np.random.randint(0, len(data) - block_size, size=(batch_size,))
    x = np.stack([data[i:i + block_size] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + block_size + 1] for i in ix]).astype(np.int64)
    return x, y


# --------------------------------------------------------------------------
# 损失
# --------------------------------------------------------------------------
def loss_fn(logits, targets):
    B, T, V = logits.shape
    logits_flat = logits.reshape(-1, V)
    probs = softmax(logits_flat, axis=-1)
    tflat = targets.reshape(-1)
    n = B * T
    loss = -np.log(probs[np.arange(n), tflat] + 1e-9).mean()
    dlogits = probs.copy()
    dlogits[np.arange(n), tflat] -= 1.0
    dlogits /= n
    return loss, dlogits.reshape(B, T, V)


# --------------------------------------------------------------------------
# 参数收集（扁平 dict，key 与 model.grads 一致）
# --------------------------------------------------------------------------
def collect_params(model):
    p = {
        "wte": model.wte, "wpe": model.wpe,
        "ln_f_g": model.ln_f.gamma,
        "lm_head_w": model.lm_head.W, "lm_head_b": model.lm_head.b,
    }
    for i, blk in enumerate(model.blocks):
        p[f"blocks_{i}_ln1_g"] = blk.ln1.gamma
        p[f"blocks_{i}_attn_wqkv"] = blk.attn.Wqkv
        p[f"blocks_{i}_attn_bqkv"] = blk.attn.bqkv
        p[f"blocks_{i}_attn_wo"] = blk.attn.Wo
        p[f"blocks_{i}_attn_bo"] = blk.attn.bo
        p[f"blocks_{i}_ln2_g"] = blk.ln2.gamma
        p[f"blocks_{i}_fc1_w"] = blk.mlp.W1
        p[f"blocks_{i}_fc2_w"] = blk.mlp.W2
        p[f"blocks_{i}_fc3_w"] = blk.mlp.W3
    return p


def load_params(model, path):
    d = np.load(path)
    params = collect_params(model)
    for k in params:
        params[k][...] = d[k]


# --------------------------------------------------------------------------
# 梯度检查
# --------------------------------------------------------------------------
def grad_check(model, x, y, eps=1e-4):
    logits = model.forward(x)
    _, dlogits = loss_fn(logits, y)
    model.backward(dlogits)
    params = collect_params(model)

    max_rel = 0.0
    worst = None
    for name, param in params.items():
        g_analytic = model.grads[name]
        g_numeric = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            old = param[idx]
            param[idx] = old + eps
            lp = loss_fn(model.forward(x), y)[0]
            param[idx] = old - eps
            lm = loss_fn(model.forward(x), y)[0]
            param[idx] = old
            g_numeric[idx] = (lp - lm) / (2 * eps)
            it.iternext()
        denom = np.abs(g_analytic) + np.abs(g_numeric) + 1e-9
        rel = np.abs(g_analytic - g_numeric) / denom
        if rel.max() > max_rel:
            max_rel = rel.max()
            worst = name
    return max_rel, worst


# --------------------------------------------------------------------------
# AdamW
# --------------------------------------------------------------------------
class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        for k, p in self.params.items():
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g ** 2)
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            p -= lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.wd * p)


# --------------------------------------------------------------------------
# 学习率衰减（cosine）
# --------------------------------------------------------------------------
def get_lr(it, lr, min_lr, warmup_iters, lr_decay_iters):
    if it < warmup_iters:
        return lr * (it + 1) / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + np.cos(np.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


# --------------------------------------------------------------------------
# 生成
# --------------------------------------------------------------------------
def generate(model, tokenizer, start_ids, max_new_tokens, temperature=1.0, top_k=None):
    idx = np.array([start_ids], dtype=np.int64)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        logits = model.forward(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-6)
        if top_k is not None:
            thresh = np.sort(logits[0])[-top_k]
            logits[0][logits[0] < thresh] = -1e9
        probs = softmax(logits[0])
        probs = probs / probs.sum()
        next_id = np.random.choice(model.vocab_size, p=probs)
        idx = np.concatenate([idx, np.array([[next_id]])], axis=1)
    return idx[0].tolist()


# --------------------------------------------------------------------------
# 评估
# --------------------------------------------------------------------------
def estimate_loss(model, data, block_size, batch_size, n_batches=8):
    total = 0.0
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, batch_size)
        logits = model.forward(x)
        loss, _ = loss_fn(logits, y)
        total += loss
    return total / n_batches


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grad-only", action="store_true", help="只跑梯度检查")
    ap.add_argument("--no-grad-check", action="store_true", help="跳过梯度检查")
    ap.add_argument("--steps", type=int, default=5000, help="训练步数")
    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--save-interval", type=int, default=1000, help="每 N 步存档一次")
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "gibbous-0.1-qian.npz"))
    ap.add_argument("--load", type=str, default=None, help="从 npz 恢复参数继续训练")
    ap.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    ap.add_argument("--min-lr", type=float, default=1e-4, help="最小学习率")
    ap.add_argument("--warmup", type=int, default=100, help="warmup 步数")
    ap.add_argument("--data", type=str, default=None, help="语料路径（默认 data/input.txt）")
    args = ap.parse_args()

    # 读数据
    data_path = args.data if args.data else DATA_PATH
    text = open(data_path, encoding="utf-8").read()
    tok = CharTokenizer(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"[数据] 字符数={len(data)} 词表={tok.vocab_size} train={len(train_data)} val={len(val_data)}")

    # ---- 梯度检查（小模型） ----
    if not args.no_grad_check:
        print("[梯度检查] 用小模型验证手写反向传播 ...")
        np.random.seed(0)
        tiny = GPT(vocab_size=tok.vocab_size, n_embd=8, n_head=2, n_layer=1, block_size=8)
        tx = np.random.randint(0, tok.vocab_size, size=(2, 5))
        ty = np.random.randint(0, tok.vocab_size, size=(2, 5))
        t0 = time.time()
        max_rel, worst = grad_check(tiny, tx, ty)
        print(f"[梯度检查] 最大相对误差={max_rel:.3e} (参数={worst}) 耗时={time.time()-t0:.1f}s")
        assert max_rel < 1e-3, "梯度检查未通过！反向传播有误。"
        print("[梯度检查] ✅ 通过，反向传播正确")

    if args.grad_only:
        return

    # ---- 正式训练 ----
    cfg = dict(vocab_size=tok.vocab_size, n_embd=64, n_head=4, n_layer=4, block_size=64)
    model = GPT(**cfg)
    if args.load and os.path.exists(args.load):
        load_params(model, args.load)
        print(f"[加载] 已从 {args.load} 恢复参数")
    params = collect_params(model)
    n_params = sum(p.size for p in params.values())
    print(f"[模型] 参数量={n_params/1e6:.2f}M")

    lr, min_lr = args.lr, args.min_lr
    warmup_iters, lr_decay_iters = args.warmup, args.steps
    optimizer = AdamW(params, lr=lr, weight_decay=0.01)
    batch_size = 16

    print(f"[训练] 开始（共 {args.steps} 步）...")
    start_tok = tok.encode("\n")
    for step in range(1, args.steps + 1):
        cur_lr = get_lr(step - 1, lr, min_lr, warmup_iters, lr_decay_iters)
        x, y = get_batch(train_data, cfg["block_size"], batch_size)
        logits = model.forward(x)
        loss, dlogits = loss_fn(logits, y)
        model.backward(dlogits)
        optimizer.step(model.grads, lr=cur_lr)

        if step % args.eval_interval == 0 or step == 1:
            val_loss = estimate_loss(model, val_data, cfg["block_size"], batch_size)
            print(f"step {step:5d} | train_loss {loss:.4f} | val_loss {val_loss:.4f} | lr {cur_lr:.2e}")

        if step % args.save_interval == 0:
            np.savez(args.out, **collect_params(model))
            print(f"  [存档] step {step} 已保存到 {args.out}")

    # ---- 生成样本 ----
    np.savez(args.out, **collect_params(model))
    print("\n[生成] 训练后采样：")
    for temp in [0.7, 1.0]:
        ids = generate(model, tok, start_tok, 400, temperature=temp, top_k=None)
        print(f"\n--- temperature={temp} ---")
        print(tok.decode(ids))

    print(f"\n[完成] 参数已保存到 {args.out}")


if __name__ == "__main__":
    main()
