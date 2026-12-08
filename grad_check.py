"""几望 · 独立梯度检查脚本（发版规范第 2 条）。

用小模型对全部参数做中心差分，核对解析梯度与数值梯度，
最大相对误差须 < 1e-3。

用法：
    python3.11 grad_check.py
"""
import numpy as np

from model import GPT
from tokenizer import CharTokenizer
from train import DATA_PATH, loss_fn, collect_params


def grad_check(model, x, y, eps=1e-4):
    logits = model.forward(x)
    _, dlogits = loss_fn(logits, y)
    model.backward(dlogits)
    params = collect_params(model)
    max_rel, worst = 0.0, None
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
        rel = np.abs(g_analytic - g_numeric) / (
            np.abs(g_analytic) + np.abs(g_numeric) + 1e-9)
        if rel.max() > max_rel:
            max_rel, worst = rel.max(), name
    return max_rel, worst


def main():
    text = open(DATA_PATH, encoding="utf-8").read()
    tok = CharTokenizer(text)
    np.random.seed(0)
    tiny = GPT(vocab_size=tok.vocab_size, n_embd=8, n_head=2, n_layer=1, block_size=8)
    tx = np.random.randint(0, tok.vocab_size, size=(2, 5))
    ty = np.random.randint(0, tok.vocab_size, size=(2, 5))
    max_rel, worst = grad_check(tiny, tx, ty)
    print(f"最大相对误差 = {max_rel:.6e}  (最差参数 = {worst})")
    print(f"门槛 < 1e-3  →  {'✅ 通过' if max_rel < 1e-3 else '❌ 未通过'}")
    if max_rel >= 1e-3:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
