"""训练中轻量三指标评测（与 eval_syntax.py 锁死协议完全一致）。

锁死配置：seed=0..7, temp=0.3, prompt='\\n', 100 token。
额外返回 val_loss（8 batch 口径，与训练日志一致）。
"""
import numpy as np

from train import estimate_loss, generate
from eval_syntax import LOCKED_SEEDS, LOCKED_TEMP, LOCKED_N_TOKENS, LOCKED_PROMPT, evaluate


def quick_eval(model, tok, val_data=None):
    """返回 dict: clause_mean, the_ratio, seeds, tokens, val_loss。"""
    clauses, thes, nwords = [], [], []
    for s in LOCKED_SEEDS:
        rng = np.random.get_state()
        np.random.seed(s)
        ids = generate(model, tok, tok.encode(LOCKED_PROMPT), LOCKED_N_TOKENS, LOCKED_TEMP)
        text = tok.decode(ids)
        np.random.set_state(rng)
        c, t, n, _ = evaluate(text)
        clauses.append(c)
        thes.append(t)
        nwords.append(n)
    result = {
        "clause": float(np.mean(clauses)),
        "the": float(np.mean(thes)),
        "seeds": len(LOCKED_SEEDS),
        "tokens": sum(nwords),
    }
    if val_data is not None:
        result["val"] = float(estimate_loss(model, val_data, 128, 16, n_batches=8))
    else:
        result["val"] = float("nan")
    return result
