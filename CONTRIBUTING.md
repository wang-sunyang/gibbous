# 贡献指南

几望（Gibbous）是一个从零手写、纯 NumPy 实现的最小 GPT。
它不是一个追求性能的模型，而是一份「我确实从零写通过一次」的证据。
**欢迎任何让这份证据更清晰、更扎实的贡献。**

---

## 我们特别欢迎

| 类型 | 例子 |
|---|---|
| **代码审阅** | 手写反向传播的正确性、边界条件、数值稳定性 |
| **文档改进** | 把「为什么这么写」讲得更透，补公式推导 |
| **可复现性** | 在不同环境跑通、修复路径/版本兼容问题 |
| **梯度检查** | 加更多参数/形状的梯度用例 |
| **对照实验** | BPE 分词、更大维度等改进方向的量化对比 |

> 由于项目定位是「从零手写」，**直接引入 PyTorch / transformers 等自动微分框架的实现不被接受**。
> 改进请保持纯 NumPy、手推梯度的内核。

---

## 本地跑起来

```bash
# 梯度检查（验证手写反向传播，约 0.5 秒）
python3 train.py --grad-only

# 从头训练（会先跑梯度检查）
python3 train.py --steps 3200 --eval-interval 400 --save-interval 800

# 从已有产物续训
python3 train.py --steps 3200 --no-grad-check --load gibbous-0.1-qian.npz \
    --lr 5e-4 --min-lr 5e-5 --warmup 0
```

依赖：仅 `numpy`（`pip install numpy`）。语料在 `data/input.txt`。

---

## 提交流程

1. Fork 仓库，从 `main` 开一个分支（如 `feat/grad-check-more-shapes`）
2. 改动尽量小、单一目的；附一句「为什么」
3. 若涉及反向传播，必须跑 `python3 train.py --grad-only` 并通过
4. 发 PR，描述清楚：改了什么、怎么验证的

---

## 路线图上的位置

当前版本 **0.1·潜（潜龙勿用）**——诚实标注「现在还不能用」。
下一步候选见 README「下一步」小节，其中 **BPE 分词**是收益最大的一步。
如果你正在做其中某一项，欢迎先开 issue 打个招呼，避免重复劳动。

---

MIT License，自由使用、修改、分发。详见 `LICENSE`。
