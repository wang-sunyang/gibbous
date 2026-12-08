# Gibbous · 几望

<p align="center">
  <img src="assets/logo-dots.svg" width="120" alt="Gibbous" />
</p>

<p align="center"><em>From the lunar phase waxing gibbous: almost full, never full.</em></p>

<p align="center"><sub><a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp; <strong>English</strong></sub></p>

> **Almost is the point.**

A minimal GPT written from scratch in pure NumPy — no PyTorch, no autograd, no `transformers`.

---

## 30-second quick start

Python 3.8+ and numpy are all you need:

```bash
pip install -r requirements.txt   # the only dependency: numpy
python3 sample.py                 # load the bundled weights, generate EN + ZH samples
python3 grad_check.py             # verify hand-derived gradients numerically
```

`sample.py` loads `gibbous-0.1-qian.npz` by default (bundled — no training required).
Chinese prompt: `python3 sample.py --start 初九`; coherence check: `python3 sample.py --eval`.
To train your own weights from scratch, see [Reproduce](#reproduce).

---

## What this is

A character-level Transformer trained on a mixed English–Chinese corpus
(Shakespeare's complete works + Zhu Xi's *Zhouyi Benyi* commentaries).
Forward and backward passes are written by hand and verified with numerical
gradient checks, then trained end-to-end to generate both English and Chinese text.

> **This is not a usable language model.**
>
> **It is evidence that I actually wrote one from scratch.**

---

## Why "Gibbous"

*Waxing gibbous* is the lunar phase just before full — more than half lit, but not quite full.
**几望 (jǐ wàng)** means "almost full"; the gap is the point.

> **Because after a full moon comes the waning.**
>
> A model that treats "full" as its goal begins to decay the moment it arrives.

Gibbous treats "almost" as a steady state, not a defect.

---

## What's hand-written

| Module | File | Content |
|---|---|---|
| Tokenizer | `tokenizer.py` | Character-level, 2081-token mixed EN/ZH vocabulary |
| Model | `model.py` | Embedding, RMSNorm, attention + RoPE, SwiGLU, residuals, loss |
| Training | `train.py` | Numerical gradient check, AdamW, cosine decay, resume |
| Memory | `memory.py` | Local notes, bigram retrieval injection (no weight updates; see PRIVACY.md) |

**No autograd.** Every gradient is derived by hand and then checked parameter-by-parameter
against central differences.

---

## Architecture

| Item | Value |
|---|---|
| `vocab_size` | 2081 (mixed EN/ZH characters) |
| `n_embd` | 64 |
| `n_head` | 4 |
| `n_layer` | 4 |
| `block_size` | 64 |
| Parameters | **0.47M** |
| Normalization | RMSNorm (after DeepSeek-V3) |
| Positional encoding | Absolute + RoPE (decoupled-RoPE idea) |
| FFN activation | SwiGLU (after DeepSeek-V3, intermediate dim 8n/3) |

> Components drawn from the DeepSeek-V3 technical report (arXiv:2412.19437),
> validated under a parameter-controlled comparison: with fewer parameters
> (0.208M vs 0.210M) val_loss was still 0.22 lower — the gain comes from the
> architecture, not from piling on parameters.

---

## Repository layout

```
gibbous/
├── assets/logo-dots.svg          # dotted gibbous logo
├── tokenizer.py                  # character-level tokenizer (v0.1 default)
├── bpe_tokenizer.py              # BPE subword tokenizer (v0.2 experiment)
├── bpe_tokenizer.json            # trained BPE vocabulary (8000 tokens, bundled)
├── model.py                      # hand-written NumPy GPT (RMSNorm/RoPE/SwiGLU/attention)
├── train.py                      # training (AdamW + cosine + resume)
├── grad_check.py                 # standalone gradient check (gate: error < 1e-3)
├── sample.py                     # generation + coherence evaluation
├── growth_curve.py               # growth-curve experiment → GROWTH.md
├── long_train.py                 # long-training experiment + checkpoints + CSV log
├── train_bpe.py                  # BPE training (6/6/192, non-default)
├── train_bpe_eval.py             # lightweight syntax evaluation hook for train_bpe.py
├── train_baihua.py               # vernacular-Chinese injection experiment
├── prompt_scaffold.py            # first-principles prompt scaffolding (usage-layer trick)
├── eval_syntax.py                # syntax evaluation (3 locked metrics, 8 seeds)
├── train_yijing_en.py            # Legge translation injection experiment
├── memory.py                     # retrieval-based memory (off by default)
├── requirements.txt              # numpy only
├── data/input.txt                # mixed EN/ZH corpus (1.72M chars)
├── data/input_en.txt             # English-only corpus (tinyshakespeare)
├── data/input_baihua.txt         # Zhu Shenghao's Midsummer Night's Dream (28k ZH chars)
├── data/input_baihua_yijing.txt  # vernacular translation of Zhu Xi's commentary (9 hexagrams)
├── data/input_en_yijing.txt      # Legge's English I Ching (236k chars)
├── gibbous-0.1-qian.npz          # default weights (0.47M, mixed EN/ZH)
├── gibbous-0.1-qian-en.npz       # English-only weights (0.21M, reference)
├── TRAINING.md                   # training logs, loss curves, samples
├── GROWTH.md                     # "baby talk" growth record
├── CONTRIBUTING.md               # contribution guide
├── RELEASE_NOTES.md              # v0.1 release notes
├── AUDIT.md                      # release-gate verification report
├── PRIVACY.md                    # privacy risk analysis for the memory module
├── LICENSE                       # MIT
├── .gitignore
├── README.md                     # this file (English)
└── README.zh-CN.md               # Chinese version
```

---

## Results

Trained for 10,000 steps (3,000 + 7,000 continuation) on the mixed corpus with
Chinese oversampled 8×. Cross-entropy fell from **7.64** to **1.68**
(vocab 2081, random init ln(2081)≈7.64). Full curves and samples: [TRAINING.md](TRAINING.md).

| Metric | Value |
|---|---:|
| Parameters | 0.47M |
| val_loss | 7.64 → **1.6842** (10,000 steps, no overfitting rebound) |
| English non-gibberish rate | **92.8%** (corpus vocabulary; gate ≥ 60%) |
| Chinese character share | **89.0%** (Chinese prompt) |

The model learned the statistical patterns of both languages:

- **English prompt** (newline) → Shakespeare-flavored English
- **Chinese prompt** (`乾` / `初九` / `易曰`) → classical commentary style

---

## Reproduce

From-scratch baseline (3,000 steps, with gradient check):

```bash
python3 train.py --steps 3000 --eval-interval 300 --save-interval 1500
```

Continue to the 10,000-step default (the 3,000-step checkpoint lives in `archive/`):

```bash
python3 long_train.py --load archive/gibbous-0.1-qian-3000step-original.npz \
    --steps 10000 --out gibbous-0.1-qian.npz
```

English-only variant:

```bash
python3 train.py --data data/input_en.txt --steps 6400 --eval-interval 400
```

Sampling:

```bash
python3 sample.py
python3 sample.py --start 初九
python3 sample.py --eval
```

Growth curve (fixed seed, sample every 500 steps → GROWTH.md):

```bash
python3 growth_curve.py
```

Long-training experiment (non-default weights):

```bash
python3 long_train.py --steps 10000
python3 sample.py --load gibbous-0.1-qian-long.npz --eval
```

Memory (local notes, no weight updates, off by default; see PRIVACY.md):

```bash
python3 memory.py add "乾坤易之门也"
python3 memory.py list
python3 sample.py --memory --start 乾坤
python3 memory.py clear
```

Prompt scaffolding v2 (first-principles three-stage + auto-evaluation; a usage-layer
trick, not real reasoning):

```bash
python3 prompt_scaffold.py
python3 prompt_scaffold.py --mode compare --start 乾
python3 prompt_scaffold.py --mode seeds --seeds 5
python3 prompt_scaffold.py --start 乾坤 --out report.md
```

I Ching translation experiment (non-default weights):

```bash
python3 train_yijing_en.py --repeat 3 --steps 2000 --out yijing_en_r3.npz
```

Syntax evaluation (3 locked metrics, 8 seeds):

```bash
python3 eval_syntax.py
python3 eval_syntax.py --load gibbous-0.1-qian.npz --tok char
```

---

## Roadmap

Version numbers follow the six lines of the Qian hexagram.

| Version | Line | Text | Meaning |
|---|---|---|---|
| **0.1** | **潜** | Hidden dragon lies dormant | **← here** |
| 0.2 | 见 | Dragon appears in the field | First usable release |
| 0.3 | 惕 | Toil all day | Engineering polish, safety alignment |
| 0.4–0.8 | *渊* | Leaping in the abyss | Internal codenames; numbers only externally |
| 0.9 | 跃 | Leaping | Threshold before a capability jump |
| 1.0 | 飞 | Flying dragon in heaven | Major release |
| — | ~~亢~~ | Overreaching dragon | **Never released** |

> **"潜" is not modesty, it is accuracy: 0.47M parameters + character-level tokenization
> means it genuinely cannot be used yet.**
>
> **The "亢" slot stays empty. The full moon is not on the roadmap.**

---

## Limitations

- **0.47M parameters, 64-dim embeddings, 4 layers** — only shallow character-level statistics.
- Output is "Shakespeare-flavored gibberish" and "commentary-style classical pastiche", not fluent language.
- Chinese requires a Chinese prompt (newline defaults to English); output is classical, not modern Chinese.
- Character-level tokenization cannot understand words.
- 64-character context cannot remember a paragraph.

---

## Next

In order; each step visibly improves generation quality:

1. Deeper layers / larger embeddings
2. **BPE subword tokenization** instead of characters ← biggest gain
3. Longer context
4. More training data
5. A GPU, to push parameters past 10M

---

## Acknowledgements

- English corpus: [tinyshakespeare](https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt)
- Chinese corpus: [Zhouyi Benyi](https://zh.wikisource.org/) (Siku Quanshu edition), by Zhu Xi, public domain
- Architecture reference: [nanoGPT](https://github.com/karpathy/nanoGPT) (no code reused; comparison only)

---

## Contributing

Want to move Gibbous forward? See [CONTRIBUTING.md](CONTRIBUTING.md).
Code review, gradient-check cases, reproducibility fixes, and the experiments listed
under "Next" are especially welcome — above all **BPE subword tokenization**.
The project is "from scratch" by design: pure NumPy, hand-derived gradients, no autodiff framework.

## License

MIT (see [LICENSE](LICENSE)) — use, modify, distribute freely.

Weight naming convention: `repo-version-linename`, e.g. `gibbous-0.1-qian.npz` (v0.1 · 潜),
so 0.1 and 0.2 weights won't collide.
