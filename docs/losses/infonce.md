[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `InfoNCE` / `SimCLR` (Multi-View NT-Xent Contrastive Baseline)

> **Evidence scope:** Included as a faithful contrastive reference baseline. We did **not** run a matched from-scratch `InfoNCE` vs. non-contrastive training tournament here; Section 3 compares our `[Tested]` zero-pair non-contrastive encoders against an external pretrained contrastive reference (`bge-large-en-v1.5`).

| Property | Value |
| :--- | :--- |
| **Family** | Contrastive (explicit in-batch repulsion on $S^{D-1}$) |
| **Provenance** | `[Paper]` for $V = 2$ (Oord et al. 2018, *InfoNCE*; Chen et al. ICML 2020, *SimCLR*) · `[Adapted]` for $V > 2$ (average-log multi-positive **SupCon** form, Khosla et al. NeurIPS 2020) |
| **Implementation** | [`losses/contrastive.py`](../../losses/contrastive.py) · `InfoNCELoss` · `build_loss("infonce")` |
| **Official Repositories** | SimCLR: [google-research/simclr](https://github.com/google-research/simclr) ([arXiv:2002.05709](https://arxiv.org/abs/2002.05709)) · SupCon ([arXiv:2004.11362](https://arxiv.org/abs/2004.11362)) · Alignment & Uniformity: [SsnL/align_uniform](https://github.com/SsnL/align_uniform) ([arXiv:2005.10242](https://arxiv.org/abs/2005.10242)) |
| **Precision & Cost** | `fp32` (AMP disabled internally) · $O(V^2 B^2 D)$ compute, $O(V^2 B^2)$ logit matrix memory |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Instance-level retrieval** and high-cardinality datasets where in-batch samples are almost always true **clean negatives** (e.g., millions of distinct entities, text bi-encoders with mined negatives, or paired multimodal retrieval via `CLIP` / `SigLIP`).
- **Avoid when:**
  - **Small class count** (e.g., 10-class image benchmarks like `ImageNette` or `Galaxy10`) — in-batch negatives repeatedly repel distinct examples of the **same** semantic class (**false-negative collisions**).
  - **Small batches without a memory bank/queue** — requires large batches (or `MoCo`-style queues) to approximate asymptotic uniformity and needs temperature `τ` tuning.

---

## 2. Exact Mathematics & Asymptotic Geometry

Given L2-normalized projected views $u_{v,b} = z_{v,b} / \max(\|z_{v,b}\|_2, 10^{-6})$ (unit length only when the original norm reaches the floor) flattened over all $N = V B$ views, for each anchor $i = (v, b)$ with positive set $P(i) = \{(v', b) : v' \neq v\}$ (`|P(i)| = V - 1`):

$$\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{N(V-1)}\sum_{i=1}^{N}\sum_{p \in P(i)}\log\frac{\exp(\langle u_i, u_p\rangle / \tau)}{\sum_{j \neq i}\exp(\langle u_i, u_j\rangle / \tau)}.$$

For one anchor write $s_j = \langle u_i,u_j\rangle/\tau$ with $\tau>0$. The [masked log-softmax](../../losses/contrastive.py) averages **after** taking logs. All positives stay in the denominator. Only the anchor itself drops out.

$$\ell_i=\log\sum_{j\ne i} e^{s_j}-\frac{1}{V-1}\sum_{p\in P(i)}s_p.$$

> **Lean** · For $V\ge2$, [`StableSSL.InfoNCE.positive_count` and `StableSSL.InfoNCE.row_eq`](../../lean/StableSSL/InfoNCE.lean) give $V-1$ positives and the row identity. [`StableSSL.InfoNCE.uniform_row`](../../lean/StableSSL/InfoNCE.lean) gives $\ell_i=\log(VB-1)$ for equal logits, including all-zero inputs. The proofs use finite real logits and omit self directly.

Averaging over multiple positives introduces a floor. If $m$ is their mean logit, convexity gives $\sum_{p\in P(i)}e^{s_p}\ge (V-1)e^m$. The denominator includes all these terms, so $\ell_i\ge\log(V-1)$ ([`StableSSL.InfoNCE.row_lower_bound`](../../lean/StableSSL/InfoNCE.lean)). Even very well separated batches need not have loss near zero when $V>2$.

For $V = 2$, this is exact SimCLR NT-Xent; for $V > 2$, averaging the log-probability across all $V - 1$ positives matches the multi-positive **SupCon** outer-average form (`arXiv:2004.11362`).

For $j\ne i$, set $w_j=e^{s_j}/\sum_{k\ne i}e^{s_k}$. The row gradient is softmax minus a uniform target over positives.

$$d\ell_i=\sum_{j\ne i}w_j\,ds_j-\frac1{V-1}\sum_{p\in P(i)}ds_p,\qquad
dw_j=w_j\left(ds_j-\sum_{k\ne i}w_k\,ds_k\right).$$

> **Lean** · [`StableSSL.InfoNCE.row_slope`, `StableSSL.InfoNCE.softmax_slope`](../../lean/StableSSL/Gradients.lean). Each $ds_j$ includes the [normalized dot-product derivative](../glossary.md#normalization-and-pair-gradients) divided by the fixed temperature. The final loss averages over anchors.

### Interpreting excess loss

For each anchor $i$, let $q_i$ put mass $1/(V-1)$ on each positive and zero on negatives. Let $w_i$ be the softmax over all non-self candidates. Subtracting the target entropy gives the mean Kullback–Leibler divergence in **nats**.

$$\mathrm{excess\_loss}=\mathcal L_{\text{InfoNCE}}-\log(V-1)
=\frac1N\sum_i D_{\mathrm{KL}}(q_i\Vert w_i),\qquad
D_{\mathrm{KL}}(q_i\Vert w_i)=\sum_{p\in P(i)}q_i(p)\log\frac{q_i(p)}{w_i(p)}.$$

> **Lean** · [`StableSSL.InfoNCE.row_excess_eq_kl`, `StableSSL.InfoNCE.excess_eq_mean_kl`](../../lean/StableSSL/InfoNCE.lean) prove the row and batch identities for finite logits, $V\ge2$ and $B>0$.

With four views a loss of $1.20$ leaves about $0.10$ nats above the floor. To see where that excess comes from, let $S_i=\sum_{p\in P(i)} w_i(p)$ be the total positive probability and $r_i(p)=w_i(p)/S_i$ the distribution within the positives. Factoring $w_i(p)=S_i r_i(p)$ splits the divergence into two means.

$$\mathrm{excess\_loss}=
\underbrace{\frac1N\sum_i -\log S_i}_{\mathrm{negative\_penalty}}+
\underbrace{\frac1N\sum_i D_{\mathrm{KL}}(q_i\Vert r_i)}_{\mathrm{positive\_imbalance}}.$$

- High **`negative_penalty`** means negatives take probability away from positives. Check for hard negatives or false-negative collisions.
- High **`positive_imbalance`** means some positives get much less weight than others. Check which augmentations the model struggles to match. With two views each anchor has one positive, so imbalance is zero and the entire loss is the negative penalty.

> **Lean** · [`StableSSL.InfoNCE.split_kl`, `StableSSL.InfoNCE.excess_split`, `StableSSL.InfoNCE.two_view_imbalance`](../../lean/StableSSL/InfoNCE.lean) prove the split per anchor, its batch average and the two-view case.

Batch size, candidate pool and temperature still matter when comparing runs. With `return_metrics=True`, the loss reports detached values. For multiple positives it computes $\log S_i$ by log-sum-exp of their log probabilities and recovers imbalance by subtraction. Float32 rounding can give tiny negative values near zero.

### Alignment & Uniformity Limit (Wang & Isola, ICML 2020)
For the population objective with one positive, unit embeddings and iid negatives independent of the positive pair, as the number of negatives $M \to \infty$, Wang & Isola ([arXiv:2005.10242](https://arxiv.org/abs/2005.10242), Theorem 1) proved that InfoNCE decomposes asymptotically into two geometric forces on $S^{D-1}$:

$$\lim_{M \to \infty}\big(\mathcal{L}_{\text{InfoNCE}} - \log M\big) = -\frac{1}{\tau}\mathbb{E}_{(u, u^+)}[\langle u, u^+\rangle] + \mathbb{E}_{u}\log\mathbb{E}_{u'}\!\big[e^{\langle u, u'\rangle / \tau}\big].$$

This published limit concerns an expected loss. The finite-batch proofs above allow multiple correlated views of each object and do not use the limit.

1. **Alignment:** pulling positive views $u, u^+$ together on the unit sphere (zero per-sample radial gradient above the normalization floor).
2. **Uniformity:** spreading embeddings uniformly on $S^{D-1}$ under the Gaussian potential $e^{\langle u, u'\rangle / \tau} = e^{1/\tau} e^{-\|u - u'\|^2 / (2\tau)}$ with effective bandwidth $t = 1/(2\tau)$ *(Wang & Isola's standalone uniformity surrogate $\log\mathbb{E}[e^{-2\|u - u'\|^2}]$ sets $t = 2$, directly paralleling our deterministic [`Angular Log-MMD`](angular-log-mmd.md) loss at $t = 2/3$)*.

### Key Trade-Offs vs. Non-Contrastive Anti-Collapse Losses
- **Temperature `τ` controls hardness & uniformity:** Small `τ` (`0.05–0.1`) focuses strongly on hard negatives (good for fine-grained instance discrimination, harsher on false negatives); large `τ` softens repulsion.
- **False-negative & idealized simplex boundary:** When batch size $B \le D + 1$, pushing every negative pair apart makes a regular simplex ($\langle u_i, u_j\rangle = -1/(B-1)$) the idealized optimum, amplifying false-negative repulsion when class count is small.
- **Projector head dichotomy:** In image contrastive SSL (`SimCLR`, `MoCo v2/v3`), a discarded 2–3-layer MLP projector is crucial (`~+10 pp` ImageNet gain in Chen et al. 2020, `[Paper result]`) to insulate the backbone from over-invariance; in text bi-encoders (`BGE`, `E5`, `SimCSE`), InfoNCE is commonly applied directly on L2-normalized backbone outputs.

---

## 3. Empirical Reference Point (External Pretrained Contrastive `bge-large` vs. Non-Contrastive JEPA)

> **Scope note:** We did **not** run a matched from-scratch `InfoNCE` vs. non-contrastive training tournament here. The numbers below compare our zero-pair-trained non-contrastive encoders (`110M` `BERT-base`, trained on unpaired views; downstream linear alignment / decoding probes use paired calibration data) against an external pretrained contrastive reference (`bge-large-en-v1.5`, `335M`, trained on large paired text corpora):

| Evaluation Axis | External Contrastive (`bge-large`) | Non-Contrastive JEPA (`MMSE-LW` / `CC-PR`) | Practical Takeaway |
| :--- | :---: | :---: | :--- |
| **Instance-level / multi-style retrieval (R@10)** | `56.20%` | `53.45%` (`MMSE-LW LN`) · **`56.38%`** (`CC-PR BN`) | Both paradigms reach ~`56%` here; `CC-PR BN` matches `bge-large` while `MMSE-LW LN` trails by `-2.75 pp`. |
| **Canonical cross-style retrieval (R@10)** | `38.35%` | **`39.36%`** (`MMSE-LW LN`) · **`39.99%`** (`Log-Det SNR BN`) | Non-contrastive multi-view SSL matches or edges a `3×` larger generic contrastive encoder on canonical factor invariance. |
| **Intrinsic counterfactual & structure F1** | `46.0%` CF · `52.7%` Struct F1 | **`99.9–100%`** CF · **`89–91%`** Struct F1 | Domain-matched view invariance aligns semantic axes much more cleanly than generic contrastive corpora. |
| **Soft-prefix generative decoding (`Qwen3-4B-Base`)** | `37.24%` F1 · **`30.53%`** CF | **`44.64%`** F1 · `26.67%` CF (`CC-PR LN`) | `CC-PR LN` led unseen-style F1 (`+7.39 pp`) while `bge-large` retained higher strict CF (`+3.87 pp`). |

---

## 4. Known Failure Modes & Limitations

1. **False-negative collisions:** Repels same-class examples when class cardinality is small relative to batch size $B$.
2. **Temperature & batch-size dependence:** Requires tuning `τ` and large global batches (or momentum queues + DDP `all_gather`).
3. **Quadratic logit matrix $O(V^2 B^2)$:** Memory grows quadratically with $V \cdot B$.

---

## 5. Quick Usage

```python
import torch
from losses import InfoNCELoss

views = torch.randn(4, 256, 256, requires_grad=True)  # (V, B, D)
criterion = InfoNCELoss(temperature=0.1)
loss, metrics = criterion(views, return_metrics=True)
print(metrics["excess_loss"])  # loss minus log(3) for four views
print(metrics["negative_penalty"], metrics["positive_imbalance"])
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Run the entire forward pass — including all metrics — in **`fp32`** with AMP disabled internally (`bf16` softmax over `logits / tau` loses precision at small `tau`).
  - After setting `logits.masked_fill(self_mask, float("-inf"))`, **never** compute `-(log_softmax(logits) * pos_mask.float())` — multiplying `-inf` on the diagonal by `0.0` produces **`NaN`**. Always index positives directly: `loss = -log_probs[pos_mask].mean()`.
  - Note `V = 2` is exact SimCLR NT-Xent; `V > 2` is the multi-positive average-log SupCon form (`arXiv:2004.11362`).
- **Minimal regression check:** Verify `InfoNCELoss` matches an explicit loop log-sum-exp calculation for two and multiple views to `< 1e-5`, returns `fp32` metrics even under `bf16` autocast, and produces finite gradients.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `pos_cos_mean`, `excess_loss`, `negative_penalty`, `positive_imbalance`.
  - *External diagnostics to compute in trainer:* negative cosine mean/max, temperature `τ`, and downstream accuracy across both instance-level and coarse-class tasks.
- **Conditional symptom → action triage:**
  - High false-negative collision rate (small class count relative to `B`) → switch to a non-contrastive loss (`MMSELWLoss`, `CCPRLoss`, `SIGRegLoss`, or `SharedGaussianizationLoss`).
  - Memory OOM from `O((V*B)^2)` logit matrix → reduce `V*B` or switch to an `O(B*D)` non-contrastive loss.

</details>
