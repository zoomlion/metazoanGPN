# Causally Factorized Dual-Tower PhyloAxial (`v8`–`v8.3`): Theory & Empirical Anatomy

This document records the first-principles probabilistic derivation, causal theorems,
and empirical ablation history motivating `DualTowerPhyloAxial`
([dual_phylo_axial.py](../src/metazoangpn/models/dual_phylo_axial.py)).

---

## 1. The Homology-Mismatch Artifact in Early-Fusion MSA Transformers

Standard MSA language models (`GPN-Star` and early-fusion `PhyloAxial v7`) fuse the
target species sequence $S = x_{1:L}^{(\text{tgt})}$ with outgroup sequences
$E = X_{1:L}^{(-\text{clade})}$ at Layer 0 and run full-length horizontal
`RowAttention` across all layers.

During wild-type MLM training, functional motifs conserved across outgroups almost
always match the target species at unmasked positions. Consequently, any single-base
disagreement $x_i^{(\text{tgt})} \neq E_i$ at a conserved column $i$ acts as an
overwhelming Bayesian cue for **alignment shift or pseudogenization**. Early-fusion
`RowAttention` propagates this single-site mismatch horizontally from column $i$ to
every other conserved column $j \neq i$.

### Empirical proof on the Human *TH* Promoter (`chr11:2,171,763–2,171,890`)
Under `K = 15` independent column-wise base permutations (`BASE_PERM`, which preserves
100% of outgroup conservation blocks while scrambling all DNA letters into gibberish):
- **Official `GPN-Star-V100-25M` (early-fusion)**: mutating a single base in gibberish
  `CRE` causes `100%` monotonic confidence collapse (`mean dConf = −1.31`), producing
  a `91%` homology floor on `CRE_self` (`Z = +0.84σ`).
- **`PhyloAxial v7` (early-fusion, 4-track)**: stronger true DNA syntax (`TATA↔ATG`
  `Z = +12.8σ`, 6/6 motifs beat `15/15` seeds), but still exhibits `100%` monotonic
  confidence collapse on `BASE_PERM` (`mean dConf = −0.97`, `73%` floor on `CRE_self`).

For a spurious mismatch signal to propagate from mutated site $i$ to masked query site
$j \neq i$, **two steps must occur in sequence**:
1. Compute a site-level mismatch $M_i = f(x_i^{(\text{tgt})}, E_i)$ at column $i$;
2. Transport $M_i$ horizontally to column $j$ via post-fusion `RowAttention` (or an
   un-clamped flanking agreement feature sensitive to 1-bp changes).

---

## 2. Exact Bayesian Factorization & Why Naive Additive Fusion (`v8`) Double-Counts

At masked query position $j$, the true posterior log-probability of nucleotide
$y \in \{\text{A,C,G,T}\}$ given target flanking DNA $S_{-j}$ and outgroup MSA $E$
satisfies **exact Bayes' theorem**:

$$\log P(y \mid S_{-j}, E)
  = \underbrace{\log P(y \mid E)}_{\text{Tower 2 (Evolution)}}
  + \underbrace{\log P(y \mid S_{-j})}_{\text{Tower 1 (Cis-Syntax)}}
  - \log P(y)
  + \underbrace{\log \frac{P(S_{-j}, E \mid y)}{P(S_{-j} \mid y)\, P(E \mid y)}}_{\Delta_{\text{dep}}(y;\, S_{-j}, E)}$$

### Why `v8` Additive Fusion (`α_seq(h_evo) · logits_seq + logits_evo`) Degraded `COSMIC`
Additive logit fusion (Product of Experts) implicitly assumes conditional independence
($\Delta_{\text{dep}} \equiv 0$). In real genomes, $S_{-j}$ and $E$ descend from a
common ancestor and share strongly collinear constraints:
- **Stop codons & canonical splice sites (`GT/AG`)**: both Tower 1 (reading target
  codon partners `j+1=A, j+2=A`) and Tower 2 (reading orthologous outgroup codons)
  independently penalize `T` (`TAA` stop). Summing their logits double-penalizes
  passenger stop-gain/splice negatives (`−4.8 + 0.45 × −3.9`), pushing 422 passenger
  coding negatives above the 183 recurrent missense hotspots in `COSMIC`.
- **Empirical confirmation on `v8` (Amniota50 4-track, 20k, zero retraining)**:
  - `Tower 2 ONLY` (`logits_evo`, zero `target_ids`) achieved `COSMIC = 0.3844`
    (`0.4159` with 5-mer CAL) — already matching/beating `v7` (`0.3825` / `0.4168`);
  - Adding `0.45 · logits_seq` crashed `COSMIC` by `−5.02 pp` (`0.3844 → 0.3342`);
  - Discounting correlated evidence (`evo + 0.10..0.25 · seq` + 5-mer CAL) immediately
    recovered `COSMIC = 0.4204`, `OMIM = 0.7191`, `UKB_cod = 0.2518`, `MEAN = 0.4907`
    (`AUROC = 0.7929`), confirming that the fault lay strictly in **linear additive
    double-counting**, not in the decoupled towers.

---

## 3. `v8.1`: Pointwise Bilinear Fusion + Dead-Zoned Orthology Fidelity

To learn the exact Bayesian conditional-dependence correction $\Delta_{\text{dep}}$
end-to-end (with **zero** post-hoc weight tuning) while **mathematically blocking
off-diagonal mismatch propagation**, `PhyloAxial v8.1` separates horizontal attention
from cross-tower interaction:

### 3.1 Strictly Decoupled Horizontal Trunks
1. **Tower 1 (`h_seq`, `8L × 384`)**: runs ungapped Multi-Scale RoPE `RowAttention`
   on `(target_ids, target_stats, rate_ctx_9)` where `rate_ctx_9 = [rate_post(K), log_l_tree(1)]`
   is strictly **base-agnostic** (invariant to outgroup A/C/G/T base identity).
2. **Tower 2 (`h_evo`, `2L × 256` CladeRow + `6L × 384` EvoAxial)**: runs outgroup
   `RowAttention` and `PurePhyloCrossAttention` strictly on `(source_ids, phylo_pack, clade_dist)`
   with **zero** `target_ids` input:
   $$\frac{\partial h_{\text{evo}}(j)}{\partial x_i^{(\text{tgt})}} \equiv \mathbf{0} \qquad \forall\, i, j.$$

### 3.2 Evolution-Normalized, Dead-Zoned Orthology Fidelity (`g_hom`)
Empirical error stratification revealed that `v8`'s remaining gap on non-coding
`OMIM low_flank` (`−7.94 pp`) and `UKB_nc` (`−1.65 pp`) came from **human-diverged or
misaligned loci** (where outgroups are conserved but the target lineage has lost or
shifted the element across many flanking bases).

Define the evolution-normalized leave-one-out orthology fidelity ratio using outgroup
Felsenstein posteriors $p_k(b) = P_{\text{fels}}(b \mid E_k)$:
$$r_{\text{win}}(j) = \frac{\sum_{k \neq j} p_k\!\bigl(x_k^{(\text{tgt})}\bigr)}{\sum_{k \neq j} \sum_{b=1}^{4} p_k(b)^2},
  \qquad
  r_{\text{flk}}(j) = \frac{\sum_{k \in \mathcal{N}_{16}(j)} p_k\!\bigl(x_k^{(\text{tgt})}\bigr)}{\sum_{k \in \mathcal{N}_{16}(j)} \sum_{b=1}^{4} p_k(b)^2}.$$

**Property 1 (Tree- and conservation-level invariance):** Whenever the target sequence
was generated under the outgroup phylogenetic process $p_k$,
$$\mathbb{E}\!\left[p_k\!\bigl(x_k^{(\text{tgt})}\bigr)\right] = \sum_{b=1}^{4} p_k(b)^2 \implies \mathbb{E}[r_{\text{win}}] = \mathbb{E}[r_{\text{flk}}] = 1.0$$
identically across conserved exons, promoters, and neutral introns (verified on human
benchmarks: `TH` promoter `r_win = 1.000, r_flk = 1.017`; `COSMIC` positives median
`1.028`, q10 `0.996`; `OMIM` positives q10 `0.987`; `UKB_nc` misaligned negatives q10
drops to `0.720 / 0.000`).

**Property 2 (Dead-zone zero single-mutation derivative):** Passing the ratios through
top-clamped dead-zone ramps:
$$g_{\text{win}} = \operatorname{clip}\!\left(\frac{r_{\text{win}} - 0.50}{0.42},\, 0,\, 1\right),
  \qquad
  g_{\text{flk}} = \operatorname{clip}\!\left(\frac{r_{\text{flk}} - 0.40}{0.50},\, 0,\, 1\right)$$
guarantees $g_{\text{hom}} = (1.0, 1.0)$ with **exact zero single-mutation derivative**
($\Delta g_{\text{hom}} \equiv 0.0$) on every intact conserved element (where a 1-bp
mutation shifts $r_{\text{win}}$ by $\approx -0.01$ and $r_{\text{flk}}$ by
$\approx -0.03$, staying strictly above the `0.92 / 0.90` saturation ceilings), while
cleanly firing on multi-base lineage loss or misalignment ($r < 0.90$).

### 3.3 Pointwise Bilinear SwiGLU Fusion Theorem (No Post-Fusion `RowAttention`)
At each column $j$ independently (with **zero** cross-column attention afterwards):
$$h_{\text{fused}}(j) = \operatorname{LN}\!\Bigl(h_{\text{evo}}(j) + \operatorname{SwiGLU}\!\bigl([h_{\text{seq}}(j),\; h_{\text{evo}}(j),\; h_{\text{seq}}(j) \odot h_{\text{evo}}(j),\; g_{\text{hom}}(j)]\bigr)\Bigr)$$
$$\text{logits}_{\text{MSA}}(j) = W_{\text{fused}}\, h_{\text{fused}}(j) + \operatorname{softplus}\!\bigl(w_\beta^\top h_{\text{fused}}(j) + b_\beta\bigr)\cdot m_{\text{obs}}(j)\cdot z_{\text{fels}}(j).$$

- **Eliminates double-counting**: `SwiGLU([h_seq(j), h_evo(j), h_seq(j) ⊙ h_evo(j)])`
  directly models $\Delta_{\text{dep}}(y; h_{\text{seq}}(j), h_{\text{evo}}(j))$ at column $j$
  (de-duplicating overlapping stop/splice/neutral cues and modeling cross-species codon
  epistasis via the bilinear product).
- **Eliminates `N=1` scale clash**: `msa_drop` (`N=1`) and `tower2_drop` route directly
  to the standalone readout `head_seq(h_seq(j))`, decoupled from `logits_MSA(j)`.
- **Preserves zero off-diagonal mismatch propagation**: because `h_seq` never observes
  outgroup base identities, `h_evo` never observes `target_ids`, `g_hom` is identically
  constant in its dead-zone under 1-bp perturbations, and no `RowAttention` occurs after
  fusion, mutating $x_i^{(\text{tgt})}$ ($i \neq j$) can influence $\text{logits}_{\text{MSA}}(j)$
  **only** through genuine target cis-DNA syntax $h_{\text{seq}}(i) \to h_{\text{seq}}(j)$.

---

## 4. Controlled 20k Head-to-Head Summary (`Amniota50` 4-Track, `eff_b = 256`)

| Architecture | 5-BM MEAN (`Neu7` / `CAL`) | `ClinVar` (CAL) | `COSMIC` (CAL) | `UKB_cod` (CAL) | `OMIM` (CAL) | `UKB_nc` (CAL) | Pure `N=1` (`a=1.0`) | *TH* `dConf_perm` | *TH* `CRE` Z-score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v7` (Early-Fusion, 34.3M)** | **0.4845 / 0.4964** | 0.8975 | **0.4168** | 0.2511 | **0.7177** | **0.1990** | 0.1745 | `−0.97 (100%↓)` | `+3.3σ` (27% syn) |
| **`v8` (Additive Dual, 33.5M)** | 0.4653 / 0.4748 | 0.8972 | 0.3558 | **0.2537** | 0.6944 | 0.1728 | 0.1849 | **`−0.05 (50.6%↓)`** | **`+15.3σ` (72% syn)** |
| *`v8` diagnostic (`evo+0.25·seq`)* | *0.4782 / 0.4907* | *0.8945* | *0.4057 (c=0.1: 0.4204)* | *0.2518* | *0.7191* | *0.1825* | *0.1849* | *−0.05* | *+15.3σ* |
| **`v8.1` (Bilinear + `g_hom`, 34.9M)** | 0.4729 / 0.4874 | **0.9067** (`w=0.5`: **0.9080**) | 0.3851 (`w=0.75`: 0.3912) | 0.2479 (`w=0.75`: 0.2519) | **0.7177** (`ZH`: **0.7216**) | 0.1793 | 0.1852 | `−0.55 (78.6%↓)` (`T1`: `+0.11, 51.2%↓`) | `+5.2σ` (48% syn; `CRE↔ATG +13.3σ`) |
| **`v8.2` (EvoMain + `g_trim` FiLM + $\sqrt{H}$, 35.1M, 20k)** | 0.4688 / 0.4853 | 0.8929 (`w=0.5`: 0.8960) | **0.4109** | 0.2480 | 0.6993 | 0.1756 | 0.1776 | `−0.001` | `+7.2σ` (47% syn) |
| **`v8.2` (EvoMain + `g_trim` FiLM + $\sqrt{H}$, 35.1M, 40k)** | 0.4750 / 0.4900 | 0.8961 (`w=0.5`: 0.8994) | **0.4095** | **0.2534** | 0.7126 (`w=0.5`) | 0.1788 | **0.1859** | **`−0.001`** (`T1`: `−0.085, 57.7%↓`) | **`+12.8σ`** (`64%` syn; `T1 G₁↔C₆=4.46`, `CRE↔TATA +11.0σ`) |

---

## 5. Post-Experiment Forensic Findings from `v8.1` (Two Fundamental Laws)

Head-to-head `20k` 4-track evaluation of `v8.1` (`VAL@20000 = 0.1668`, closing **77%** of the `v8 → v7` MLM gap) revealed **two deep, experimentally verified laws** of phylogenetic DNA language models:

### 5.1 The Bayesian Identifiability Trade-off (Why `UKB_nc` Dropped `−1.97 pp` Under Dead-Zoned Separation)

Inspecting the Top-200 `UKB_nc` false positives where `v8.1` overshot `v7` (40 new FPs, e.g., `chr5:95769762` `llr7=−4.54 → llr81=−9.68`; `chr10:50029819` `−4.70 → −7.47`; `chr8:37668581` `−2.20 → −5.86`; `chr10:69596259` `+4.26 → +5.80`) showed:
- Across all 40 new `UKB_nc` FPs, human agreement with outgroup consensus in `±3..8 bp` is only **`0.826–0.869`** (`5–8` local substitutions in `±16 bp`, often at `−2 bp / +2 bp` of `≥80%`-conserved outgroup columns), versus **`0.958–0.982`** on True Positives.
- **Fundamental Identifiability Theorem**: Let $Z_{\text{active}} \in \{0,1\}$ denote whether an evolutionarily conserved locus remains under purifying selection on the human lineage. On real human genomes (`UKB_nc`, `OMIM`, `COSMIC`), computing the Bayes posterior $P(Z_{\text{active}} = 1 \mid X_{-j}, S)$ **requires** detecting local human-vs-outgroup mismatches at `±1..8 bp` (`v7` early-fusion does this natively). However, in a synthetic `BASE_PERM` mutagenesis experiment (mutating a single human base $x_i$ while freezing all 99 outgroups), **any** Bayes-optimal detector of $P(Z_{\text{active}} = 1 \mid X_{-j}, S)$ must interpret the artificial mismatch at $i = j \pm 2$ as evidence of lineage turnover and lower confidence at site $j$ (`dConf_perm < 0`).
- Consequently, **no single output head** can simultaneously be maximally sensitive to local 2–5 bp lineage turnover (needed for `UKB_nc = 0.199`) and strictly invariant to 1-bp human-vs-outgroup mismatches (`dConf_perm = 0`).

### 5.2 Hidden-State Bilinear Leakage vs. 4-Base Logit Bottleneck

On *TH* Promoter `BASE_PERM`:
- `g_hom` dead-zone behaved strictly as designed (`|g_hom(mut) − g_hom(wt)| = 0.000000`), and long-range `CRE → TATA` had `dConf_perm = +0.000 (47.2%↓)` with record long-range syntax (`CRE↔ATG Z=+13.30σ`, `TATA↔ATG Z=+11.90σ`).
- However, short-range `CRE → CRE` still exhibited partial mismatch-panic (`dConf_perm = −0.554, 78.6%↓`) and diluted the CREB homodimer mirror (`G₁↔C₆`: `0.69` vs `v8`'s `2.25`).
- Direct ablation proved two exact causes: (1) `v8.1` **Tower 1 (`head_seq`) alone** actually learned an **even stronger** CREB homodimer palindrome (`G₁↔C₆ = 3.80`, `A₂↔T₅ = 3.44`, `mirror_ratio = 1.34×`, `BASE_PERM dConf = +0.112, 51.2%↓`), whereas (2) `hs_p ⊙ he_n` in 384-dim hidden space reconstructed local neighbor-identity matching $\mathbb{I}[x_{j\pm 1} = S_{j\pm 1}]$ and drove `fels_beta_proj(h_fused)` down (`−0.0708, 82.1%↓`) on `BASE_PERM`.

### 5.3 Architectural Takeaway
- **VEP Head (Early-Fusion / Deep 12L Evolutionary Capacity)** should NOT be artificially blindfolded against local human-vs-outgroup lineage turnover (`v7` achieves `0.4964` CAL / `0.7931` AUROC at `20k` steps; `v8.1`'s `ClinVar = 0.9080` and `OMIM = 0.7216` further show that rich sequence syntax + orthology calibration adds real VEP signal when evolutionary capacity is not starved to 6 layers).
- **Syntax / Epistasis Head (`Tower 1 head_seq` conditioned on base-agnostic `rate_ctx_9`)** cleanly solves the identifiability conflict by construction: it achieves `N=1 = 0.1852`, `dConf_perm ≈ 0 (51%↓)`, and sharp CREB homodimer coupling (`G₁↔C₆ = 3.80`, `mirror 1.34×`) with zero leakage from outgroup base identities.

---

## 6. `PhyloAxial v8.2`: Evo-Main + Seq-Helper (`35.07M`) with Trimmed FiLM & Entropy Gate

Forensic autopsies of `v8.1` on `UKB_nc` (`−1.97 pp`) and `COSMIC` (`−3.17 pp`) revealed three concrete, fixable defects rather than an insurmountable dual-tower ceiling:
1. **`g_hom = obs/exp` divided out the human branch rate**: on all 4 inspected `UKB_nc` false positives (`id128 = 0.67–0.77`, `29–42` substitutions across 128 bp), `g_hom` saturated at `[1.00, 1.00]` because neutral windows lowered `exp` alongside `obs`. Replacing `obs/exp` with a **3-scalar Top-10% trimmed Felsenstein surprise** $g_{\text{trim}} = [\text{win\_surp}, \text{flk\_surp}, \text{win\_excess}]$ separates those FPs (`0.21–0.51`) from TPs (`0.027–0.084`) by `3×–19×` with zero overlap, `< 0.01` single-base mutation drift, and `+0.0017` train(15% mask)/test(1 mask) bias.
2. **`COSMIC` gap lived strictly in `margin_e ∈ [6, 9)` (442 variants)**: (a) `6L × d384` Evo was half the width/depth of `v7` (`8L × d512`); (b) under cross-entropy, unconstrained `z_seq` pushed start-codon/splice passengers (`seq = −8.75`) to `−13.34` while CpG bias (`seq = +1.25`) dragged down `CTNNB1`/`FBXW7` hotspots.
3. **Short-range `BASE_PERM` leakage (`78.6%↓`)** came strictly from 384-dim `hs_p ⊙ he_n` + `beta(h_fused)`.

**Minimal 2-Line `v8.2` Architecture (`35.07M` = `29.23M` Evo [83.4%] + `5.76M` Seq [16.4%] + `4,609` Fusion [0.013%])**:
- **Tower 2 (Main Evo)**: `2L × d192` CladeRow + `7L × d512 (8 heads, ffn=1024)` Axial/Cross-Attention Transformer (same `d512 / 8-head` bandwidth as `v7`).
- **Tower 1 (Helper Seq)**: `Conv(k=7)` + `6L × d256 (4 heads, ffn=768)` 1D RoPE Transformer.
- **Line 1 (1-line FiLM on Evo, zero `hs_n`)**:
  $$h_e' = (1 + W_\gamma g_{\text{trim}}) \odot \text{LN}(h_e) + W_\delta g_{\text{trim}}, \qquad z_{\text{evo}} = \text{head\_evo}(h_e') + \text{softplus}(\beta(h_e')) \cdot m_{\text{obs}} \cdot z_{\text{fels}}$$
- **Line 2 (1-line Entropy-Gated Fusion, zero magic constants, detached `u_evo`)**:
  $$z_{\text{fused}} = z_{\text{evo}} + \sigma\big(\alpha(h_e')\big) \cdot \sqrt{H_{\text{norm}}(p_{\text{evo}})}^{\,\text{detach}} \cdot z_{\text{seq}}$$
- **Training**: `evo_aux=0.35`, `seq_aux=0.20`, `msa_drop=0.10`, `tower2_drop=0.05`, `seq_fuse_drop=0.15`, `40k` steps on 4× PRO 6000D (`Amniota50` 4-track, `checkpoint-20000.pt` saved mid-run for exact 1:1 `20k` comparison vs `v7`).

### 6.1 Empirical Verdict of `v8.2` (20k & 40k) and Zero-Outgroup Auto-Routing Fix

1. **Zero-Outgroup Inference Bug Caught & Fixed**: At `40k`, on the `1,357` (`1.70%`) primate-only benchmark windows where zero non-primate outgroups align across all `128 bp`, `head_evo(he_mod)` (which was never supervised on `has_any_key=0` because training only zeroes keys under `msa_drop_mask=True`, which routes to `head_seq`) drifted to a constant `±5.17` nat A/T vs C/G bias, temporarily depressing `UKB_nc` (`0.1460`) and `OMIM` (`0.6774`). Permanently fixing `evo_active_full` to automatically AND with `row_has_obs = (m_obs > 0.5).any(dim=1)` routes zero-outgroup windows directly to standalone `N=1 head_seq`, immediately restoring `UKB_nc = 0.1788 (+3.28 pp)`, `OMIM = 0.7126 (+3.52 pp)`, and `MEAN = 0.4900 (+1.36 pp, AU = 0.7910)` with zero retraining.
2. **What `v8.2` Solved**:
   - **`COSMIC`**: jumped from `v8 (0.3558)` / `v8.1 (0.3851)` to **`0.4109 (20k)` / `0.4095 (40k)`** (`+2.58 pp` vs `v8.1`, `+5.51 pp` vs `v8`), confirming that `7L × d512` Evo + $\sqrt{H_{\text{norm}}}$ saturation gating fixes the coding passenger explosion.
   - **Pure `N=1`**: hit a new all-time record **`0.1859` (`AU 0.5438`)** with only a `5.76M` (`6L × d256`) Seq Tower (`+1.14 pp` over `v7`).
   - **Regulatory Syntax**: `Fused CRE_self Z = +12.81σ` (`63.7%` PureSyntax, `inter_SNR = 3.03×`, `dConf_perm = −0.001`), while standalone `Tower 1 (head_seq + rate_ctx)` reached `CRE_self +11.62σ`, **`CRE↔TATA +10.97σ (60.8%)`**, and **`CREB G₁↔C₆ = 4.46` (`4.8×` PERM)**.
3. **Final Structural Conclusion Across `v8`, `v8.1`, and `v8.2`**:
   - Across all three strictly decoupled late-fusion dual-tower architectures (`v8 = 0.4748`, `v8.1 = 0.4874`, `v8.2 40k = 0.4900`), **`UKB_nc` plateaued at `~0.179` (`−2.0 pp` below `v7`'s `0.1990`)** and **`MEAN` plateaued at `~0.490` (`−0.64 pp` below `v7 20k`'s `0.4964`)**.
   - This experimentally confirms the **Bayesian Identifiability Trade-off**: 8 layers of early-fusion per-position target-vs-outgroup cross-attention (`v7`) capture fine-grained motif-level lineage turnover on `UKB_nc` that low-dimensional window scalars (`g_hom`, `g_trim`) cannot fully replace, while decoupled dual-tower architectures (`v8` family) remain strictly superior for `N=1`, `ClinVar` (`v8.1 0.9080`), and unconfounded cis-regulatory syntax / epistasis discovery (`CREB G₁↔C₆ = 4.46`, `dConf_perm ≈ 0`).

---

## 7. `PhyloAxial v8.3`: Bayesian Evo-First Dual-Tower (`35.30M`)

### 7.1 Frozen Component Anatomy of `v8.2 (40k)` (`79,762` Benchmark Loci)

Decomposing the frozen `v8.2 (40k)` checkpoint across all five human benchmarks revealed that the dual-tower information boundary was **not** the primary bottleneck—four concrete non-Seq and fusion defects were:

| Frozen `v8.2 (40k)` Component (RAW, zero CAL) | MEAN | AUROC | `ClinVar` | `COSMIC` | `UKB_cod` | `OMIM` | `UKB_nc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pure analytical `Fels_K80` (no neural net) | 0.3683 | 0.7505 | 0.8236 | 0.1455 | 0.1562 | 0.5723 | 0.1439 |
| `v8.2 EvoHead` alone (`z_fels` removed) | 0.3899 | 0.7661 | 0.8221 | **0.1198** | 0.2204 | 0.6392 | 0.1478 |
| **`v8.2 Evo_film` (Evo + `g_trim`, NO `z_seq`)** | **0.4708** | **0.7833** | 0.8919 | **0.3596** | **0.2275** | **0.6949** | 0.1799 |
| `v8.2 Fused` (`+ gate · z_seq`, raw) | 0.4613 | 0.7770 | 0.8970 | 0.3530 | 0.2276 | **0.6655 (−2.94)** | **0.1636 (−1.63)** |
| **`v8.2 Evo_film + gate · (z_seq − z_neu)` (zero retrain)** | **0.4718** | **0.7853** | **0.8988** | **0.3581** | **0.2354** | **0.6941 (+2.86)** | **0.1724 (+0.88)** |
| Reference: `v7 RAW` (early-fusion, 20k) | 0.4679 | 0.7796 | 0.8953 | 0.3497 | 0.2235 | 0.6863 | 0.1849 |

Four root causes followed directly from this anatomy:
1. **Site-varying CpG double-counting**: `Evo_film` *alone* already beat `v7 RAW` (`0.4708` vs `0.4679`), while adding raw `gate(x) · z_seq` crashed `OMIM` (`−2.94 pp`) and `UKB_nc` (`−1.63 pp`).
2. **Felsenstein shortcut collapse & uniform-rate cap**: `EvoHead` without `z_fels` dropped to `0.1198` on `COSMIC` because `88%` of steps leaned on a uniform `1/8` rate-averaged `z_fels`.
3. **Outgroup encoder starvation & `5.3×` rank-deficient CrossAttn**: `v8.2` defaulted `evo_cross_heads = 8` (`7.39M`, `21.1%` of params projecting `d_src = 192 → 1024`), leaving only `1.12M` (`3.2%`) for `SourceLocalEncoder (1 conv, ±3 bp) + CladePool + CladeRow (2L × 192)`.
4. **Missing indel/depth cues & flank orthology quantiles**: `evo_ctx_13` omitted `tree_cov`, `rel_cov`, `max_d_obs`, and shallow-vs-deep clade conservation (causing `TP53 R249S` `17:7674216 C>A` to drop to `+3.78` vs `v7 +8.45` / `GPN-Star +8.23`), while `UKB_nc` top-10% FPs separated cleanly from TPs on non-primate `q90_pid` (`0.783` vs `0.853`, $r(q_{90}, v_7 - v_{8.2}) = +0.240$).

---

### 7.2 Theorem 1: Neural Empirical-Bayes Phylogenetic Rate Prior (`PhyloBayes`)

Let $r \in \{r_1, \dots, r_K\}$ ($K = 8$, $r_k \in [0.001, 3.0]$) denote the latent local substitution-rate multiplier at column $j$, and let
$$\log L_{j,k}(b) = \log P\bigl(X_{j}^{(-\text{clade}(t))} \mid X_{j}^{(t)} = b,\; r = r_k\bigr)$$
be the exact multi-rate Felsenstein Inside-Outside conditional log-likelihood on tree $\mathcal{T}$.

**Limitation of uniform averaging (`v7`–`v8.2`):** Marginalizing with a fixed uniform prior $\pi_k \equiv 1/K$ mixes fast compatible rates ($r = 0.04$) with ultra-slow rates ($r = 0.001$) on 100%-invariant sites, capping deep-vertebrate `COSMIC` LLR at `~6.7 nats` instead of `~10.3 nats`, while failing to shift rate mass toward $r \in [0.35, 1.0]$ on diverged non-coding flanks (`UKB_nc` FPs) where a single column matches by chance.

**Exact Empirical-Bayes Derivation:** Conditioning the rate prior on the 128-bp contextual evolutionary state $h_e'(j)$ yields the exact Bayesian marginal likelihood over rate regimes:
$$P_{\text{PhyloBayes}}\bigl(X_j^{(t)} = b \mid X^{(-\text{clade}(t))},\; h_e'(j)\bigr)
  \;\propto\; \sum_{k=1}^{K} \pi_k\bigl(h_e'(j)\bigr) \cdot \exp\bigl(\log L_{j,k}(b)\bigr),
  \qquad \pi\bigl(h_e'(j)\bigr) = \operatorname{softmax}\bigl(W_\pi h_e'(j) + b_\pi\bigr).$$

Define the stabilized relative log-likelihood $\log L_{j,k}^{\text{rel}}(b) = \operatorname{clip}\bigl(\log L_{j,k}(b) - C_j,\; -35,\; 0\bigr)$ where $C_j = \max_{k', b'} \log L_{j,k'}(b')$, and the zero-mean ACGT log-odds residual:
$$z_{\text{PB}}(j, b) = \log \tilde{p}_j(b) - \frac{1}{4}\sum_{b'=1}^{4}\log \tilde{p}_j(b'),
  \qquad \log \tilde{p}_j(b) = \operatorname{clip}\!\Bigl(\operatorname{log\_softmax}_b\!\bigl(\operatorname{logsumexp}_{k=1}^{K}[\log \pi_k(h_e'(j)) + \log L_{j,k}^{\text{rel}}(b)]\bigr),\; -25,\; 0\Bigr).$$

**Exact Properties:**
1. **Shift invariance**: Subtracting any site-constant $C_j$ leaves $\operatorname{log\_softmax}_b(\operatorname{logsumexp}_k[\log \pi_k + \log L_{j,k} - C_j])$ bit-exact unchanged while guaranteeing float32/bf16 numerical stability.
2. **Exact initialization equivalence**: Initializing $W_\pi = 0, b_\pi = 0 \implies \pi_k = 1/K$ recovers `v8.2`'s uniform Felsenstein residual $z_{\text{fels}}$ identically at step 0 (`+4,104` parameters, `0 ms` extra tree pruning).
3. **Exact physical tree-depth extrapolation**: Because branch lengths enter solely through the exact CTMC likelihood $\log L_{j,k}(b)$, moving from `Amniota50` ($L_{\text{tree}} \approx 7$) to `multiz100way` ($L_{\text{tree}} \approx 22$, incl. 18 fish) scales automatically without neural extrapolation saturation.
4. **Shortcut-collapse cure**: Applying an independent Felsenstein output-residual dropout $z_{\text{fels\_drop}} = 0.25$ (zeroing only $m_{\text{eff}}$ in $\beta \cdot m_{\text{eff}} \cdot z_{\text{PB}}$ while keeping `CladeCrossAttention` active) forces `CladeRow + EvoAxial` to extract multi-codon/domain co-evolution directly rather than coasting on single-column Felsenstein.

---

### 7.3 Theorem 2: Full-Rank Outgroup Encoder & Zero-Leak Outgroup Quality FIRE

#### Rank-Aligned Capacity Allocation
In `v8.2`, `CladeKVBank` projected $d_{\text{src}} = 192 \to 2 \cdot (h_{\text{cross}} d_h) = 2 \cdot 512 = 1024$ (rank $\le 192$, a $5.3\times$ bottleneck). Setting $h_{\text{cross}} = 4$ (still $8$ DIFF V2 query heads) and raising $d_{\text{src}} = 256$ achieves **exact $1{:}1$ full-rank alignment** ($d_{\text{src}} = h_{\text{cross}} d_h = 4 \times 64 = 256$) while freeing `3.6M` parameters to expand the outgroup encoder (`src_conv_blocks: 1 → 2` covering `±9 bp` = 3 full codons / complete TFBS motifs; `clade_row_layers: 2 → 3`; `evo_ffn: 1024 → 1216`) at an unchanged `35.30M` total budget.

#### Strictly Target-Free Per-Clade Quality Bias (`in_extra = 2`) & Gap Bias
Let $p(l, a, c) \in [0,1]$ be clade $c$'s empirical ACGT distribution at column $l$, $h(l, c) \in \{0,1\}$ its observation indicator, and $\mathcal{A}(t) = \{c : c \neq \text{clade}(t) \land \text{present}(c)\}$ the allowed outgroup clades for target $t$. Define:
$$S(l, t, a) = \sum_{c' \in \mathcal{A}(t)} p(l, a, c'), \qquad N_{\text{out}}(l, t) = \sum_{c' \in \mathcal{A}(t)} h(l, c').$$
For every $(t, c)$ pair simultaneously in $O(BLTC)$ via one matrix product:
$$\text{cov}_{\text{win}}(t, c) = \frac{\sum_l h(l, c)}{\sum_l \mathbb{I}[N_{\text{out}}(l, t) > 0]},
  \qquad
  \text{agree}_{-t,-c}(t, c) = \frac{1}{|\mathcal{V}_{t,c}|}\sum_{l \in \mathcal{V}_{t,c}} \frac{\sum_{a=1}^{4} p(l,a,c)\bigl(S(l,t,a) - \mathbb{I}[c \in \mathcal{A}(t)]\,p(l,a,c)\bigr)}{N_{\text{out}}(l,t) - \mathbb{I}[c \in \mathcal{A}(t)]\,h(l,c)}$$
where $\mathcal{V}_{t,c} = \{l : h(l,c)=1 \land N_{\text{out}}(l,t) - h(l,c) > 0\}$.

**Invariance Proof:**
1. **Zero target leakage**: Neither $\text{cov}_{\text{win}}$ nor $\text{agree}_{-t,-c}$ references `target_ids`, preserving $\partial h_{\text{evo}} / \partial x^{(\text{tgt})} \equiv \mathbf{0}$ bit-for-bit.
2. **Zero own-clade / 2-hop leakage**: $\mathcal{A}(t)$ strictly excludes $\text{clade}(t)$, and subtracting $p(l,a,c)$ excludes self-agreement of clade $c$.
3. **Bit-exact gap-column-insertion & unaligned-outgroup-addition invariance**: All-GAP columns have $h(l,c) = 0$ and $N_{\text{out}}(l,t) = 0$ (zero contribution to both numerator and denominator); all-GAP outgroup species have $h(l,c') = 0$ everywhere.
4. **Per-column indel resolution**: Adding a learnable per-head bias $w_{\text{gap}, h} \cdot (1 - \mathbb{I}[\text{has\_base}(l,c)])$ lets cross-attention heads explicitly separate aligned ortholog bases from local indels.

#### 20-Dim Indel & Multi-Depth Outgroup Profile (`evo_ctx_20`)
Appending 7 strictly outgroup-only channels to `evo_ctx_13`:
- **Indel & coverage structure (3 dims)**: $\text{tree\_cov}(l,t) = L_{\text{obs}}(l,t) / \max_{l'} L_{\text{obs}}(l',t)$, $\text{rel\_cov}(l,t) = N_{\text{out}}(l,t) / |\mathcal{A}(t)|$, and $\log(1 + \max_{c \in \mathcal{A}(t),\, h(l,c)=1} \tilde{d}_{t,c})$.
- **Smooth shallow vs. deep phylogenetic split (4 dims)**: With physical distance threshold $d_0 = 0.70$ and weights $\omega_{\text{deep}}(t,c) = \sigma((\tilde{d}_{t,c} - 0.70)/0.15)$, $\omega_{\text{shal}}(t,c) = 1 - \omega_{\text{deep}}(t,c)$, we compute Dirichlet-smoothed shallow/deep profiles $p_{\text{shal}}, p_{\text{deep}}$ and append $[H_{\text{norm}}(p_{\text{shal}}),\, H_{\text{norm}}(p_{\text{deep}}),\, \langle p_{\text{shal}}, p_{\text{deep}}\rangle,\, \log(1 + c_{\text{deep}})]$.
  - On split-codon sites such as `TP53 R249S` (`AGG/AGA` in 46/47 mammals vs `CGN` in birds/fish), $H_{\text{norm}}(p_{\text{shal}})$ stays sharp while $\langle p_{\text{shal}}, p_{\text{deep}}\rangle$ flags the deep codon-family switch without leaking any target bases.

---

### 7.4 Theorem 3: Exact Elimination of Non-Cancellable Site-Varying Mutability Bias

Decompose both towers' log-odds into functional constraint plus shared local 7-mer neutral mutability $z_{\text{mut}}(j)$ (CpG deamination, dinucleotide/GC composition):
$$z_{\text{evo}}(j) = z_{\text{phylo}}(j) + z_{\text{mut}}(j), \qquad z_{\text{seq}}(j) = z_{\text{syntax}}(j) + z_{\text{mut}}(j).$$

**Why naive `v8.2` fusion cannot be fixed by 5-mer CAL:** Under `v8.2` fusion $z_{\text{fused}}(j) = z_{\text{evo}}(j) + g(j)\,z_{\text{seq}}(j)$ with site-varying gate $g(j) = \sigma(\alpha(h_e'))\,\sqrt{H_{\text{norm}}(p_{\text{evo}})} \in [0.10, 0.85]$,
$$z_{\text{fused}}(j) = z_{\text{phylo}}(j) + g(j)\,z_{\text{syntax}}(j) + \bigl(1 + g(j)\bigr)\,z_{\text{mut}}(j).$$
Subtracting any static 5-mer neutral calibration table $\hat{T}_5(k_5) = (1 + \bar{g})\,z_{\text{mut}}(k_5)$ leaves a **non-cancellable site-varying mutability residual**:
$$\Delta_{\text{mut}}(j) = \bigl(g(j) - \bar{g}\bigr)\,z_{\text{mut}}(j) \neq 0,$$
which inflates neutral/weakly-conserved CpG sites (`g(j) ≈ 0.70`, `OMIM`/`UKB_nc` FPs) relative to conserved CpG sites (`g(j) ≈ 0.13`), directly explaining the `−2.94 pp` RAW `OMIM` and `−1.63 pp` RAW `UKB_nc` drop observed when adding raw `z_seq` to `Evo_film`.

**De-Neutralized Syntax Factorization (`v8.3`):** Using the built-in hollow 7-mer `NeutralLocalHead` (supervised strictly on putatively neutral columns, zero center leak), define centered detached neutral log-odds $\tilde{z}_{\text{neu}}(j) = z_{\text{neu}}^{\text{detach}}(j) - \overline{z_{\text{neu}}^{\text{detach}}}(j)$ on ACGT channels `1:5`. Parameterize Tower 1 directly in residual syntax space:
$$z_{\text{seq}}^{\text{tot}}(j) = z_{\text{syntax}}(j) + \tilde{z}_{\text{neu}}(j) \quad (\text{used for } N=1 \text{ and } \mathcal{L}_{\text{seq\_aux}}),$$
$$z_{\text{fused}}(j) = z_{\text{evo}}(j) + \sigma\bigl(\alpha(h_e'(j))\bigr) \cdot H_{\text{norm}}\bigl(p_{\text{evo}}(j)\bigr)^{\frac{1}{3},\,\text{detach}} \cdot z_{\text{syntax}}(j).$$

**Exact Consequences:**
1. **Zero site-varying mutability bias**: $z_{\text{fused}}(j) = z_{\text{phylo}}(j) + g(j)\,z_{\text{syntax}}(j) + 1 \cdot z_{\text{mut}}(j)$, so `z_mut` enters with constant coefficient `1` across all conservation regimes and cancels cleanly under both `NeutralLocalHead` cLLR and 5-mer CAL.
2. **Relaxed cube-root gate ($H^{1/3}$)**: With CpG noise removed from $z_{\text{syntax}}$, relaxing $H^{1/2} \to H^{1/3}$ restores `~1.8×` stronger cis-regulatory and coding grammar on moderate-conservation sites (`ClinVar`, `OMIM`, *TH* CREB) while keeping saturated ultra-conserved `COSMIC` sites (`H ≈ 10^{-3}`) tightly guarded.
3. **Zero long-range Jacobian distortion**: Because `NeutralLocalHead` has strictly hollow `±3 bp` receptive field, $\partial \tilde{z}_{\text{neu}}(j) / \partial x_i^{(\text{tgt})} \equiv 0$ for all $|i - j| > 3$ (`CRE↔TATA`, `CRE↔ATG`, `TATA↔ATG`, and `CREB G₁↔C₆` at spacing 5 bp).

---

### 7.5 Theorem 4: Entropy-Weighted Flank Orthology Quantiles (`< 0.001` Conserved-Motif Drift)

To give `evo_film` (and thus `PhyloBayes` $\pi_k(h_e')$) direct visibility into whether **at least one non-primate clade** shares clean flanking orthology (`UKB_nc` TP `q90_pid = 0.853` vs FP `0.783`) without re-introducing conserved-motif `BASE_PERM` leakage, define per-site flank weights from outgroup Felsenstein entropy:
$$w_l(t) = \mathbb{I}\bigl[x_l^{(t)} \in \text{ACGT} \land \neg\text{mask}_l\bigr] \cdot \Bigl(0.05 + 0.95 \cdot H_{\text{norm}}\bigl(p_{4,\text{fels}}(l, t)\bigr)\Bigr).$$
For every allowed outgroup clade $c \in \mathcal{A}(t)$ with $\ge 8$ co-observed bases, compute its entropy-weighted flanking identity:
$$\text{cid}(t, c) = \frac{\sum_l w_l(t)\, p(l, x_l^{(t)}, c)}{\sum_l w_l(t)\, h(l, c)},$$
and append the 90th and 50th percentiles across valid outgroup clades $[q_{90}(\text{cid}),\, q_{50}(\text{cid})]$ to $g_{\text{trim}}$ (`3 → 5` scalars).

**Single-Mutation Drift Bound on Conserved Motifs:** On a 128-bp regulatory locus containing conserved motifs ($H_{\text{norm}} \approx 0 \implies w_i \approx 0.05$) embedded in ~100 flanking bases ($H_{\text{norm}} \approx 0.7 \implies \sum_l w_l \approx 70$), mutating any single conserved motif base $i$ shifts $\text{cid}(t, c)$ (and hence $q_{90}, q_{50}$) by at most:
$$|\Delta \text{cid}(t, c)| \;\le\; \frac{w_i}{\sum_l w_l} \;\approx\; \frac{0.05}{70} \;\approx\; 7 \times 10^{-4} \;<\; 10^{-3},$$
preserving near-zero `BASE_PERM` Jacobian sensitivity while cleanly separating diverged non-coding false positives (`q90 < 0.78`) from true orthologous regulatory loci (`q90 > 0.85`).

---

### 7.6 `PhyloAxial v8.3` Architecture & Parameter Summary (`35.30M`)

| Component | Configuration (`v8.3`) | Params | Share | Key Upgrade vs. `v8.2 (35.07M)` |
|---|---|---:|---:|---|
| **Outgroup Clade Encoder** | `d_src=256`, `2 convs (±9 bp)`, `3L CladeRow`, `2 KVBanks` | `3.35M` | `9.5%` | **`2.2×` capacity**, exact `1:1` full-rank match to `ch=4 × 64` |
| **Tower 2 (Main Evo)** | `7L × d512`, `8` row heads, **`4` DIFF cross heads**, `ffn=1216` | `26.10M` | `74.0%` | Freed `3.6M` rank-waste → bigger FFN + `evo_ctx_20` + outgroup-quality FIRE + `PhyloBayes` $\pi_k$ |
| **Tower 1 (Seq Helper)** | `1 conv (±3 bp)`, `6L × d256`, `4` heads, `ffn=768` | `5.76M` | `16.3%` | Outputs pure de-neutralized `z_syntax` (`z_seq_tot = z_syntax + z_neu.detach()`) |
| **Neutral + Fusion** | Hollow 7-mer `NeutralLocalHead` + 5-scalar FiLM + `H^(1/3)` gate | `0.09M` | `0.2%` | Zero site-varying CpG bias + `q90/q50` flank orthology |
| **Total** | `fusion_mode="phylobayes_v83"` | **`35.30M`** | `100%` | Verified `77/77` CPU unit tests (`0.0` target leak, `0.0` own-clade leak, `<0.001` motif drift) |

---

## 8. `PhyloAxial v9`: Staged Single-Trunk Unification (`3L Pure Seq → 6L Phylo-Axial`, `35.32M`)

### 8.1 Empirical Post-Mortem of `v8.3 (20k)` and Two Fundamental Lessons

Training `PhyloAxial v8.3` for `20k` steps on `Amniota50` 4-track (`2h46m` on 4× RTX PRO 6000D) validated three out of four upgrades while exposing one critical training bug and one structural ceiling of late-fusion dual-towers:

| Model (`Amniota50` 4-track, `20k` steps) | `5-BM` (`m100 ZM CAL w=0.60`) | `ClinVar` | `COSMIC` | `UKB_cod` | `OMIM` | `UKB_nc` | `N=1` | *TH* `CRE_self` (`K=15`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v7` (Early-Fusion, `8L×d512`, `34.33M`) | **0.4964** | 0.8975 | **0.4168** | **0.2511** | **0.7177** | **0.1990** | 0.1745 | Confounded (`BASE_PERM` ≈ real) |
| `v8.2` (Dual-Tower, `35.07M`, `20k`) | 0.4832 | 0.8950 | 0.4109 | 0.2449 | 0.6897 | 0.1756 | 0.1776 | `+12.81σ` (`40k`) |
| `v8.3` (`PhyloBayes` Dual-Tower, `35.30M`) | 0.4833 | 0.8921 | 0.3929 | 0.2472 | 0.7000 | **0.1842** | **0.1812** | **`+13.24σ` (`15/15`, `62.8%` PureSyntax)** |
| `GPN-Star-V100` (`25M`, `100 vert`) | 0.4999 | 0.8970 | 0.4421 | 0.2506 | 0.7189 | 0.1907 | — | Confounded (`BASE_PERM` ≈ real) |

1. **What worked decisively in `v8.3`**:
   - **De-neutralized syntax + `H^(1/3)`**: Boosted `OMIM` by `+1.03 pp` (`0.6897 → 0.7000`), pushed `N=1` to a new record `0.1812`, and lifted *TH* Promoter `CRE_self` to **`Z = +13.24σ` (`0.566` vs `0.211`, beating `v8.2 40k` in half the steps)**.
   - **Full-rank Outgroup Encoder (`d_src=256`, `2 convs ±9 bp`, `3L CladeRow`) + `evo_ctx_20` + outgroup-quality FIRE**: Lifted dual-tower `UKB_nc` to a new record **`0.1842` (`+0.86 pp` over `v8.2 20k`)**.
   - **`PhyloBayes` contextual rate prior $\pi_k(h)$**: Learned an **`8×` separation** in ultra-slow rate weight (`r = 0.001`) between `COSMIC` drivers and passengers (`90.2%` neutral weight on passengers).
2. **Lesson A — Why `z_fels_drop = 0.25` collapsed `COSMIC` (`0.4109 → 0.3929`)**:
   - Dropping `z_PB` on `25%` of batches while keeping `head_evo` active on `100%` of batches forced cross-entropy to shrink the residual multiplier `beta = softplus(fels_beta_proj)` by **`10×`** (`0.649 / 0.550` in `v8.2` → **`0.078 / 0.039`** in `v8.3`), muting `PhyloBayes` by `95%` and breaking CTMC depth extrapolation on deep-fish `COSMIC` drivers (`L_tree = 7 → 22`).
   - **Fix**: **`z_fels_drop = 0.0` strictly**, retaining only `v7`'s proven `evo_ctx_drop = 0.12` and `msa_drop = 0.10`.
3. **Lesson B — Structural Ceiling of Strictly Target-Blind Late Fusion**:
   - Across four consecutive late-fusion dual-towers (`v8`, `v8.1`, `v8.2`, `v8.3`), target-blind Tower 2 could not observe target–outgroup per-site co-alignment (`TP53 R249S` `17:7674216 C>A` scored `+3.36..+3.78` vs `v7 +8.45` / `GPN-Star +8.23`), capping `UKB_nc` at `0.1842` (`−1.48 pp` below `v7`'s `0.1990`) and `MEAN` at `~0.484–0.490`.

---

### 8.2 Staged Single-Trunk Architecture (`3L Pure Seq → 6L Phylo-Axial`)

Instead of maintaining two parallel towers glued by ad-hoc late fusion (`g_trim`, `evo_film`, `H^p`), **`PhyloAxial v9`** unifies pure cis-DNA syntax learning and full early-fusion phylogenetic cross-attention inside **one clean 9-layer `d=512` `CladeAxialMSA` trunk** (`35.32M` params):

$$x^{(0)} = E_{\text{tgt}}(X^{(\text{tgt})}) + \operatorname{Conv}_7(X^{(\text{tgt})}) + W_{\text{stat}}\,s_t + \phi_{\text{rate}}\bigl(\text{rate\_ctx}_9\bigr)$$
$$\xrightarrow[\text{ZERO CladeCrossAttn, ZERO outgroup ACGT}]{\;\text{Stage 1: } 3 \times \text{Stage1SeqBlock } (d=512,\, h=8,\, \text{ffn}=1152)\;} h_{\text{seq}} \in \mathbb{R}^{B \times L \times T \times 512}$$
$$x^{(3)} = h_{\text{seq}} + \phi_{\text{phylo}}\bigl(\text{phylo\_base\_ctx}_{13}\bigr)$$
$$\xrightarrow[\text{fresh } v_0 \text{ reset, } 3+3 \text{ CladeKVBank, } d_{\text{src}}=256]{\;\text{Stage 2: } 6 \times \text{CladeAxialBlock } (d=512,\, h=8,\, h_c=4,\, \text{ffn}=1152)\;} h_{\text{out}} \in \mathbb{R}^{B \times L \times T \times 512}.$$

**Exact Readouts & Unified Training Loss:**
1. **Stage-1 Pure-Syntax Readout (`syntax_only=True` & `0.25 · seq_aux`)**:
   $$z_{\text{seq}}(j) = W_{\text{seq}}\operatorname{LN}_{\text{seq}}\bigl(h_{\text{seq}}(j)\bigr) + \tilde{z}_{\text{neu}}^{\text{detach}}(j).$$
   Because Stage 1 never receives outgroup base identities (`log_p4`, `self_agree`, `flank_agree`, `CladeCrossAttention`, or `tc_local`),
   $$\frac{\partial h_{\text{seq}}}{\partial X^{(-\text{clade}(t))}_{\text{ACGT}}} \;\equiv\; \mathbf{0} \quad \text{(under } D_4 \text{ K80 \& } S_4 \text{ conserved-column permutations)},$$
   guaranteeing **0% Mismatch-Panic** on *TH* Promoter CREB/TATA Jacobians when queried with `syntax_only=True` (`~3×` faster inference, skipping the entire outgroup encoder and Stage 2!).
2. **Stage-2 Full Early-Fusion + Full-Strength `PhyloBayes` Main Readout (`1.0 · main_loss`)**:
   $$z_{\text{main}}(j) = W_{\text{main}}\operatorname{LN}\bigl(h_{\text{out}}(j)\bigr) + m_{\text{obs}}(j)\,\operatorname{softplus}\bigl(\beta(h_{\text{out}}'(j))\bigr)\,z_{\text{PB}}\bigl(h_{\text{out}}'(j),\, \log L^{\text{rel}}_j\bigr),$$
   with **`z_fels_drop = 0.0`**, full `tc_local` (`4` dims = `[win_id, win_ov, clade_win_cov, clade_outgroup_agree]`), `tc_flank`, and per-head `gap_bias` in all 6 Stage-2 `CladeCrossAttention` layers.
3. **Zero Discrete Mode Switches (`N=1` Naturally Unified)**:
   When outgroups are absent (`msa_drop=True` or `N=1`), `CladeCrossAttention = 0`, `phylo_base_ctx = neutral`, and `PhyloBayes = 0`, so single-sequence inference flows continuously through all **9 full `d=512` layers** (`3L + 6L`) with zero `mode_embed` or separate branch logic.

### 8.3 `PhyloAxial v9` Parameter Budget (`35.32M`)

| Component | Configuration (`v9`, `CladeAxialMSA`) | Params | Share |
|---|---|---:|---:|
| **Target Embed + Conv7 + Stats + `rate_ctx_9`** | `d=512`, `1 conv (±3 bp)`, `stats=18`, `rate_ctx_9` | `0.84M` | `2.4%` |
| **Stage 1: Pure Cis-DNA Syntax (`L0..L2`)** | `3L × d512`, `8` heads, `ffn=1152`, `seq_norm + head_seq` | `9.26M` | `26.2%` |
| **Full-Rank Outgroup Clade Encoder** | `d_src=256`, `2 convs (±9 bp)`, `3L CladeRow`, `2 KVBanks (3+3)` | `3.35M` | `9.5%` |
| **Stage 2: Early-Fusion Phylo-Axial (`L3..L8`)** | `6L × d512`, `8` row / `4` DIFF cross heads, `ffn=1152`, `phylo_base_ctx_13`, `PhyloBayes` | `21.79M` | `61.7%` |
| **Hollow 7-mer `NeutralLocalHead`** | `emb=24`, `hidden=256`, `window_comp + stats` | `0.08M` | `0.2%` |
| **Total** | `seq_layers=3, layers=6, phylobayes=True, rich_evo_ctx=True` | **`35.32M`** | `100%` |





