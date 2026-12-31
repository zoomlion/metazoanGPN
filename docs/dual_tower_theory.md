# Causally Factorized Dual-Tower PhyloAxial (`v8` / `v8.1`): Theory & Empirical Anatomy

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

Component anatomy of frozen `v8.2 (40k)` across all `79,762` benchmark loci uncovered four concrete non-Seq bottlenecks that do **not** require breaking the dual-tower information boundary:
1. **Un-centered `z_seq` double-counted CpG mutability**: `v8.2 Evo_film` alone (`RAW MEAN 0.4708`, `OMIM 0.6949`, `COSMIC 0.3596`) *already beat `v7 RAW` (`0.4679`)*, while adding raw `gate(x) * z_seq` crashed RAW `OMIM` by `−2.94 pp` and `UKB_nc` by `−1.63 pp` due to site-varying `(1 + gate(x)) * CpG` bias that static 5-mer CAL cannot remove. Subtracting `z_neutral` before fusion immediately raised all 5 benchmarks on frozen `v8.2` (`+1.05 pp` RAW MEAN, `+2.86 pp` OMIM).
2. **Felsenstein shortcut collapse & uniform-rate cap**: `v8.2 EvoHead` without `z_fels` scored only `0.1198` on `COSMIC` (`88%` of steps leaned on uniform `1/8` `z_fels`), capping ultra-conserved `LRT >= 15` (`fish_obs >= 10`) dynamic range while failing to attenuate `UKB_nc` single-site FPs.
3. **Outgroup encoder starvation & rank-deficient CrossAttn**: `v8.2` defaulted `evo_cross_heads=8`, burning `7.39M (21.1%)` on a `5.3×` rank-deficient `192 → 1024` projection while leaving only `1.12M (3.2%)` (`1` conv `±3 bp`, `2L × d192`) for the entire outgroup clade encoder.
4. **Missing indel/depth split & flank orthology quantiles**: `evo_ctx_13` lacked `tree_cov`, `rel_cov`, `max_d_obs`, and shallow-vs-deep clade conservation split (critical on `TP53 R249S` where 46/47 mammals conserve `AGG/AGA` while birds/fish switch to `CG_`), while `UKB_nc` FPs separated cleanly from TPs on per-clade `q90_pid` (`0.783` vs `0.853`, `r(v7 - v8.2) = +0.240`).

**Four Orthogonal Non-Seq Innovations (`fusion_mode="phylobayes_v83"`, `35.30M`)**:
1. **Neural Empirical-Bayes Phylogenetic Rate Prior (`PhyloBayes` Head) + `z_fels_drop=0.25`**:
   $$z_{\text{PhyloBayes}}(b) = \text{center}_b\!\Big(\operatorname{logsumexp}_{k=1}^{K}\big(\log \pi_k(h_e') + \log L_{j,k}(b)\big)\Big), \qquad \pi(h_e') = \operatorname{softmax}(W_\pi h_e')$$
   Zero-initialized ($W_\pi = 0 \Rightarrow \pi_k = 1/K$, exact `v8.2` equivalence at init); sweeps smoothly from slow purifying rates (`r = 0.001`, exact CTMC extrapolation to `L_tree = 22` fish alignments) to fast neutral rates (`r = 0.35..1.0`, collapsing `UKB_nc` FPs via Bayes' rule).
2. **Full-Rank Outgroup Clade Encoder (`1.51M → 3.35M`) + Zero-Leak Outgroup-Quality FIRE**:
   `evo_cross_heads: 8 → 4`, `d_src: 192 → 256` (exact 1:1 full-rank KV), `src_conv_blocks: 1 → 2` (`±9 bp`), `clade_row_layers: 2 → 3`, `evo_ffn: 1024 → 1216`; `PurePhyloCrossAttention` receives strictly outgroup-only `[clade_win_cov, clade_outgroup_agree]` (`in_extra=2`) + per-head gap bias (`d(h_evo)/d(target_ids) ≡ 0`).
3. **20-Dim Indel & Multi-Depth Outgroup Profile (`evo_ctx_20`)**:
   Appends `[tree_cov, rel_cov, log_max_d_obs, ent_shallow, ent_deep, agree_sd, log_cov_deep]` using smooth physical distance split at `d = 0.70`.
4. **De-Neutralized Syntax Residual (`H^(1/3)` Gate) + 5-Scalar `g_trim`**:
   `Seq Tower` outputs pure de-neutralized `z_syntax` (`z_seq_total = z_syntax + center(z_neutral.detach())` for standalone `N=1` / `seq_aux`; fusion adds only `gate * z_syntax` with `u_evo = H_norm^(1/3)`), while `g_trim` adds `[q90_cid, q50_cid]` weighted by outgroup entropy `0.05 + 0.95 * H_norm(p4_fels)` (`< 0.001` conserved-motif `BASE_PERM` drift).




