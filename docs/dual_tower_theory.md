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
| **`v7` (Early-Fusion, 34.3M)** | 0.4845 / **0.4964** | 0.8975 | 0.4168 | 0.2511 | 0.7177 | **0.1990** | 0.1745 | `−0.97 (100%↓)` | `+3.3σ` (27% syn) |
| **`v8` (Additive Dual, 33.5M)** | 0.4653 / 0.4748 | 0.8972 | 0.3558 | 0.2537 | 0.6944 | 0.1728 | **0.1849** | **`−0.05 (50.6%↓)`** | **`+15.3σ` (72% syn)** |
| *`v8` diagnostic (`evo+0.25·seq`)* | *0.4782 / 0.4907* | *0.8945* | *0.4057 (c=0.1: 0.4204)* | *0.2518* | *0.7191* | *0.1825* | *0.1849* | *−0.05* | *+15.3σ* |
| **`v8.1` (Bilinear + `g_hom`, ~34.9M)** | *training on 6000D* | — | — | — | — | — | — | — | — |
