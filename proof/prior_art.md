# Prior-art check: proof-guarded networks (23 Dec 2026)

## What we would claim (all together)
1. **Ceiling:** rotate the input, keep r numbers, bound the rest with (weights left over) x (input left over).
2. **Exact ReLU skip:** ceiling <= 0 means the neuron is exactly 0, so skip it. Otherwise compute it in full.
3. **Train for the proof:** add the ceiling itself to the training loss, so neurons become provable at inference.
4. **Blocks:** price whole blocks of 16 neurons, matched to CPU hardware, with a per-layer on/off choice.

## Verdict
No work found that combines 1 + 2 + 3. Parts 1 and 2 are each already published. Part 3, used for this purpose, is the piece that looks new.

## Closest work

| Work | 1 Ceiling | 2 Exact ReLU skip | 3 Trains for the proof | What it does |
|---|---|---|---|---|
| FEXIPRO, SIGMOD 2017 | **Yes, same formula, SVD rotation** | No (top-k search) | No | Exact recommendation search |
| winnex-madhava, 2026 (software, "pre-patent" document) | **Yes, same formula, PCA rotation** | No (top-k search) | No | Exact vector search |
| ConvReLU++, MobiSys 2023 | Partly: a few raw coordinates + norm bound, no rotation | **Yes** | No. Names training as an opportunity | Lossless CNN speedup, 2.9-8.9% latency |
| Wakatsuki et al., MLSys 2021 | Partly: norm bound against the previous frame | **Yes** | No. Notes L1 sparsity could help | Exact CNN video inference |
| SnaPEA, ISCA 2018 (exact mode) | No: sign-ordered partial sums | **Yes** | No | Hardware accelerator |
| Davis & Arel, 2013 | Low-rank guess, no bound | No, approximate | L1 only | First low-rank ReLU skipping |
| LRP, DATE 2022 | Low-rank guess, no bound | No, approximate | No | CNN accelerator |
| SVDP, 2026 | Low-rank guess + calibrated bias | No, approximate | No (training-free) | LLM feed-forward layers, up to 1.8x |
| LeOPArd, ISCA 2022 | Safe margin on remaining bits | No (attention scores) | Partly: trains scores below a threshold, not the margin | Attention hardware |
| BitFair, 2026 | Learned threshold | No, approximate | Trains early stopping | CNN hardware |
| ReLU stability (RS loss), ICLR 2019 | Bounds over input ranges | No (verification) | **Trains bounds**, to speed up verification | Robustness proofs |
| Relaxation-informed training, 2026 | Bounds over input ranges | No (optimisation) | **Trains bounds**, to speed up MILP solving | Surrogate models |
| Half-space reporting papers, 2021-2023 | Geometric search tree | Yes, in theory | No | Theory for finding active neurons |

## Watch
Cognica lists an unpublished paper, "Zero-Hyperparameter Neural Pruning via Block-Max WAND with Adaptive Epsilon Bounds" (2026, in progress).
Its description: skip negligible ReLU neurons using per-neuron activation bounds. "Negligible" and "epsilon" suggest approximate, but there is no text to check.

## Do not claim
- The ceiling formula, low-rank skipping, or exact ReLU skipping as new.
- Round 2's "only recompute what could have changed" idea as new: Wakatsuki et al. 2021 already does most of it for video.

## Safe wording for a paper
"To our knowledge, this is the first method that trains a network to minimise a per-input upper bound on its pre-activations so that
inactive neurons can be skipped with a proof at inference, giving outputs identical to full computation."

## How the search was done
- Papers citing the closest work: Davis & Arel, FEXIPRO, LEMP, SnaPEA, RS loss, Deja Vu, half-space reporting, Fast Feedforward, SLIDE, Wakatsuki, ConvReLU++, SparseInfer, SVDP.
- 24 arXiv abstract queries, 15 OpenAlex queries, about 20 web searches.
- 2,055 unique titles collected and filtered by keyword; 12 papers downloaded and keyword-searched, with the key passages read in the closest ones.

## Gaps
- Semantic Scholar's own search was blocked by rate limits. Citation lists for SLIDE, SparseInfer and Deja Vu may be incomplete.
- Patents: one web search only, not a proper patent search.
- Papers without a public abstract, non-English papers and unpublished work could be missed.

## Links
FEXIPRO https://edisonchan-szu.github.io/publication/FEXIPRO.pdf
ConvReLU++ https://yuanchun-li.github.io/static/files/MobiSys23_ConvReLU++.pdf
Wakatsuki https://proceedings.mlsys.org/paper_files/paper/2021/file/b9799a12d683d136cc817f94b73a8938-Paper.pdf
SnaPEA https://cseweb.ucsd.edu/~vakhlagh/ISCA18-SnaPEA.pdf
Davis & Arel https://arxiv.org/abs/1312.4461
LRP https://past.date-conference.com/proceedings-archive/2022/pdf/0404.pdf
SVDP https://arxiv.org/abs/2603.14110
LeOPArd https://arxiv.org/abs/2204.03227
BitFair https://arxiv.org/abs/2607.05445
RS loss https://arxiv.org/abs/1809.03008
Relaxation-informed training https://arxiv.org/abs/2604.22746
Half-space reporting https://arxiv.org/abs/2110.04622 , https://arxiv.org/abs/2307.06565
winnex-madhava https://github.com/winnex-ai/winnex-madhava
Cognica https://www.cognica.io/en/research

## Added for v2 (see ../v2/notes.md)
- Precision Gating, ICLR 2020 (https://arxiv.org/abs/2002.07136): computes the high bits first and the low bits only above a learned threshold, reusing the first part. Approximate. Closest work to v2's "leading digits first".
- v2 needs its own full prior-art check. Only a few searches were done.
