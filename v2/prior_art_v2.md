# Does v2 already exist? Literature check (24 Dec 2026)

## Short answer
- **"Leading digits first" for ReLU exists as is.** Published by Intel Labs in 2021 (Suresh et al.), and as chip designs since 2018.
- **"Coarse picture first" with our bound exists in image matching** (2005-2008). Not found for neural networks.
- **Our 8-bit CPU check exists for vector search** (ETE, October 2026): same error formula, same memory layout.
- **Not found: training on the per-input ceiling itself**, and the full combination.

## Piece by piece

| v2 piece | Exists? | Closest work | What is different in ours |
|---|---|---|---|
| Read high digits, stop when negative is guaranteed, reuse the first part, same final answer | **Yes, as is** | Suresh et al. 2021 | They give theory and counts of detected zeros, no measured speed. Their bound also needs the sum of the positive terms for every neuron; ours needs one stored number per neuron |
| Same idea bit by bit in hardware | **Yes** | ComPEND 2018, ComPreEND 2021, CompRRAE 2019, ECHO 2024, USEFUSE 2025, DEX 2026 | Chips for quantized networks. Ours is ordinary CPU software for 32-bit networks |
| Bound = known part + length of rest x length of input | **Yes** | FEXIPRO 2017, ETE 2026 | They search for the top matches; we test against zero |
| 8-bit check on a CPU, 16 rows x 4 columns packed | **Yes, for search** | ETE 2026 | ETE keeps the full weights as well (25-27% more memory). We split each weight, so nothing is stored twice |
| Weight = 8-bit part + stored rest, kept apart | **Yes, for search and databases** | LVQ 2023 (Intel; patent application US 2024/0020308), ByteSlice 2015 | Not found for neural network layers in software |
| Low-precision pass to find ReLU zeros on a CPU | **Yes, approximate** | SeerNet 2019 | No guarantee, accuracy drops 0.18-0.42% |
| Transform, read strong coefficients first, reject with a Cauchy-Schwarz bound | **Yes, for image matching** | Hel-Or & Hel-Or 2005, Pan et al. 2008 | Not found for neurons |
| Training so that stopping happens earlier | **Partly** | Darabi et al. 2024, BitSET 2023, BitFair 2026 | See below |
| **Training on the per-input ceiling, ReLU, exact answers** | **Not found** | | |
| **All of it together, measured on an ordinary CPU** | **Not found** | | |

## The two papers to know best
**Suresh, Pillai, Kalsi, Abuhatzera, Subramoney (Intel Labs), "Early Prediction of DNN Activation Using Hierarchical Computations", Mathematics 9(23):3130, 2021.** Read in full text.
Step 1 uses exponents only, step 2 the first 8 mantissa bits, step 3 the remaining 16. "Every next step uses previously computed values." A neuron is stopped only when it is negative "irrespective of the remaining bits". Result equals full 32-bit computation. Tested on VGG16 and ResNet50 without retraining. No speed, memory layout or training loss.

**Darabi, Hashem, Pan, Cetin, Gomes, Trivedi, "ADC/DAC-Free Analog Acceleration of DNNs With Frequency Transformation", IEEE TVLSI 2024 (arXiv 2309.01771).** Key section read.
High bits first, guaranteed upper and lower bounds on the running sum, stop when the output must be zero, plus a loss term that makes stopping happen earlier.
Differences: it trains a threshold per channel, not the bound of each input; fixed Hadamard matrix instead of learned weights; soft threshold instead of ReLU; analog hardware; 3-4% below the floating-point baseline.

## What may be claimed (with "to our knowledge")
1. Training a network on the per-input guaranteed ceiling of its ReLU neurons, so that more of them can be stopped early with unchanged answers.
2. Coarse-to-fine evaluation of ReLU neurons in cosine-transform order with a guaranteed bound.
3. A measured CPU implementation of exact digit-first ReLU skipping in which each weight is stored once, in two parts.
4. The rule for when it pays: survivors/n < 2 (nonzero inputs/d) - 1/2.

## Do not claim
- Reading leading digits first, stopping with a guarantee, or reusing the first part.
- The bound formula, the 8-bit CPU check, or the packed layout.
- "First to train for early stopping".

## Can it be published?
- As a new idea: **no.** A reviewer who knows Suresh et al. 2021 would reject it.
- As "making a known idea fast in software, plus a training method that helps it": **possible**, at a systems or efficient-ML venue. It would need larger networks, comparison with ConvReLU++, SeerNet and plain 8-bit rounding, and an ablation that isolates the training.
- The training method is the strongest original part. It should be the centre of the paper.

## Patents (not legal advice)
- Samsung and Seoul National University: US 11,630,997 and US 11,880,768 (granted). Bit-serial ReLU stopping using an "inverted two's complement" format. Our format and method differ, but anyone selling this should ask a patent lawyer.
- Intel: LVQ two-level storage, application US 2024/0020308. The first two of the three pages of patents by one author of the 2021 paper (Pillai) showed nothing on that method. Other authors were not checked properly.

## How the search was done
- 961 papers citing 20 key works (hardware early stopping, exact search, image matching, databases, compressed vectors).
- 20 new OpenAlex keyword searches and about 30 web searches. 2,087 titles collected for v2; 3,813 unique titles with v1's search. Filtered by keyword.
- About 15 papers downloaded. Key passages read in the closest ones.

## Gaps
- iMAC (2025) says it predicts zero outputs "without accuracy loss"; only the abstract was available.
- ComPEND, ComPreEND, ETE and Pan et al.: abstracts, snippets or patent text only.
- 173 of the collected papers had no abstract. Google Scholar and a professional patent search were not used.

## Links
Suresh 2021 https://www.mdpi.com/2227-7390/9/23/3130
Darabi 2024 https://arxiv.org/abs/2309.01771
ComPEND 2018 https://dl.acm.org/doi/10.1145/3205289.3205295
CompRRAE 2019 https://arxiv.org/abs/1906.03180
PredictiveNet 2017 https://shanbhag.ece.illinois.edu/publications/yingyan-ISCAS-2017.pdf
SeerNet 2019 https://openaccess.thecvf.com/content_CVPR_2019/html/Cao_SeerNet_Predicting_Convolutional_Neural_Network_Feature-Map_Sparsity_Through_Low-Bit_Quantization_CVPR_2019_paper.html
USEFUSE 2025 https://arxiv.org/abs/2412.13724
BitSET 2023 https://dl.acm.org/doi/10.1145/3609093
BitFair 2026 https://arxiv.org/abs/2607.05445
Precision Gating 2020 https://arxiv.org/abs/2002.07136
ETE 2026 https://researchgate.net/publication/416602587_Early_Termination_Encoding_ETE_Enabling_Efficient_AI_Retrieval_on_CPUs_Without_Dedicated_GPU_Acceleration
LVQ 2023 https://arxiv.org/abs/2304.04759
Pan et al. 2008 https://link.springer.com/chapter/10.1007/978-3-540-88690-7_35
Pattern matching survey https://wlouyang.github.io/Papers/PME_TPAMI.pdf
Samsung patent https://patents.justia.com/patent/11880768
