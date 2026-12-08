# Literature Review and Problem Specification (2024–2026)

**Project:** ExoDetect — Deep Learning-Based Exoplanet Candidate Detection Using Kepler Light Curves  
**Course:** AIC380 — Artificial Neural Networks & Deep Learning (Week 1 / Lab Assignment 3)  
**Target Release:** `v1.0-lab3`

---

## 1. Peer-Reviewed Journal Survey (2024–2026)

All references below are verified peer-reviewed journal articles published between **2024 and 2026** (verified via Crossref DOI metadata and open-access publisher records where accessible; no arXiv-only preprints or fabricated metrics are included). Papers are explicitly separated into **Direct Light-Curve Sequence Studies** and **Supporting Exoplanet ML Studies**.

### Paper 1 — Direct Light-Curve Vetting (CNN + LSTM + Additive Attention on Kepler DR24 & TESS)
1. **Title:** Additive Attention for Vetting Transiting Exoplanet Candidates
2. **Authors:** Àlvar Hernàndez-Carnerero, Miquel Sànchez-Marrè, and Juan Carlos Morales
3. **Publication Year:** 2025 (June 6, 2025)
4. **Journal / Publisher:** *The Astronomical Journal*, Vol. 170, No. 1, Article 21 — American Astronomical Society / IOP Publishing
5. **DOI:** [https://doi.org/10.3847/1538-3881/add2f1](https://doi.org/10.3847/1538-3881/add2f1)
6. **Dataset Used:** NASA Kepler DR24 Autovetter TCEs (201-bin `local_view` and 2001-bin `global_view`, median=0 / min=-1 normalization) and TESS light curves (reduced to 201 global / 61 local bins due to 30-minute cadence sparsity).
7. **Deep-Learning Architecture:** Compares minimal LSTM baselines, hybrid **CNN + LSTM**, **CNN + LSTM + Additive Attention**, and Shallue & Vanderburg's AstroNet CNN baseline across 10-model ensembles.
8. **Evaluation Metrics:** Accuracy, Sensitivity (Recall), Specificity, and ROC-AUC.
9. **Main Findings:** Verified directly from Table 1 of the published article on Kepler: a minimal 1-unit LSTM collapses to majority-class prediction (`Accuracy = 0.7676`, `Sensitivity = 0.0`, `AUC = 0.4988`), adding attention rescues discrimination (`Accuracy = 0.8584`, `Sensitivity = 0.7350`, `AUC = 0.9009`), the hybrid CNN+LSTM reaches `Accuracy = 0.9365`, `Sensitivity = 0.9016`, `AUC = 0.9758`, and CNN+LSTM+Additive Attention reaches `Accuracy = 0.9556`, `Sensitivity = 0.9126`, `Specificity = 0.9686`, `AUC = 0.9852`, outperforming their re-implemented AstroNet (`Accuracy = 0.9486`, `AUC = 0.9841`). The authors also note that DR24 Autovetter labels paired with DR25 light curves can introduce label noise and that LSTM training incurs higher compute cost.
10. **Relevance to ExoDetect:** Directly benchmarks our exact domain (Kepler DR24 201-bin `local_view` vetting) and empirically demonstrates why plain recurrent baselines struggle compared to convolutional and attention-enhanced models.

---

### Paper 2 — Direct Light-Curve Classification (CNN + Channel Attention + Residual Network)
1. **Title:** Deep Learning to Classify Exoplanet Light Curves in Kepler and TESS
2. **Authors:** Dapeng Xie, Ying Wang, Fuyao Liu, and Wei Sun
3. **Publication Year:** 2025 (September 12, 2025)
4. **Journal / Publisher:** *Research in Astronomy and Astrophysics*, Vol. 25, No. 10, Article 104004 — IOP Publishing
5. **DOI:** [https://doi.org/10.1088/1674-4527/adf70e](https://doi.org/10.1088/1674-4527/adf70e)
6. **Dataset Used:** NASA Kepler and TESS transit light-curve datasets.
7. **Deep-Learning Architecture:** Convolutional Neural Network (CNN) augmented with a **channel attention mechanism** over transit feature maps and a **residual network structure** in the fully connected layers.
8. **Evaluation Metrics:** Accuracy, F1-score, and training duration.
9. **Main Findings:** Verified from the published Crossref abstract: integrating channel attention captures salient transit features and provides interpretable feature heat maps, while the residual structure accelerates convergence (`0.3–0.6 hr` per dataset). On Kepler, the model achieved **`96.2%` accuracy** and **`95.7%` F1-score**; on TESS, **`99.9%` accuracy** and **`99.5%` F1-score**.
10. **Relevance to ExoDetect:** Motivates our **1D CNN** baseline in Week 1 and directly supports our planned Week 2 **Residual SE-Attention 1D CNN** design (residual skip paths + Squeeze-and-Excitation channel attention).

---

### Paper 3 — Direct Light-Curve Vetting (Dual-View DenseNet + BiLSTM + Attention on Kepler DR24)
1. **Title:** Astro-DBA: An interpretable dual-view DenseNet-BiLSTM architecture for exoplanet transit detection
2. **Authors:** Ajay Waghumbare, Palgun T, Yogesh Bhore, and Mandira Mondal
3. **Publication Year:** 2026 (July 21, 2026)
4. **Journal / Publisher:** *Experimental Astronomy*, Vol. 62, Issue 1, Article 8 — Springer Science and Business Media LLC
5. **DOI:** [https://doi.org/10.1007/s10686-026-10069-5](https://doi.org/10.1007/s10686-026-10069-5)
6. **Dataset Used:** Kepler DR24 dual-view light-curve benchmark (verified via Crossref bibliographic record; Springer full text is paywalled behind publisher access controls, so fine-grained quantitative metrics are not extrapolated beyond Crossref/title-level verification).
7. **Deep-Learning Architecture:** Hybrid dual-view 1D DenseNet combined with a **Bidirectional LSTM (BiLSTM)** and attention for interpretable transit classification.
8. **Evaluation Metrics:** Classification accuracy and F1-score *(full table behind publisher paywall)*.
9. **Main Findings:** Demonstrates that combining convolutional feature extraction with **BiLSTM** captures bidirectional phase-folded transit symmetry around the transit center and supports interpretable exoplanet candidate vetting on Kepler DR24.
10. **Relevance to ExoDetect:** Directly motivates **Baseline 4 (`BiLSTM`)** as a bidirectional sequence baseline for symmetric ingress/egress transit shape modeling.

---

### Paper 4 — Supporting Recurrent Light-Curve Study (GRU on Phase-Folded Kepler & TESS Curves)
1. **Title:** The verification of periodicity with the use of recurrent neural networks
2. **Authors:** N. Miller, P. W. Lucas, Y. Sun, Z. Guo, W. J. Cooper, and C. Morris
3. **Publication Year:** 2024 (Vol. 3, Issue 1, pp. 224–233)
4. **Journal / Publisher:** *RAS Techniques and Instruments* — Oxford University Press (Royal Astronomical Society)
5. **DOI:** [https://doi.org/10.1093/rasti/rzae015](https://doi.org/10.1093/rasti/rzae015)
6. **Dataset Used:** Phase-folded astronomical time-series light curves drawn across multi-mission surveys including **Kepler**, **TESS**, OGLE-IV, ASAS-SN/VSX, and VVV/PRIMVS.
7. **Deep-Learning Architecture:** Deep **Gated Recurrent Unit (GRU)** recurrent neural network analyzing phase-folded light curves directly without hand-crafted periodogram features.
8. **Evaluation Metrics:** Empirical classification/regression loss and false alarm probability sensitivity across point counts and amplitude-to-noise ratios.
9. **Main Findings:** Directly verifies that a **GRU** recurrent network operating on phase-folded light curves learns periodic transit/variability structure largely independent of exact pulse shape, and the authors explicitly report preferring **GRU over LSTM** because GRU achieved lower empirical training/validation loss with fewer gating parameters.
10. **Relevance to ExoDetect:** Supports **Baseline 3 (`GRU`)** as a lighter recurrent alternative to LSTM on phase-folded Kepler curves *(note: targets periodicity verification rather than PC-vs-AFP vetting, so it is a supporting methodological reference rather than a direct numerical accuracy benchmark)*.

---

### Paper 5 — Supporting 1D CNN Light-Curve Study (Phase-Folded Transit Characterization)
1. **Title:** Computing Transiting Exoplanet Parameters with 1D Convolutional Neural Networks
2. **Authors:** Santiago Iglesias Álvarez, Enrique Díez Alonso, María Luisa Sánchez Rodríguez, Javier Rodríguez Rodríguez, Saúl Pérez Fernández, and Francisco Javier de Cos Juez
3. **Publication Year:** 2024 (January 26, 2024)
4. **Journal / Publisher:** *Axioms*, Vol. 13, No. 2, Article 83 — MDPI AG
5. **DOI:** [https://doi.org/10.3390/axioms13020083](https://doi.org/10.3390/axioms13020083)
6. **Dataset Used:** Simulated transit light curves tested on real **TESS** confirmed transiting exoplanet light curves (using both full and phase-folded representations).
7. **Deep-Learning Architecture:** Two **1D Convolutional Neural Network (1D CNN)** architectures operating directly on detrended and phase-folded light curves.
8. **Evaluation Metrics:** Mean Squared Error (training loss) and Mean Absolute Error (MAE).
9. **Main Findings:** Verified from the open-access MDPI full text: 1D CNNs accurately extract physical transit parameters directly from detrended phase-folded light curves (`MAE = 0.015 days` for orbital period, `MAE = 0.0003` for $(R_p/R_\star)^2$, and `MAE = 0.9113` for $a/R_\star$) at substantially lower computational cost than classical transit-fitting algorithms.
10. **Relevance to ExoDetect:** Confirms **Baseline 1 (`1D CNN`)**'s inductive bias: 1D convolutions over phase-folded curves directly capture transit depth, duration, and ingress/egress geometry *(supporting regression study rather than binary vetting)*.

---

### Paper 6 — Supporting Kepler KOI Classification Study (Tabular CNN Baseline & Class Miss-Rate Asymmetry)
1. **Title:** Training a convolutional neural network for exoplanet classification with transit photometry data
2. **Authors:** Juliana Wang
3. **Publication Year:** 2025 (May 2, 2025)
4. **Journal / Publisher:** *Scientific Reports*, Vol. 15, No. 1, Article 15408 — Springer Nature
5. **DOI:** [https://doi.org/10.1038/s41598-025-98935-8](https://doi.org/10.1038/s41598-025-98935-8)
6. **Dataset Used:** NASA Kepler KOI cumulative table (`9,564` rows × `50` tabular columns; filtered to `CONFIRMED` vs `FALSE POSITIVE`).
7. **Deep-Learning Architecture:** Multi-layer CNN configuration (`[300, 200, 200, 100, 100]`) trained on tabular transit photometry summaries.
8. **Evaluation Metrics:** Test accuracy, ROC-AUC, precision, recall, and per-class miss rate.
9. **Main Findings:** Verified directly from *Scientific Reports*: achieved `92.5%` mean test accuracy and `0.91` ROC-AUC, with a `5%` false-positive miss rate contrasted against a **`40%` miss rate on the `CONFIRMED` minority class**.
10. **Relevance to ExoDetect:** Clearly distinguished as a **tabular KOI feature study** rather than raw 201-bin flux curves, yet highlights the core class-imbalance pitfall in Kepler vetting: high overall accuracy can mask severe minority-class false-negative or precision imbalance—justifying our class-weighted loss, Macro-F1, and PR-AUC reporting.

---

## 2. Literature Comparison Table

| Citation | Year | Journal / Publisher | Scope Type | Dataset & Input | Architecture | Verified Metrics / Findings | Baseline Mapping |
|---|---|---|---|---|---|---|---|
| **Hernàndez-Carnerero et al.** (`10.3847/1538-3881/add2f1`) | 2025 | *Astronomical Journal* (AAS / IOP) | Direct vetting | Kepler DR24 (`201` local + `2001` global) & TESS | 1-unit LSTM vs CNN+LSTM vs CNN+LSTM+Additive Attention | Kepler: 1-unit LSTM `AUC=0.4988` (collapse); CNN+LSTM+Attn `Acc=95.56%`, `Sens=91.26%`, `AUC=0.9852` | **LSTM** & **CNN** (+ Attention) |
| **Xie et al.** (`10.1088/1674-4527/adf70e`) | 2025 | *Res. Astron. Astrophys.* (IOP) | Direct classification | Kepler & TESS light curves | CNN + Channel Attention + Residual FC | Kepler: `Acc=96.2%`, `F1=95.7%`; TESS: `Acc=99.9%`, `F1=99.5%`; `0.3–0.6 hr` train | **1D CNN** (+ Week 2 SE/Residual motivation) |
| **Waghumbare et al.** (`10.1007/s10686-026-10069-5`) | 2026 | *Experimental Astronomy* (Springer) | Direct vetting *(paywalled full text)* | Kepler DR24 dual-view | Dual-View DenseNet + BiLSTM + Attention | Interpretable dual-view DenseNet-BiLSTM for DR24 transit detection *(Crossref verified)* | **BiLSTM** |
| **Miller et al.** (`10.1093/rasti/rzae015`) | 2024 | *RAS Tech. Instrum.* (OUP/RAS) | Supporting phase-folded RNN | Multi-survey phase-folded light curves (incl. Kepler & TESS) | Deep **GRU** (selected over LSTM) | GRU yielded lower empirical loss than LSTM on phase-folded periodicity verification | **GRU** |
| **Iglesias Álvarez et al.** (`10.3390/axioms13020083`) | 2024 | *Axioms* (MDPI) | Supporting light-curve regression | Simulated + real TESS phase-folded curves | 1D CNN | Period `MAE=0.015 d`, $(R_p/R_\star)^2$ `MAE=0.0003`; low compute cost | **1D CNN** |
| **Wang** (`10.1038/s41598-025-98935-8`) | 2025 | *Scientific Reports* (Springer Nature) | Supporting tabular KOI study | Kepler KOI table (`9,564 × 50`) | CNN (`[300,200,200,100,100]`) | `Acc=92.5%`, `AUC=0.91`, `5%` FP miss rate vs `40%` confirmed-planet miss rate | Imbalance & **CNN** baseline caveat |

---

## 3. Problem Formulation

- **Problem Statement:** Automated candidate triage for NASA Kepler space telescope Threshold Crossing Events (TCEs) using phase-folded photometric time series. Given a fixed-length local transit light curve, the model must separate likely **Planet Candidates (`PC`)** from **Astrophysical False Positives (`AFP`)** (e.g., eclipsing binaries, blended eclipsing binaries) and **Non-Transiting Phenomena (`NTP`)** (e.g., stellar variability, instrumental artifacts).
- **Scientific Terminology Scope:** Model outputs represent candidate likelihood probabilities $P(\text{PC} \mid \mathbf{x}) \in [0, 1]$ for automated candidate prioritization and **do not** constitute confirmed exoplanet discoveries.
- **Research Objective (Week 1):** Establish a leakage-free, group-disjoint Kepler DR24 pipeline and systematically benchmark four literature-backed baselines (**1D CNN, LSTM, GRU, BiLSTM**) under identical data splits, training conditions, and multi-metric evaluation to diagnose structural weaknesses for Week 2 custom architecture design.
- **Dataset Source:** NASA Kepler Q1–Q17 DR24 TCE catalog as precomputed into serialized TFRecords by Google Research's AstroNet pipeline (`15,737` valid TCEs across `9,865` unique `kepid` target stars).
- **Input Tensor Shape:** $\mathbf{X} \in \mathbb{R}^{B \times 201 \times 1}$ (`float32`), representing the 201-bin phase-folded `local_view` centered on the candidate transit midpoint, already normalized per curve in AstroNet ($\text{median}=0.0$, $\min=-1.0$).
- **Binary Classification Formulation:**
  - Positive class ($y = 1$): `PC` ($3,600$ TCEs, $22.88\%$)
  - Negative class ($y = 0$): `AFP` ($9,596$) $\cup$ `NTP` ($2,541$) ($12,137$ TCEs, $77.12\%$)
  - Unknown/invalid samples (`UNK`, missing, non-finite, zero-variance) are excluded cleanly (`0` invalid samples observed in the downloaded shards).
- **Baseline Output & Loss Function:** Single Sigmoid output $\hat{y} = \sigma(z) \in (0, 1)$ trained with class-weighted Binary Cross-Entropy:
  $$\mathcal{L}_{\text{BCE}}(y, \hat{y}) = -w_y \left[ y \log(\hat{y}) + (1 - y)\log(1 - \hat{y}) \right]$$
  with training-only balanced weights $w_0 = 0.648447$, $w_1 = 2.184106$ (Week 2 will evaluate Focal Loss as a controlled enhancement).
- **Evaluation Metrics:** Accuracy, Macro/Weighted Precision, Macro/Weighted Recall, Macro-F1, Weighted-F1, minority (`PC`) Precision/Recall/F1, ROC-AUC, PR-AUC (from continuous probabilities), Confusion Matrix, trainable parameter count, `.keras` file size (MB), single-sample CPU latency (ms/sample), and batched throughput (samples/s).
- **Dataset Limitations:**
  1. **Original Partition Target Leakage:** AstroNet's original 80/10/10 split shuffled TCE rows without grouping by `kepid`, leaking `849` train–val and `851` train–test stars; resolved by re-splitting via `StratifiedGroupKFold` (`70/15/15`, `seed=42`, `0` overlap).
  2. **Single Local View Only:** Using only the 201-point `local_view` omits the 2001-point `global_view` and scalar auxiliary TCE metadata (e.g., secondary eclipse clues across the full orbit, orbital period, SNR), making `PC` vs `AFP` discrimination harder on V-shaped eclipsing binaries.
  3. **Class Imbalance & Outliers:** Only $22.88\%$ positive `PC` prevalence, plus rare positive flux spikes (up to $55.33$ in the training set) after AstroNet's `1/|min|` scaling.
  4. **Autovetter Label Noise:** DR24 Autovetter dispositions serve as automated/human-vetted ground truth and contain inherent boundary ambiguity.
