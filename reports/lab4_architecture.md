# Lab 4 Architecture Specification — ExoDetect Residual SE-Attention 1D CNN

**Model Identifier:** `exodetect_res_se_cnn`  
**Display Name:** ExoDetect Residual SE-Attention 1D CNN  
**Source Module:** [`src/proposed_model.py`](../src/proposed_model.py)  
**Architecture Diagram:** [`reports/figures/lab4_architecture.png`](figures/lab4_architecture.png)  
**Input Contract:** `(batch_size, 201, 1)` `float32` (AstroNet median-centered, min-scaled local light curve)  
**Output Contract:** `(batch_size, 1)` `float32` sigmoid probability `P(PC)`  

---

## 1. Motivation from Week 1 Gap Analysis

In Week 1 (`v1.0-lab3`), the four baseline architectures exhibited a clear trade-off on the leakage-free held-out test set (`N = 2,358`):

1. **Astrophysical False Positive (`AFP`) overload:** Even the best Week 1 baseline (`1D CNN`, `12,609` parameters, `Macro-F1 = 0.8780`, `PR-AUC = 0.8910`) produced `182` false positives—of which **`176` (`96.7%`) were `AFP` eclipsing binaries**, pulling Planet Candidate precision down to `0.7335` despite `0.9278` recall.
2. **Recurrent precision collapse and CPU bottleneck:** `LSTM` (`0.7645` Macro-F1), `GRU` (`0.7193` Macro-F1), and `BiLSTM` (`0.7812` Macro-F1, `21.88 ms/sample`) triggered even more `AFP` false alarms (`353–515`) while being slow to run on CPU.

To distinguish sharp V-shaped / secondary-eclipse `AFP`s from U-shaped planetary transits (`PC`) without inflating parameter count or CPU latency, the proposed model retains a purely convolutional backbone and introduces three targeted enhancements:

1. **Residual Skip Connections (`use_residual=True`):** Two-layer residual convolution blocks with `BatchNormalization` preserve gradient flow and allow residual refinement of subtle ingress/egress slopes without losing coarse transit dip structure. An **identity shortcut** is used when dimensions match (`32 -> 32`), and a **`1x1 Conv1D + BatchNormalization` projection shortcut** is used only when channel dimensionality increases (`32 -> 64`).
2. **Squeeze-and-Excitation (SE) Channel Attention (`use_se=True`):** Lightweight global channel recalibration (`GlobalAveragePooling1D -> Dense(C/4, ReLU) -> Dense(C, Sigmoid) -> Multiply`) weights informative transit-morphology feature maps higher while suppressing spurious eclipsing-binary or noise filter responses.
3. **Numerically Stable Binary Focal Loss (`BinaryFocalLoss`):** Replaces uniform cross-entropy with $\mathcal{L}_{\text{FL}}(p_t) = -\alpha_t (1 - p_t)^{\gamma} \log(p_t)$, using $\gamma = 2.0$ to focus optimization on borderline `AFP` vs. `PC` cases and $\alpha = 0.75$ derived from the training-split minority prevalence ($1 - \frac{2523}{11021} = 0.7711 \approx 0.75$). In Stage 3 and Stage 4, focal-loss runs set `use_class_weights: false` so $\alpha = 0.75$ handles the `~3:1` class imbalance directly without double-weighting alongside `class_weight`.

---

## 2. Exact Layer-by-Layer Tensor Dimensions & Parameter Counts

All tensor dimensions and parameter counts below are taken verbatim from `build_proposed_model_from_config()` inspection in TensorFlow `2.22.0` / Keras `3.16.0`:

| Stage / Layer | Keras Layer Class | Output Shape | Param # | Connected From | Notes |
|---|---|---|---:|---|---|
| `local_view` | `InputLayer` | `(None, 201, 1)` | 0 | — | 201-bin centered local curve |
| `stem_conv` | `Conv1D(32, k=5, same, no bias)` | `(None, 201, 32)` | 160 | `local_view` | Initial motif extraction |
| `stem_bn` | `BatchNormalization` | `(None, 201, 32)` | 128 | `stem_conv` | 64 trainable, 64 non-trainable |
| `stem_relu` | `Activation('relu')` | `(None, 201, 32)` | 0 | `stem_bn` | Stem output / Block 1 skip source |
| `res1_conv1` | `Conv1D(32, k=5, same, no bias)` | `(None, 201, 32)` | 5,120 | `stem_relu` | Residual Block 1, conv 1 |
| `res1_bn1` | `BatchNormalization` | `(None, 201, 32)` | 128 | `res1_conv1` | 64 trainable, 64 non-trainable |
| `res1_relu1` | `Activation('relu')` | `(None, 201, 32)` | 0 | `res1_bn1` | Intermediate activation |
| `res1_conv2` | `Conv1D(32, k=5, same, no bias)` | `(None, 201, 32)` | 5,120 | `res1_relu1` | Residual Block 1, conv 2 |
| `res1_bn2` | `BatchNormalization` | `(None, 201, 32)` | 128 | `res1_conv2` | 64 trainable, 64 non-trainable |
| `res1_add` | `Add` | `(None, 201, 32)` | 0 | `res1_bn2`, `stem_relu` | **Identity shortcut** (0 extra params) |
| `res1_out_relu` | `Activation('relu')` | `(None, 201, 32)` | 0 | `res1_add` | Post-addition nonlinearity |
| `se1_gap` | `GlobalAveragePooling1D` | `(None, 32)` | 0 | `res1_out_relu` | Temporal squeeze |
| `se1_fc1` | `Dense(8, relu)` | `(None, 8)` | 264 | `se1_gap` | Bottleneck (`r = 4`) |
| `se1_fc2` | `Dense(32, sigmoid)` | `(None, 32)` | 288 | `se1_fc1` | Per-channel attention weights |
| `se1_reshape` | `Reshape((1, 32))` | `(None, 1, 32)` | 0 | `se1_fc2` | Broadcast alignment |
| `se1_scale` | `Multiply` | `(None, 201, 32)` | 0 | `res1_out_relu`, `se1_reshape` | Channel recalibration |
| `pool1` | `MaxPooling1D(pool_size=2)` | `(None, 100, 32)` | 0 | `se1_scale` | 2x temporal downsampling |
| `res2_conv1` | `Conv1D(64, k=3, same, no bias)` | `(None, 100, 64)` | 6,144 | `pool1` | Residual Block 2, conv 1 |
| `res2_bn1` | `BatchNormalization` | `(None, 100, 64)` | 256 | `res2_conv1` | 128 trainable, 128 non-trainable |
| `res2_relu1` | `Activation('relu')` | `(None, 100, 64)` | 0 | `res2_bn1` | Intermediate activation |
| `res2_conv2` | `Conv1D(64, k=3, same, no bias)` | `(None, 100, 64)` | 12,288 | `res2_relu1` | Residual Block 2, conv 2 |
| `res2_bn2` | `BatchNormalization` | `(None, 100, 64)` | 256 | `res2_conv2` | 128 trainable, 128 non-trainable |
| `res2_proj_conv` | `Conv1D(64, k=1, same, no bias)` | `(None, 100, 64)` | 2,048 | `pool1` | **1x1 projection shortcut** |
| `res2_proj_bn` | `BatchNormalization` | `(None, 100, 64)` | 256 | `res2_proj_conv` | 128 trainable, 128 non-trainable |
| `res2_add` | `Add` | `(None, 100, 64)` | 0 | `res2_bn2`, `res2_proj_bn` | Dimension-matched residual fusion |
| `res2_out_relu` | `Activation('relu')` | `(None, 100, 64)` | 0 | `res2_add` | Post-addition nonlinearity |
| `se2_gap` | `GlobalAveragePooling1D` | `(None, 64)` | 0 | `res2_out_relu` | Temporal squeeze |
| `se2_fc1` | `Dense(16, relu)` | `(None, 16)` | 1,040 | `se2_gap` | Bottleneck (`r = 4`) |
| `se2_fc2` | `Dense(64, sigmoid)` | `(None, 64)` | 1,088 | `se2_fc1` | Per-channel attention weights |
| `se2_reshape` | `Reshape((1, 64))` | `(None, 1, 64)` | 0 | `se2_fc2` | Broadcast alignment |
| `se2_scale` | `Multiply` | `(None, 100, 64)` | 0 | `res2_out_relu`, `se2_reshape` | Channel recalibration |
| `pool2` | `MaxPooling1D(pool_size=2)` | `(None, 50, 64)` | 0 | `se2_scale` | 2x temporal downsampling |
| `global_avg_pool` | `GlobalAveragePooling1D` | `(None, 64)` | 0 | `pool2` | Global temporal aggregation |
| `dense_1` | `Dense(32, relu)` | `(None, 32)` | 2,080 | `global_avg_pool` | Compact representation head |
| `dropout` | `Dropout(0.3)` | `(None, 32)` | 0 | `dense_1` | Regularization against overfitting |
| `output_prob` | `Dense(1, sigmoid)` | `(None, 1)` | 33 | `dropout` | Planet Candidate probability |

**Summary Counts:**
- **Total parameters:** `36,825` (`143.85 KB` float32 weights)
- **Trainable parameters:** `36,249`
- **Non-trainable parameters (`BatchNormalization` moving stats):** `576`

---

## 3. Orthogonal Ablation Compatibility

Both structural enhancements are independently toggleable in `build_proposed_model()` and `build_proposed_model_from_config()` while keeping every tensor shape (`(201, 32) -> (100, 32) -> (100, 64) -> (50, 64) -> (64,) -> (1,)`) identical across variants:

| Ablation Variant | `use_residual` | `use_se` | Total Params | Trainable Params | Non-Trainable Params | Structural Change |
|---|---:|---:|---:|---:|---:|---|
| **Variant A (Full Model)** | `True` | `True` | `36,825` | `36,249` | `576` | Full Residual + SE architecture |
| **Variant B (w/o SE)** | `True` | `False` | `34,145` | `33,569` | `576` | Removes `se1_*` (`552`) + `se2_*` (`2,128`) = `-2,680` params |
| **Variant C (w/o Residual)** | `False` | `True` | `34,521` | `34,073` | `448` | Removes identity skip (`0`) + `res2_proj_*` (`2,304` incl. `128` BN non-trainable) |
| **Variant D (w/o Focal Loss)** | `True` | `True` | `36,825` | `36,249` | `576` | Identical architecture; loss switched to Balanced Weighted BCE |

---

## 4. Serialization & Hardware Suitability Notes

- **Zero `Lambda` layers:** All operations (`Conv1D`, `BatchNormalization`, `Activation`, `Add`, `MaxPooling1D`, `GlobalAveragePooling1D`, `Dense`, `Reshape`, `Multiply`, `Dropout`) use built-in Keras layers so `.keras` models reload reliably with `safe_mode=True` even in minimal inference environments.
- **Registered Custom Loss:** `BinaryFocalLoss` is decorated with `@tf.keras.utils.register_keras_serializable(package="ExoDetect", name="BinaryFocalLoss")` and implements `get_config()`, allowing full `.keras` save/reload in fresh Python processes.
- **CPU Budget:** At `36,825` total parameters (~2.9x the `12,609`-param Week 1 `1D CNN` baseline), the architecture stays lightweight for CPU-only execution (AMD Ryzen 5 7430U, ~7.4 GB RAM).
