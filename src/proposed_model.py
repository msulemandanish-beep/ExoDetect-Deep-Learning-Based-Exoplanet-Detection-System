"""Proposed custom architecture for ExoDetect Week 2 (Lab Assignment 04).

Implements the compact Residual Squeeze-and-Excitation Attention 1D CNN
(`ExoDetect Residual SE-Attention CNN`) and numerically stable `BinaryFocalLoss`
registered for native Keras serialization and fresh-process reloading.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src import PROJECT_ROOT, load_config, resolve_path


@tf.keras.utils.register_keras_serializable(package="ExoDetect", name="BinaryFocalLoss")
class BinaryFocalLoss(tf.keras.losses.Loss):
    """Numerically stable binary focal loss for imbalanced transit classification.

    Applies class-balancing factor `alpha` and hard-example modulating factor
    `(1 - p_t)^gamma` to binary cross-entropy while clipping probabilities away
    from 0 and 1 to guarantee finite losses and gradients in float32.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | None = 0.75,
        from_logits: bool = False,
        reduction: str = "sum_over_batch_size",
        name: str = "binary_focal_loss",
    ) -> None:
        if float(gamma) < 0.0:
            raise ValueError(f"Focal loss gamma must be >= 0.0, got {gamma}.")
        if alpha is not None and not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"Focal loss alpha must be in [0.0, 1.0] or None, got {alpha}.")
        super().__init__(reduction=reduction, name=name)
        self.gamma = float(gamma)
        self.alpha = float(alpha) if alpha is not None else None
        self.from_logits = bool(from_logits)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_f = tf.cast(y_true, tf.float32)
        y_pred_f = tf.cast(y_pred, tf.float32)
        # Align label shape with model output (batch, 1) to avoid outer broadcasting.
        y_true_f = tf.reshape(y_true_f, tf.shape(y_pred_f))

        eps = tf.cast(tf.keras.backend.epsilon(), tf.float32)
        if self.from_logits:
            probs = tf.math.sigmoid(y_pred_f)
            probs = tf.clip_by_value(probs, eps, 1.0 - eps)
            log_p_pos = -tf.nn.softplus(-y_pred_f)
            log_p_neg = -tf.nn.softplus(y_pred_f)
            bce = -(y_true_f * log_p_pos + (1.0 - y_true_f) * log_p_neg)
        else:
            probs = tf.clip_by_value(y_pred_f, eps, 1.0 - eps)
            bce = -(
                y_true_f * tf.math.log(probs)
                + (1.0 - y_true_f) * tf.math.log(1.0 - probs)
            )

        p_t = y_true_f * probs + (1.0 - y_true_f) * (1.0 - probs)
        modulating_factor = tf.pow(tf.clip_by_value(1.0 - p_t, eps, 1.0), self.gamma)

        if self.alpha is not None:
            alpha_t = y_true_f * self.alpha + (1.0 - y_true_f) * (1.0 - self.alpha)
        else:
            alpha_t = 1.0

        focal = alpha_t * modulating_factor * bce
        return tf.reduce_mean(focal, axis=-1)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "gamma": self.gamma,
                "alpha": self.alpha,
                "from_logits": self.from_logits,
            }
        )
        return config


def build_focal_loss(cfg: dict[str, Any] | None = None) -> BinaryFocalLoss:
    """Construct BinaryFocalLoss using centralized configuration settings."""
    cfg = cfg or load_config()
    fl_cfg = cfg.get("focal_loss", {})
    return BinaryFocalLoss(
        gamma=float(fl_cfg.get("gamma", 2.0)),
        alpha=fl_cfg.get("alpha", 0.75),
        from_logits=bool(fl_cfg.get("from_logits", False)),
    )


def residual_conv_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: int,
    use_residual: bool = True,
    prefix: str = "res1",
) -> tf.Tensor:
    """Two-layer 1D residual block with BatchNorm and conditional projection skip."""
    branch = tf.keras.layers.Conv1D(
        filters=int(filters),
        kernel_size=int(kernel_size),
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{prefix}_conv1",
    )(x)
    branch = tf.keras.layers.BatchNormalization(name=f"{prefix}_bn1")(branch)
    branch = tf.keras.layers.Activation("relu", name=f"{prefix}_relu1")(branch)

    branch = tf.keras.layers.Conv1D(
        filters=int(filters),
        kernel_size=int(kernel_size),
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{prefix}_conv2",
    )(branch)
    branch = tf.keras.layers.BatchNormalization(name=f"{prefix}_bn2")(branch)

    if use_residual:
        in_channels = int(x.shape[-1])
        if in_channels != int(filters):
            shortcut = tf.keras.layers.Conv1D(
                filters=int(filters),
                kernel_size=1,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
                name=f"{prefix}_proj_conv",
            )(x)
            shortcut = tf.keras.layers.BatchNormalization(name=f"{prefix}_proj_bn")(shortcut)
        else:
            shortcut = x
        out = tf.keras.layers.Add(name=f"{prefix}_add")([branch, shortcut])
    else:
        out = branch

    return tf.keras.layers.Activation("relu", name=f"{prefix}_out_relu")(out)


def se_attention_block(
    x: tf.Tensor,
    se_ratio: int = 4,
    prefix: str = "se1",
) -> tf.Tensor:
    """Channel-wise Squeeze-and-Excitation attention block for 1D feature maps."""
    channels = int(x.shape[-1])
    bottleneck = max(channels // int(se_ratio), 4)

    squeeze = tf.keras.layers.GlobalAveragePooling1D(name=f"{prefix}_gap")(x)
    excite = tf.keras.layers.Dense(
        bottleneck,
        activation="relu",
        kernel_initializer="he_normal",
        name=f"{prefix}_fc1",
    )(squeeze)
    excite = tf.keras.layers.Dense(
        channels,
        activation="sigmoid",
        kernel_initializer="glorot_uniform",
        name=f"{prefix}_fc2",
    )(excite)
    scale = tf.keras.layers.Reshape((1, channels), name=f"{prefix}_reshape")(excite)
    return tf.keras.layers.Multiply(name=f"{prefix}_scale")([x, scale])


def build_proposed_model(
    input_shape: tuple[int, int] = (201, 1),
    stem_filters: int = 32,
    stem_kernel_size: int = 5,
    block_filters: Sequence[int] = (32, 64),
    block_kernel_sizes: Sequence[int] = (5, 3),
    pool_size: int = 2,
    se_ratio: int = 4,
    dense_units: int = 32,
    dropout: float = 0.3,
    use_residual: bool = True,
    use_se: bool = True,
    name: str | None = None,
) -> tf.keras.Model:
    """Build the Residual SE-Attention 1D CNN mapping (batch, 201, 1) to P(PC)."""
    if len(block_filters) == 0 or len(block_filters) != len(block_kernel_sizes):
        raise ValueError(
            "block_filters and block_kernel_sizes must be non-empty sequences of equal length."
        )

    model_name = name or (
        "exodetect_res_se_cnn"
        if (use_residual and use_se)
        else (
            "exodetect_res_cnn_no_se"
            if use_residual
            else ("exodetect_se_cnn_no_res" if use_se else "exodetect_plain_deep_cnn")
        )
    )

    inputs = tf.keras.Input(shape=input_shape, dtype="float32", name="local_view")
    x = tf.keras.layers.Conv1D(
        filters=int(stem_filters),
        kernel_size=int(stem_kernel_size),
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name="stem_conv",
    )(inputs)
    x = tf.keras.layers.BatchNormalization(name="stem_bn")(x)
    x = tf.keras.layers.Activation("relu", name="stem_relu")(x)

    for stage_idx, (filters, k_size) in enumerate(zip(block_filters, block_kernel_sizes), start=1):
        x = residual_conv_block(
            x=x,
            filters=int(filters),
            kernel_size=int(k_size),
            use_residual=bool(use_residual),
            prefix=f"res{stage_idx}",
        )
        if use_se:
            x = se_attention_block(x=x, se_ratio=int(se_ratio), prefix=f"se{stage_idx}")
        x = tf.keras.layers.MaxPooling1D(pool_size=int(pool_size), name=f"pool{stage_idx}")(x)

    x = tf.keras.layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dense(
        int(dense_units),
        activation="relu",
        kernel_initializer="he_normal",
        name="dense_1",
    )(x)
    x = tf.keras.layers.Dropout(float(dropout), name="dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output_prob")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=model_name)


def build_proposed_model_from_config(
    cfg: dict[str, Any] | None = None,
    use_residual: bool | None = None,
    use_se: bool | None = None,
    name: str | None = None,
) -> tf.keras.Model:
    """Build the proposed model from config.yaml with optional ablation overrides."""
    cfg = cfg or load_config()
    p_cfg = dict(cfg.get("proposed_model", {}))
    input_shape = (
        int(cfg["data"]["input_length"]),
        int(cfg["data"]["num_channels"]),
    )
    return build_proposed_model(
        input_shape=input_shape,
        stem_filters=int(p_cfg.get("stem_filters", 32)),
        stem_kernel_size=int(p_cfg.get("stem_kernel_size", 5)),
        block_filters=tuple(int(v) for v in p_cfg.get("block_filters", (32, 64))),
        block_kernel_sizes=tuple(int(v) for v in p_cfg.get("block_kernel_sizes", (5, 3))),
        pool_size=int(p_cfg.get("pool_size", 2)),
        se_ratio=int(p_cfg.get("se_ratio", 4)),
        dense_units=int(p_cfg.get("dense_units", 32)),
        dropout=float(p_cfg.get("dropout", 0.3)),
        use_residual=bool(p_cfg.get("use_residual", True)) if use_residual is None else bool(use_residual),
        use_se=bool(p_cfg.get("use_se", True)) if use_se is None else bool(use_se),
        name=name or (p_cfg.get("name") if (use_residual is None and use_se is None) else None),
    )


def count_model_parameters(model: tf.keras.Model) -> dict[str, int]:
    """Return exact total, trainable, and non-trainable parameter counts."""
    trainable = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))
    non_trainable = int(sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights))
    return {
        "total_params": trainable + non_trainable,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
    }


def load_proposed_model(model_path: str | Path, compile_model: bool = True) -> tf.keras.Model:
    """Load a saved proposed or ablation .keras model with custom objects registered."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model file not found: {path}")
    return tf.keras.models.load_model(
        path,
        custom_objects={"BinaryFocalLoss": BinaryFocalLoss},
        compile=compile_model,
    )


def _format_shape(shape: Any) -> str:
    dims = [str(d) if d is not None else "None" for d in tuple(shape)]
    return f"({', '.join(dims)})"


def summarize_architecture(model: tf.keras.Model) -> dict[str, Any]:
    """Extract live layer output shapes and parameter breakdowns from a Keras model."""
    layers_info: list[dict[str, Any]] = []
    for layer in model.layers:
        out_shape = getattr(layer, "output", None)
        shape_tuple = tuple(out_shape.shape) if out_shape is not None else None
        layers_info.append(
            {
                "name": layer.name,
                "class_name": layer.__class__.__name__,
                "output_shape": shape_tuple,
                "output_shape_str": _format_shape(shape_tuple) if shape_tuple else "N/A",
                "params": int(layer.count_params()),
            }
        )
    params = count_model_parameters(model)
    return {
        "model_name": model.name,
        "input_shape": _format_shape(model.input_shape),
        "output_shape": _format_shape(model.output_shape),
        **params,
        "layers": layers_info,
    }


def _block_params(summary: dict[str, Any], prefixes: tuple[str, ...]) -> int:
    return sum(
        layer["params"]
        for layer in summary["layers"]
        if any(layer["name"].startswith(p) for p in prefixes)
    )


def _layer_shape_str(summary: dict[str, Any], layer_name: str) -> str:
    for layer in summary["layers"]:
        if layer["name"] == layer_name:
            return layer["output_shape_str"]
    raise KeyError(f"Layer '{layer_name}' not found in model '{summary['model_name']}'.")


def _draw_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str = "#1f2937",
    fontsize_title: float = 9.0,
    fontsize_sub: float = 7.8,
) -> None:
    box = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.16",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.35,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy + h * 0.19,
        title,
        ha="center",
        va="center",
        fontsize=fontsize_title,
        fontweight="bold",
        color="#111827",
        zorder=4,
    )
    ax.text(
        cx,
        cy - h * 0.18,
        subtitle,
        ha="center",
        va="center",
        fontsize=fontsize_sub,
        color="#374151",
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#1f2937",
    linestyle: str = "-",
    rad: float = 0.0,
    lw: float = 1.4,
) -> None:
    arrow = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linestyle=linestyle,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(arrow)


def save_architecture_diagram(
    model: tf.keras.Model,
    output_path: str | Path,
) -> Path:
    """Render a layer-verified architecture diagram with live tensor shapes."""
    summary = summarize_architecture(model)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    s_in = _layer_shape_str(summary, "local_view")
    s_stem = _layer_shape_str(summary, "stem_relu")
    s_res1 = _layer_shape_str(summary, "res1_out_relu")
    s_se1 = _layer_shape_str(summary, "se1_scale")
    s_se1_fc1 = _layer_shape_str(summary, "se1_fc1")
    s_pool1 = _layer_shape_str(summary, "pool1")
    s_res2 = _layer_shape_str(summary, "res2_out_relu")
    s_se2 = _layer_shape_str(summary, "se2_scale")
    s_se2_fc1 = _layer_shape_str(summary, "se2_fc1")
    s_pool2 = _layer_shape_str(summary, "pool2")
    s_gap = _layer_shape_str(summary, "global_avg_pool")
    s_dense1 = _layer_shape_str(summary, "dense_1")
    s_out = _layer_shape_str(summary, "output_prob")

    p_stem = _block_params(summary, ("stem_",))
    p_res1 = _block_params(summary, ("res1_",))
    p_se1 = _block_params(summary, ("se1_",))
    p_res2_main = _block_params(summary, ("res2_conv", "res2_bn"))
    p_res2_proj = _block_params(summary, ("res2_proj_",))
    p_se2 = _block_params(summary, ("se2_",))
    p_head = _block_params(summary, ("dense_1", "output_prob"))

    fig, ax = plt.subplots(figsize=(12.2, 11.4))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0.2, 13.8)
    ax.axis("off")

    cx = 4.25
    bw = 6.2
    bh = 0.74

    nodes = [
        (12.6, "Input: Kepler Local View (local_view)", f"Shape: {s_in} | float32", "#e2e8f0", "#475569"),
        (11.4, "Stem: Conv1D(32, k=5) + BatchNorm + ReLU", f"Out: {s_stem} | Params: {p_stem:,}", "#dbeafe", "#1d4ed8"),
        (10.0, "Residual Block 1: 2x [Conv1D(32, k=5) + BN] + Add", f"Out: {s_res1} | Params: {p_res1:,} (Identity Skip)", "#dcfce7", "#15803d"),
        (8.7, "SE Attention Block 1: GAP -> FC -> Sigmoid -> Multiply", f"Out: {s_se1} | Bottleneck: {s_se1_fc1} | Params: {p_se1:,}", "#fef3c7", "#b45309"),
        (7.5, "Temporal Downsampling: MaxPooling1D(pool_size=2)", f"Out: {s_pool1} | Params: 0", "#f3e8ff", "#7e22ce"),
        (6.0, "Residual Block 2: 2x [Conv1D(64, k=3) + BN] + Add", f"Out: {s_res2} | Main Branch Params: {p_res2_main:,}", "#dcfce7", "#15803d"),
        (4.7, "SE Attention Block 2: GAP -> FC -> Sigmoid -> Multiply", f"Out: {s_se2} | Bottleneck: {s_se2_fc1} | Params: {p_se2:,}", "#fef3c7", "#b45309"),
        (3.5, "Temporal Downsampling: MaxPooling1D(pool_size=2)", f"Out: {s_pool2} | Params: 0", "#f3e8ff", "#7e22ce"),
        (2.3, "Global Average Pooling 1D (global_avg_pool)", f"Out: {s_gap} | Temporal Feature Aggregation", "#e0f2fe", "#0369a1"),
        (1.1, "Head: Dense(32, ReLU) -> Dropout(0.3) -> Dense(1, Sigmoid)", f"Dense Out: {s_dense1} -> Final Out: {s_out} | Params: {p_head:,}", "#fee2e2", "#b91c1c"),
    ]

    for y, title, sub, fc, ec in nodes:
        _draw_box(ax, cx, y, bw, bh, title, sub, facecolor=fc, edgecolor=ec)

    for idx in range(len(nodes) - 1):
        y_top = nodes[idx][0] - bh / 2.0 - 0.06
        y_bot = nodes[idx + 1][0] + bh / 2.0 + 0.06
        _draw_arrow(ax, (cx, y_top), (cx, y_bot))

    right_cx = 10.2
    right_w = 3.9

    # Block 1 Identity Skip Connection callout
    _draw_box(
        ax,
        right_cx,
        10.7,
        right_w,
        0.78,
        "Identity Shortcut (res1_add)",
        f"Direct Bypass {s_stem} (0 Extra Params)",
        facecolor="#ecfdf5",
        edgecolor="#059669",
        fontsize_title=8.6,
        fontsize_sub=7.6,
    )
    _draw_arrow(ax, (cx + bw / 2.0 + 0.06, 11.2), (right_cx - right_w / 2.0 - 0.06, 10.86), color="#059669", linestyle="--", lw=1.5)
    _draw_arrow(ax, (right_cx - right_w / 2.0 - 0.06, 10.54), (cx + bw / 2.0 + 0.06, 10.1), color="#059669", linestyle="--", lw=1.5)

    # Block 2 Projection Shortcut callout
    _draw_box(
        ax,
        right_cx,
        6.75,
        right_w,
        0.84,
        "1x1 Projection Shortcut (res2_proj)",
        f"Conv1D(64, k=1) + BN | Params: {p_res2_proj:,}\nMatches Channels 32 -> 64",
        facecolor="#ecfdf5",
        edgecolor="#059669",
        fontsize_title=8.6,
        fontsize_sub=7.4,
    )
    _draw_arrow(ax, (cx + bw / 2.0 + 0.06, 7.35), (right_cx - right_w / 2.0 - 0.06, 6.92), color="#059669", linestyle="--", lw=1.5)
    _draw_arrow(ax, (right_cx - right_w / 2.0 - 0.06, 6.58), (cx + bw / 2.0 + 0.06, 6.08), color="#059669", linestyle="--", lw=1.5)

    # SE Mechanism callout placed horizontally aligned with SE Block 2 (zero crossing arrows)
    _draw_box(
        ax,
        right_cx,
        4.7,
        right_w,
        0.96,
        "Channel-Wise SE Mechanism (SE1 & SE2)",
        "1. GAP(steps) -> (batch, C)\n2. FC(C/4, ReLU) -> FC(C, Sigmoid)\n3. Recalibrate Channels via Multiply",
        facecolor="#fffbeb",
        edgecolor="#d97706",
        fontsize_title=8.5,
        fontsize_sub=7.4,
    )
    _draw_arrow(ax, (cx + bw / 2.0 + 0.06, 4.7), (right_cx - right_w / 2.0 - 0.06, 4.7), color="#d97706", linestyle=":", lw=1.5)

    # Parameter & Loss summary callout
    _draw_box(
        ax,
        right_cx,
        1.7,
        right_w,
        1.24,
        "Model & Training Summary",
        f"Total Params: {summary['total_params']:,}\n"
        f"Trainable: {summary['trainable_params']:,} | BN Non-Trainable: {summary['non_trainable_params']:,}\n"
        "Loss: BinaryFocalLoss(gamma=2.0, alpha=0.75)",
        facecolor="#f8fafc",
        edgecolor="#334155",
        fontsize_title=8.8,
        fontsize_sub=7.5,
    )

    ax.text(
        6.4,
        13.45,
        f"ExoDetect Proposed Architecture: {summary['model_name']} (Residual SE-Attention 1D CNN)",
        ha="center",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color="#0f172a",
    )

    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagram-only",
        action="store_true",
        help="Build the proposed model, print layer summary, and generate architecture diagram.",
    )
    args = parser.parse_args()

    cfg = load_config()
    model = build_proposed_model_from_config(cfg)
    loss_fn = build_focal_loss(cfg)
    summary = summarize_architecture(model)

    print(f"Model: {summary['model_name']}")
    print(f"Input shape: {summary['input_shape']} -> Output shape: {summary['output_shape']}")
    print(
        f"Total params: {summary['total_params']:,} "
        f"(trainable: {summary['trainable_params']:,}, "
        f"non-trainable: {summary['non_trainable_params']:,})"
    )
    print(f"Loss: {loss_fn.name}(gamma={loss_fn.gamma}, alpha={loss_fn.alpha})")

    figures_dir = resolve_path(cfg.get("outputs", {}).get("figures_dir", PROJECT_ROOT / "reports" / "figures"))
    diagram_path = save_architecture_diagram(model, figures_dir / "lab4_architecture.png")
    print(f"Saved architecture diagram: {diagram_path}")

    if not args.diagram_only:
        model.summary()


if __name__ == "__main__":
    main()
