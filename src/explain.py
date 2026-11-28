"""Visual forensic explainability utilities: Grad-CAM and ViT attention rollout."""

import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, x: torch.Tensor, cls: int) -> np.ndarray:
    """Compute normalized Grad-CAM heatmap on the EfficientNet-B0 final conv layer."""
    state = {}

    def forward_hook(_module, _inputs, output):
        state["act"] = output
        output.register_hook(lambda grad: state.__setitem__("grad", grad))

    hook = model.cnn.bn2.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            out = model(x)
            out[0, cls].backward()
        weights = state["grad"].detach().mean((2, 3), keepdim=True)
        activations = state["act"].detach()
        cam = F.relu((weights * activations).sum(1, keepdim=True))
    finally:
        hook.remove()
        state.clear()
        model.zero_grad(set_to_none=True)

    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[
        0, 0
    ]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).cpu().numpy()


def vit_rollout(model, x: torch.Tensor) -> np.ndarray:
    """Compute normalized attention rollout map across all ViT-Tiny transformer blocks."""
    attentions, hooks = [], []
    for block in model.vit.blocks:
        block.attn.fused_attn = False
        hooks.append(
            block.attn.attn_drop.register_forward_hook(
                lambda _m, _i, out: attentions.append(out.detach())
            )
        )
    try:
        with torch.no_grad():
            model(x)
    finally:
        for hook in hooks:
            hook.remove()

    tokens = attentions[0].shape[-1]
    rollout = torch.eye(tokens)
    for attn in attentions:
        attn_mean = attn.mean(1)[0] + torch.eye(tokens)
        attn_mean = attn_mean / attn_mean.sum(-1, keepdim=True)
        rollout = attn_mean @ rollout
    attentions.clear()

    side = int((tokens - 1) ** 0.5)
    mask = rollout[0, 1:].reshape(1, 1, side, side)
    mask = F.interpolate(mask, size=x.shape[-2:], mode="bilinear", align_corners=False)[
        0, 0
    ]
    mask = mask - mask.min()
    return (mask / (mask.max() + 1e-8)).numpy()


def jet_colormap(values: np.ndarray) -> np.ndarray:
    """Map [0, 1] scalar heatmap array to RGB Jet colors."""
    r = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def overlay(img_hwc: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend normalized HWC image in [0, 1] with a normalized [0, 1] heatmap."""
    return np.clip((1 - alpha) * img_hwc + alpha * jet_colormap(heatmap), 0, 1)
