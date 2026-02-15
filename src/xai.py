"""Explainability helpers for HW4 Part 6."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.inspection import permutation_importance


def disable_inplace_activations(model: torch.nn.Module) -> int:
    """
    Turn off inplace behavior for common activation layers.

    Backward hooks used by Grad-CAM can fail when activations run inplace.
    """
    changed = 0
    for module in model.modules():
        if isinstance(module, (nn.ReLU, nn.LeakyReLU, nn.ELU, nn.SELU, nn.CELU, nn.Hardswish)):
            if hasattr(module, "inplace") and module.inplace:
                module.inplace = False
                changed += 1
    return changed


class GradCAM:
    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module,
        auto_fix_inplace: bool = True,
    ):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.handles = []
        if auto_fix_inplace:
            disable_inplace_activations(self.model)
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_, __, output):
            self.activations = output.detach()

        def backward_hook(_, grad_in, grad_out):
            # grad_out[0] is dL/d(activation)
            self.gradients = grad_out[0].detach()

        self.handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self.handles:
            h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[:, class_idx].sum()
        score.backward()

        # Global-average-pool gradients over spatial dimensions.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam


def plot_gradcam_overlay(image: np.ndarray, heatmap: np.ndarray, title: str = "Grad-CAM") -> None:
    plt.figure(figsize=(4, 4))
    plt.imshow(image, cmap="gray")
    plt.imshow(heatmap, cmap="jet", alpha=0.45)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


@torch.no_grad()
def collect_predictions(model, dataloader, device: torch.device):
    model.eval()
    all_images = []
    all_labels = []
    all_preds = []
    for images, labels in dataloader:
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu()
        all_images.append(images.cpu())
        all_labels.append(labels.cpu())
        all_preds.append(preds)
    return (
        torch.cat(all_images, dim=0),
        torch.cat(all_labels, dim=0),
        torch.cat(all_preds, dim=0),
    )


def misclassified_indices(labels: torch.Tensor, preds: torch.Tensor) -> np.ndarray:
    return (labels != preds).nonzero(as_tuple=False).squeeze(1).cpu().numpy()


def run_shap_tabular(model, X_background, X_explain):
    try:
        import shap
    except Exception as exc:
        raise ImportError("Install shap to run SHAP explanations.") from exc

    explainer = shap.Explainer(model.predict_proba, X_background)
    values = explainer(X_explain)
    return explainer, values


def run_lime_tabular(model, X_train, X_explain, feature_names, class_names):
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except Exception as exc:
        raise ImportError("Install lime to run LIME explanations.") from exc

    explainer = LimeTabularExplainer(
        np.asarray(X_train),
        feature_names=list(feature_names),
        class_names=[str(c) for c in class_names],
        discretize_continuous=True,
        mode="classification",
    )
    explanation = explainer.explain_instance(np.asarray(X_explain), model.predict_proba, num_features=8)
    return explainer, explanation


def run_lime_image(model_predict_fn, image: np.ndarray, class_idx: int):
    try:
        from lime import lime_image
        from skimage.segmentation import mark_boundaries
    except Exception as exc:
        raise ImportError("Install lime and scikit-image for image LIME.") from exc

    explainer = lime_image.LimeImageExplainer()
    exp = explainer.explain_instance(image, model_predict_fn, top_labels=5, hide_color=0, num_samples=1000)
    temp, mask = exp.get_image_and_mask(class_idx, positive_only=True, num_features=8, hide_rest=False)
    vis = mark_boundaries(temp / 255.0 if temp.max() > 1 else temp, mask)
    return exp, vis


@dataclass
class ImportanceResult:
    importances_mean: np.ndarray
    importances_std: np.ndarray
    feature_names: list[str]


def compute_permutation_importance(model, X_test, y_test, feature_names: list[str], n_repeats: int = 8):
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=42,
        scoring="f1_macro",
    )
    return ImportanceResult(
        importances_mean=result.importances_mean,
        importances_std=result.importances_std,
        feature_names=feature_names,
    )


def run_eli5_weights(model, feature_names):
    try:
        import eli5
    except Exception as exc:
        raise ImportError("Install eli5 to use ELI5 explainers.") from exc
    return eli5.explain_weights_df(model, feature_names=feature_names)


def plot_feature_importance(feature_names: list[str], values: np.ndarray, top_k: int = 15):
    order = np.argsort(values)[::-1][:top_k]
    plt.figure(figsize=(7, 4))
    plt.barh(np.array(feature_names)[order][::-1], np.array(values)[order][::-1])
    plt.title("Feature Importance (Top)")
    plt.tight_layout()
    plt.show()
