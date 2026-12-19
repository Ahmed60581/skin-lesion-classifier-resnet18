"""Single-image inference: answer, score, one-sentence explanation and Grad-CAM."""

from __future__ import annotations

import argparse
import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image
from torch import nn

from src.data import CLASS_NAMES, MEAN, STD
from src.model import load_checkpoint

DISCLAIMER = (
    "Trained only on HAM10000 dermoscopic images. A photo taken with a phone, "
    "a different camera or a different population is outside that distribution, so the score is not reliable there."
)


@dataclass
class Prediction:
    """One image's answer, with the heat map that produced it."""

    answer: str
    score: float
    threshold: float
    explanation: str
    heatmap: Image.Image
    overlay: Image.Image


class GradCAM:
    """Grad-CAM on the last convolutional block of the ResNet trunk."""

    def __init__(self, model: nn.Module, layer: nn.Module | None = None) -> None:
        self.model = model
        self.layer = layer if layer is not None else model.layer4[-1]
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.layer.register_forward_hook(self._capture_activations)
        self.layer.register_full_backward_hook(self._capture_gradients)

    def _capture_activations(self, _module, _inputs, output) -> None:
        self.activations = output.detach()

    def _capture_gradients(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(self, tensor: torch.Tensor) -> np.ndarray:
        """Return a 0-1 heat map at the input's spatial size."""
        self.model.zero_grad(set_to_none=True)
        logit = self.model(tensor).squeeze(1)
        logit.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1)).squeeze(0)
        cam = cam - cam.min()
        cam = cam / cam.max().clamp(min=1e-8)
        resized = nn.functional.interpolate(cam[None, None], size=tensor.shape[-2:], mode="bilinear", align_corners=False)
        return resized.squeeze().cpu().numpy()


class Predictor:
    """Loads a checkpoint once and answers single images."""

    def __init__(self, checkpoint: Path | str, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, meta = load_checkpoint(checkpoint, self.device)
        self.threshold = float(meta.get("threshold", 0.5))
        self.img_size = int(meta.get("img_size", 224))
        self.class_names = tuple(meta.get("class_names", CLASS_NAMES))
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.cam = GradCAM(self.model)

    def _prepare(self, image: Image.Image) -> torch.Tensor:
        resized = image.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        tensor = (tensor - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
        return tensor.unsqueeze(0).to(self.device)

    def predict(self, image: Image.Image | str | Path) -> Prediction:
        """Answer one image and build its heat map overlay."""
        source = Image.open(image) if isinstance(image, (str, Path)) else image
        original = source.convert("RGB")
        tensor = self._prepare(original).requires_grad_(True)
        self.model.eval()
        cam = self.cam(tensor)
        with torch.no_grad():
            score = float(torch.sigmoid(self.model(tensor).squeeze()).item())
        answer = self.class_names[1] if score >= self.threshold else self.class_names[0]
        heatmap = Image.fromarray((cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)).resize(original.size, Image.BILINEAR)
        overlay = Image.blend(original, heatmap, alpha=0.45)
        explanation = (
            f"The model put {score:.1%} probability on malignant, "
            f"{'above' if score >= self.threshold else 'below'} the {self.threshold:.2f} threshold tuned on validation, "
            f"so it answers {answer}."
        )
        return Prediction(answer, round(score, 4), self.threshold, explanation, heatmap, overlay)


def to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def main() -> None:
    """Command line entry point: python -m src.predict --image path.jpg."""
    parser = argparse.ArgumentParser(description="Answer one dermoscopic image.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/resnet18_ham10000.pt")
    parser.add_argument("--out", default="", help="optional path for the heat map overlay")
    args = parser.parse_args()
    prediction = Predictor(args.checkpoint).predict(args.image)
    if args.out:
        prediction.overlay.save(args.out)
    print(
        json.dumps(
            {
                "answer": prediction.answer,
                "score": prediction.score,
                "threshold": prediction.threshold,
                "explanation": prediction.explanation,
                "heatmap_path": args.out or None,
                "disclaimer": DISCLAIMER,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
