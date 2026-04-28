from typing import Dict, List

import torch
from PIL import Image

from src.data.transforms import build_eval_transform
from src.models.backbones import build_classifier
from src.utils.config import load_config
from src.utils.io import load_json


class SingleClassifier:
    def __init__(
        self,
        checkpoint_path: str,
        class_map_path: str,
        backbone: str,
        image_size: int = 224,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        class_to_idx = load_json(class_map_path)
        self.idx_to_class = {int(v): k for k, v in class_to_idx.items()}
        num_classes = len(self.idx_to_class)

        self.model = build_classifier(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=False,
        )

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.transform = build_eval_transform(image_size=image_size)

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> Dict:
        x = self.transform(image).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)

        top_prob, top_idx = torch.topk(probs, k=min(top_k, probs.shape[1]), dim=1)
        top_predictions: List[Dict] = []
        for p, i in zip(top_prob[0].tolist(), top_idx[0].tolist()):
            top_predictions.append({"label": self.idx_to_class[int(i)], "confidence": float(p)})

        return {
            "label": self.idx_to_class[int(pred.item())],
            "confidence": float(conf.item()),
            "top_k": top_predictions,
        }


class PlantDiagnosisPipeline:
    def __init__(self, config_path: str = "configs/inference.yaml") -> None:
        cfg = load_config(config_path)

        device = cfg.get("device", "cpu")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.species_model = SingleClassifier(
            checkpoint_path=cfg["species"]["checkpoint_path"],
            class_map_path=cfg["species"]["class_map_path"],
            backbone=cfg["species"].get("backbone", "efficientnet_b0"),
            image_size=int(cfg["species"].get("image_size", 224)),
            device=device,
        )
        self.disease_model = SingleClassifier(
            checkpoint_path=cfg["disease"]["checkpoint_path"],
            class_map_path=cfg["disease"]["class_map_path"],
            backbone=cfg["disease"].get("backbone", "efficientnet_b0"),
            image_size=int(cfg["disease"].get("image_size", 224)),
            device=device,
        )

    def analyze(self, image: Image.Image) -> Dict:
        if image.mode != "RGB":
            image = image.convert("RGB")

        species_result = self.species_model.predict(image)
        disease_result = self.disease_model.predict(image)

        return {
            "species": species_result,
            "disease": disease_result,
        }
