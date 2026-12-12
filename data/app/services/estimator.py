from pathlib import Path
import os
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

BASE = Path(__file__).resolve().parents[2]
CUSTOM_PATH = BASE / os.getenv("CUSTOM_MODEL_PATH", "models/custom_age_resnet18.pt")

class ImageError(Exception): pass
class ModelUnavailable(Exception): pass

class AgeEstimator:
    def __init__(self):
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._custom = None
        self._custom_error = None
        self._load_custom()

    def _load_custom(self):
        if not CUSTOM_PATH.exists():
            return
        try:
            import torch
            from training.model import AgeResNet18
            model = AgeResNet18(pretrained=False)
            state = torch.load(CUSTOM_PATH, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            self._custom = model
        except Exception as exc:
            self._custom_error = str(exc)

    def health(self):
        try:
            import deepface
            deepface_ready = True
        except Exception:
            deepface_ready = False
        return {
            "status": "ok",
            "face_detector": "OpenCV Haar Cascade",
            "pretrained_estimator_package_installed": deepface_ready,
            "custom_model_loaded": self._custom is not None,
            "custom_model_path": str(CUSTOM_PATH.relative_to(BASE)),
            "custom_model_error": self._custom_error,
            "note": "Package availability does not guarantee model weights are downloaded."
        }

    def _pretrained_age(self, face_rgb):
        try:
            from deepface import DeepFace
            result = DeepFace.analyze(
                img_path=face_rgb, actions=["age"], detector_backend="skip",
                enforce_detection=False, silent=True
            )
            if isinstance(result, list):
                result = result[0]
            return float(result["age"])
        except Exception as exc:
            raise ModelUnavailable(
                "Pre-trained age model is not ready. Check internet access and DeepFace/TensorFlow installation, "
                "then retry. Details: " + str(exc)[:240]
            )

    def _custom_age(self, face_rgb):
        import torch
        from torchvision import transforms
        image = Image.fromarray(face_rgb).resize((224, 224))
        tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])(image).unsqueeze(0)
        with torch.no_grad():
            prediction = self._custom(tensor).item()
        return float(np.clip(prediction, 0, 100))

    @staticmethod
    def _band(age):
        if age < 13: return "Child"
        if age < 20: return "Teen"
        if age < 30: return "Young Adult"
        if age < 45: return "Adult"
        if age < 60: return "Middle-aged Adult"
        return "Older Adult"

    def analyze(self, raw):
        try:
            pil = Image.open(BytesIO(raw)).convert("RGB")
            if pil.width < 80 or pil.height < 80:
                raise ImageError("Image is too small. Use an image at least 80 × 80 pixels.")
            rgb = np.asarray(pil)
        except ImageError:
            raise
        except Exception:
            raise ImageError("The file could not be decoded as an image.")

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) == 0:
            raise ImageError("No face detected. Try a clear, front-facing image with good lighting.")

        results = []
        for (x, y, w, h) in faces[:10]:
            # Small padding helps retain facial context without including too much background.
            pad_x, pad_y = int(w * .12), int(h * .12)
            x1, y1 = max(0, x-pad_x), max(0, y-pad_y)
            x2, y2 = min(rgb.shape[1], x+w+pad_x), min(rgb.shape[0], y+h+pad_y)
            face = rgb[y1:y2, x1:x2]
            pretrained = self._pretrained_age(cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
            custom = self._custom_age(face) if self._custom is not None else None
            if custom is not None:
                weight = float(os.getenv("HYBRID_WEIGHT_PRETRAINED", "0.5"))
                weight = min(1.0, max(0.0, weight))
                age = weight * pretrained + (1-weight) * custom
                mode = "Hybrid (pre-trained + custom)"
                agreement = abs(pretrained - custom)
            else:
                age = pretrained
                mode = "Pre-trained only (custom model not trained yet)"
                agreement = None
            age = float(np.clip(age, 0, 100))
            # This is a heuristic display range, NOT a calibrated confidence interval.
            spread = max(3, min(10, round((agreement or 0) * .25 + 4)))
            results.append({
                "box": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
                "estimated_age": round(age, 1),
                "display_range": [max(0, round(age-spread)), min(100, round(age+spread))],
                "age_group": self._band(age),
                "model_mode": mode,
                "model_agreement_difference_years": round(agreement, 1) if agreement is not None else None,
                "pretrained_estimate": round(pretrained, 1),
                "custom_estimate": round(custom, 1) if custom is not None else None
            })
        return {
            "faces_detected": len(results),
            "results": results,
            "privacy": "Image processed in memory; this application does not save uploaded images.",
            "disclaimer": "Visual age estimates can be substantially wrong. The displayed range is illustrative, not calibrated confidence."
        }
