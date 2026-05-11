import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image

import config
from src.model import SignCNN


# ── Preprocessing (matches eval transform, no augmentation) ───────────────────
_transform = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

# Region-of-interest box drawn on the live frame (pixels, top-left to bottom-right)
ROI_TOP_LEFT     = (100, 100)
ROI_BOTTOM_RIGHT = (400, 400)
ROI_COLOR        = (0, 255, 0)  # green


def load_model(checkpoint_path: str, device: torch.device) -> SignCNN:
    model = SignCNN().to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def preprocess_frame(frame_bgr: np.ndarray) -> torch.Tensor:
    x1, y1 = ROI_TOP_LEFT
    x2, y2 = ROI_BOTTOM_RIGHT
    roi = frame_bgr[y1:y2, x1:x2]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(roi_rgb)
    return _transform(pil_img).unsqueeze(0)  # (1, C, H, W)


def predict(checkpoint_path: str = config.BEST_CHECKPOINT) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(checkpoint_path, device)
    print(f"Model loaded from {checkpoint_path}")
    print("Press 'q' to quit.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam (device 0).")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Draw ROI rectangle
        cv2.rectangle(frame, ROI_TOP_LEFT, ROI_BOTTOM_RIGHT, ROI_COLOR, 2)
        cv2.putText(frame, "Place hand here", (ROI_TOP_LEFT[0], ROI_TOP_LEFT[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ROI_COLOR, 2)

        # Inference
        tensor = preprocess_frame(frame).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1)
            conf, pred_idx = probs.max(dim=1)

        label = config.CLASSES[pred_idx.item()]
        confidence = conf.item()

        # Overlay prediction
        text = f"{label}  ({confidence*100:.1f}%)"
        cv2.putText(frame, text, (ROI_TOP_LEFT[0], ROI_BOTTOM_RIGHT[1] + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)

        cv2.imshow("ASL Live Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=config.BEST_CHECKPOINT,
                        help="Path to .pth checkpoint file")
    args = parser.parse_args()
    predict(args.checkpoint)
