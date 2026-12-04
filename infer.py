"""Real-time road semantic segmentation inference on dashcam video or images."""

import argparse
import os
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm

from autopilot_utils import build_model, overlay_mask, preprocess_frame

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_trained_model(weights_path, device):
    """Load the U-Net ResNet34 model weights onto the target device."""
    model = build_model(encoder_name="resnet34", encoder_weights=None)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model


def predict_frame(model, frame_bgr, device, alpha=0.45):
    """Run segmentation on a single BGR frame and return the RGB/BGR overlay and FPS."""
    start_time = time.time()
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = preprocess_frame(frame_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    overlay_rgb = overlay_mask(frame_rgb, pred_mask, alpha=alpha)
    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    fps = 1.0 / (time.time() - start_time + 1e-6)
    return overlay_bgr, fps


def draw_fps_hud(frame_bgr, fps):
    """Render the live Autopilot FPS badge onto the top-left corner."""
    cv2.rectangle(frame_bgr, (15, 15), (270, 65), (0, 0, 0), -1)
    cv2.putText(
        frame_bgr,
        f"Autopilot FPS: {fps:.1f}",
        (25, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 102),
        2,
        cv2.LINE_AA,
    )


def run_image_inference(model, image_path, output_path, device, alpha):
    """Run segmentation on a single image file and write the overlay output."""
    frame_bgr = cv2.imread(image_path)
    if frame_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    overlay_bgr, fps = predict_frame(model, frame_bgr, device, alpha=alpha)
    cv2.imwrite(output_path, overlay_bgr)
    print(f"Saved segmented image to {output_path} ({fps:.1f} FPS)")


def run_video_inference(model, source, output_path, device, alpha, show):
    """Run frame-by-frame segmentation on a video file or webcam stream."""
    cap_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video loaded: {orig_w}x{orig_h} @ {video_fps:.1f} FPS")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, video_fps, (orig_w, orig_h))
    fps_list = []

    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="Autopilot Inference")
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            overlay_bgr, fps = predict_frame(model, frame_bgr, device, alpha=alpha)
            fps_list.append(fps)
            draw_fps_hud(overlay_bgr, fps)
            writer.write(overlay_bgr)
            pbar.update(1)

            if show:
                cv2.imshow("Mini Tesla Autopilot", overlay_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        pbar.close()
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    if fps_list:
        print(f"Done! Average Inference Speed: {np.mean(fps_list):.1f} FPS -> {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run Mini Tesla Autopilot road segmentation")
    parser.add_argument(
        "--weights", default="best_autopilot_model.pth", help="Path to trained .pth weights"
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Input dashcam video path, image path, or webcam index (e.g. 0)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path (defaults to autopilot_output.mp4 or autopilot_output.png)",
    )
    parser.add_argument("--alpha", type=float, default=0.45, help="Overlay transparency (0-1)")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV preview window")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_trained_model(args.weights, device)
    ext = os.path.splitext(args.source)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        out_path = args.output or "autopilot_output.png"
        run_image_inference(model, args.source, out_path, device, args.alpha)
    else:
        out_path = args.output or "autopilot_output.mp4"
        run_video_inference(model, args.source, out_path, device, args.alpha, args.show)


if __name__ == "__main__":
    main()
