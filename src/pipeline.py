def load_bird_detector(weights_path=OUT_DIR / "bird_detector" / "weights" / "best.pt") -> YOLO:
    """Load the trained bird object detection model."""
    return YOLO(str(weights_path))


def detect_and_crop_bird(model: YOLO, image_path: str | Path, pad_ratio: float = 0.05):
    """
    Detect the bird in an image and return:
      1. cropped_pil (PIL.Image): Cropped bird region with padding for Part D (Few-Shot).
      2. vis_bgr (np.ndarray): Annotated BGR image with bounding box for exam deliverable.
    """
    img_bgr = cv2.imread(str(image_path))
    h, w = img_bgr.shape[:2]

    res = model.predict(img_bgr, conf=0.25, verbose=False)[0]
    if len(res.boxes) == 0:
        # Lower confidence fallback for small or occluded birds
        res = model.predict(img_bgr, conf=0.05, verbose=False)[0]

    vis_bgr = res.plot()

    if len(res.boxes) > 0:
        # Select highest-confidence detection
        best_idx = int(res.boxes.conf.argmax().item())
        x1, y1, x2, y2 = res.boxes.xyxy[best_idx].cpu().numpy()

        # Apply slight padding to preserve fine-grained cues (beak tip, tail feathers)
        bw, bh = x2 - x1, y2 - y1
        x1 = max(0, int(x1 - bw * pad_ratio))
        y1 = max(0, int(y1 - bh * pad_ratio))
        x2 = min(w, int(x2 + bw * pad_ratio))
        y2 = min(h, int(y2 + bh * pad_ratio))
        crop_bgr = img_bgr[y1:y2, x1:x2]
    else:
        # Fallback to full image if no bird is detected to prevent pipeline crashes
        crop_bgr = img_bgr

    cropped_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    return cropped_pil, vis_bgr


# Quick test on one validation image
detector = load_bird_detector()
test_img_path = sorted((YOLO_DATA_DIR / "images" / "val").glob("*"))[0]
cropped_bird, vis_img = detect_and_crop_bird(detector, test_img_path)

fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
ax[0].set_title("Detection Visualization")
ax[0].axis("off")

ax[1].imshow(cropped_bird)
ax[1].set_title("Cropped Output for Part D")
ax[1].axis("off")
plt.tight_layout()
plt.show()


