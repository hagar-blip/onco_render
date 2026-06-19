import cv2
import numpy as np
from app.services.cloudinary_service import upload_image


def create_overlay(original_image_path, mask, alpha=0.4):
    """
    Combine original image + segmentation mask overlay
    """

    # 1. Read original image
    image = cv2.imread(original_image_path)
    image = cv2.resize(image, (256, 256))

    # 2. Convert mask
    mask = np.array(mask)
    mask = (mask * 255).astype(np.uint8)
    mask = cv2.resize(mask, (256, 256))

    # 3. Create colored mask (red tumor overlay)
    colored_mask = np.zeros_like(image)
    colored_mask[:, :, 2] = mask  # Red channel

    # 4. Blend images
    overlay = cv2.addWeighted(image, 1, colored_mask, alpha, 0)

    # 5. Save temp file
    temp_path = "overlay.png"
    cv2.imwrite(temp_path, overlay)

    # 6. Upload to Cloudinary
    overlay_url = upload_image(
        open(temp_path, "rb"),
        "oncovision/segmentation-overlays"
    )

    return overlay_url