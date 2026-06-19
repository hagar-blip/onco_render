import cv2
import numpy as np
from app.services.cloudinary_service import upload_image
from app.services.segmentation_overlay import create_overlay


def process_segmentation(mask, original_image=None):

    mask = np.array(mask)

    mask_img = (mask * 255).astype(np.uint8)

    total_pixels = mask_img.size
    tumor_pixels = np.sum(mask > 0)

    tumor_percentage = round((tumor_pixels / total_pixels) * 100, 2)

    pixel_to_cm_ratio = 0.01
    tumor_area_cm2 = round(tumor_pixels * pixel_to_cm_ratio, 2)

    # save temp
    temp_path = "temp_mask.png"
    cv2.imwrite(temp_path, mask_img)

    mask_url = upload_image(open(temp_path, "rb"), "oncovision/masks")

    # overlay_url = None
    if original_image is not None:
        overlay_url = create_overlay(temp_path, mask)

    return {
        "mask_url": mask_url,
        "overlay_url": overlay_url,
        "tumor_percentage": tumor_percentage,
        "tumor_area_cm2": tumor_area_cm2
    }