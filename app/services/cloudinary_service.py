import cloudinary
import cloudinary.uploader

from app.core.config import settings


cloudinary.config(
    cloud_name=settings.CLOUDINARY_CLOUD_NAME,
    api_key=settings.CLOUDINARY_API_KEY,
    api_secret=settings.CLOUDINARY_API_SECRET,
    secure=True
)

def upload_image(file, folder: str):
    """
    Upload image to Cloudinary
    and return the image URL
    """

    result = cloudinary.uploader.upload(
        file,
        folder=folder,
        resource_type="image"
    )

    return result["secure_url"]

def delete_image(public_id: str):
    """
    Delete image from Cloudinary
    """

    return cloudinary.uploader.destroy(public_id)