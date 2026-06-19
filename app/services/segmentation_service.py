import torch
import torch.nn as nn
import numpy as np

from PIL import Image
from io import BytesIO
from torchvision import transforms

from app.services.segmentation_postprocess import process_segmentation


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


MODEL_PATH = (
    "app/ai_models/breast/unet_breast_model.pth"
)


# =========================
# U-Net Architecture
# =========================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.inc = DoubleConv(3, 64)

        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(64, 128)
        )

        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(128, 256)
        )

        self.down3 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(256, 512)
        )

        self.bottle = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(512, 1024)
        )


        self.up1 = nn.ConvTranspose2d(
            1024,
            512,
            kernel_size=2,
            stride=2
        )

        self.conv_up1 = DoubleConv(
            1024,
            512
        )


        self.up2 = nn.ConvTranspose2d(
            512,
            256,
            kernel_size=2,
            stride=2
        )

        self.conv_up2 = DoubleConv(
            512,
            256
        )


        self.up3 = nn.ConvTranspose2d(
            256,
            128,
            kernel_size=2,
            stride=2
        )

        self.conv_up3 = DoubleConv(
            256,
            128
        )


        self.up4 = nn.ConvTranspose2d(
            128,
            64,
            kernel_size=2,
            stride=2
        )

        self.conv_up4 = DoubleConv(
            128,
            64
        )


        self.outc = nn.Conv2d(
            64,
            1,
            kernel_size=1
        )


    def forward(self, x):

        x1 = self.inc(x)

        x2 = self.down1(x1)

        x3 = self.down2(x2)

        x4 = self.down3(x3)

        xb = self.bottle(x4)


        x = self.up1(xb)
        x = torch.cat([x, x4], dim=1)
        x = self.conv_up1(x)


        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.conv_up2(x)


        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv_up3(x)


        x = self.up4(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv_up4(x)


        x = self.outc(x)

        return torch.sigmoid(x)


# =========================
# Load Model Once
# =========================

model = UNet()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)

model.eval()


# =========================
# Image Transform
# =========================

transform = transforms.Compose([
    transforms.Resize(
        (256, 256)
    ),
    transforms.ToTensor()
])


# =========================
# Segmentation Function
# =========================

def segment_tumor(
    image_bytes: bytes,
    original_image=None
):

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")


    tensor = transform(image)

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(DEVICE)


    with torch.no_grad():

        output = model(tensor)

        mask = (
            output > 0.5
        ).float()


    mask = (
        mask.squeeze()
        .cpu()
        .numpy()
        .astype(np.uint8)
    )


    result = process_segmentation(
        mask,
        original_image
    )


    return result