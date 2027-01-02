import streamlit as st
import torch
import torch.nn as nn
import numpy as np

from PIL import Image
from pathlib import Path
from io import BytesIO
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage,
    Table,
    TableStyle
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NeuroFusion",
    layout="wide"
)

st.title("🧠 NeuroFusion")

st.subheader(
    "Deep Learning-Based Brain MRI "
    "Tumor Detection and Segmentation"
)

st.info(
    "Research prototype only. "
    "Not intended for clinical diagnosis."
)


# ==========================================
# U-NET MODEL
# ==========================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True)

        )

    def forward(self, x):

        return self.block(x)


class UNet(nn.Module):

    def __init__(self, num_classes=4):

        super().__init__()

        self.enc1 = ConvBlock(1, 16)
        self.enc2 = ConvBlock(16, 32)
        self.enc3 = ConvBlock(32, 64)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(64, 128)

        self.up3 = nn.ConvTranspose2d(
            128, 64, 2, stride=2
        )

        self.dec3 = ConvBlock(128, 64)

        self.up2 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )

        self.dec2 = ConvBlock(64, 32)

        self.up1 = nn.ConvTranspose2d(
            32, 16, 2, stride=2
        )

        self.dec1 = ConvBlock(32, 16)

        self.output = nn.Conv2d(
            16,
            num_classes,
            1
        )

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool(e1)
        )

        e3 = self.enc3(
            self.pool(e2)
        )

        b = self.bottleneck(
            self.pool(e3)
        )

        d3 = self.dec3(
            torch.cat(
                [self.up3(b), e3],
                dim=1
            )
        )

        d2 = self.dec2(
            torch.cat(
                [self.up2(d3), e2],
                dim=1
            )
        )

        d1 = self.dec1(
            torch.cat(
                [self.up1(d2), e1],
                dim=1
            )
        )

        return self.output(d1)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = UNet(num_classes=4)

    model_path = (
        Path(__file__).parent /
        "neurofusion_unet.pth"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            "Model checkpoint not found."
        )

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)

    model.eval()

    return model


try:

    model = load_model()

    st.success(
        "U-Net model loaded successfully!"
    )

except Exception as e:

    st.error(f"Model loading failed: {e}")

    st.stop()


# ==========================================
# PDF REPORT GENERATION
# ==========================================

def generate_pdf(
    original,
    mask,
    overlay,
    tumor_pixels,
    tumor_percentage
):

    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "NeuroFusion MRI Analysis Report",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Binary Brain MRI Tumor Segmentation",
            styles["Heading2"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Analysis Date: " +
            datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            ),
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 20))

    def convert_image(array):

        buffer = BytesIO()

        Image.fromarray(array).save(
            buffer,
            format="PNG"
        )

        buffer.seek(0)

        return buffer

    original_buffer = convert_image(original)

    mask_buffer = convert_image(mask)

    overlay_buffer = convert_image(overlay)

    content.append(
        Paragraph(
            "1. Original MRI Image",
            styles["Heading2"]
        )
    )

    content.append(
        PDFImage(
            original_buffer,
            width=3*inch,
            height=3*inch
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "2. Binary Tumor Segmentation Mask",
            styles["Heading2"]
        )
    )

    content.append(
        PDFImage(
            mask_buffer,
            width=3*inch,
            height=3*inch
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "3. MRI Tumor Overlay",
            styles["Heading2"]
        )
    )

    content.append(
        PDFImage(
            overlay_buffer,
            width=3*inch,
            height=3*inch
        )
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph(
            "4. Segmentation Statistics",
            styles["Heading2"]
        )
    )

    table_data = [
        ["Measurement", "Predicted Value"],
        ["Tumor Pixels", str(tumor_pixels)],
        [
            "Tumor Pixel Percentage",
            f"{tumor_percentage:.2f}%"
        ]
    ]

    table = Table(
        table_data,
        colWidths=[200, 200]
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.darkblue
            ),

            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                1,
                colors.black
            ),

            (
                "ALIGN",
                (0, 0),
                (-1, -1),
                "CENTER"
            ),

            (
                "PADDING",
                (0, 0),
                (-1, -1),
                8
            )
        ])
    )

    content.append(table)

    content.append(Spacer(1, 20))

    content.append(
        Paragraph(
            "5. Medical Disclaimer",
            styles["Heading2"]
        )
    )

    content.append(
        Paragraph(
            "This report contains experimental AI model "
            "predictions. Pixel measurements are not "
            "clinical tumour measurements or a medical "
            "diagnosis. This application is intended "
            "for academic research and educational "
            "purposes only.",
            styles["Normal"]
        )
    )

    document.build(content)

    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()


# ==========================================
# MRI IMAGE UPLOAD
# ==========================================

st.header("Upload Brain MRI")

uploaded_file = st.file_uploader(
    "Choose MRI image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    # Read MRI image

    image = Image.open(
        uploaded_file
    ).convert("L")

    image = image.resize((240, 240))

    img_array = np.array(
        image
    ).astype(np.float32)


    # Normalize image

    img_array = (
        (img_array - img_array.min()) /
        (
            img_array.max() -
            img_array.min() + 1e-8
        )
    )


    # Convert to tensor

    input_tensor = torch.tensor(
        img_array,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)


    # ======================================
    # MODEL PREDICTION
    # ======================================

    with torch.no_grad():

        prediction = model(input_tensor)

        predicted_classes = (
            torch.argmax(
                prediction,
                dim=1
            )
            .squeeze(0)
            .cpu()
            .numpy()
        )


    # ======================================
    # BINARY TUMOR SEGMENTATION
    # ======================================

    binary_mask = (
        predicted_classes > 0
    ).astype(np.uint8)


    # ======================================
    # CREATE BLACK AND WHITE MASK
    # ======================================

    colored_mask = np.zeros(
        (240, 240, 3),
        dtype=np.uint8
    )

    colored_mask[binary_mask == 1] = [
        255, 255, 255
    ]


    # ======================================
    # ORIGINAL MRI RGB
    # ======================================

    original_rgb = np.stack(
        [img_array * 255] * 3,
        axis=-1
    ).astype(np.uint8)


    # ======================================
    # MRI OVERLAY
    # ======================================

    overlay = original_rgb.copy()

    foreground = binary_mask == 1

    # Highlight predicted foreground in red

    overlay[foreground] = (
        0.5 * original_rgb[foreground] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)


    # ======================================
    # TUMOR STATISTICS
    # ======================================

    total_pixels = binary_mask.size

    tumor_pixels = int(
        np.sum(binary_mask)
    )

    tumor_percentage = (
        tumor_pixels / total_pixels
    ) * 100


    # ======================================
    # DISPLAY RESULTS
    # ======================================

    st.header("MRI Segmentation Results")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            original_rgb,
            caption="Original Brain MRI",
            use_container_width=True
        )

    with col2:

        st.image(
            colored_mask,
            caption="Binary Tumor Segmentation",
            use_container_width=True
        )


    st.subheader("MRI Tumor Segmentation Overlay")

    st.image(
        overlay,
        caption="MRI with Predicted Foreground Highlighted",
        use_container_width=True
    )


    # ======================================
    # DISPLAY STATISTICS
    # ======================================

    st.header("Tumor Segmentation Statistics")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Tumor Pixels",
            f"{tumor_pixels:,}"
        )

    with col2:

        st.metric(
            "Predicted Tumor Percentage",
            f"{tumor_percentage:.2f}%"
        )


    st.progress(
        float(tumor_percentage / 100)
    )


    if tumor_pixels == 0:

        st.warning(
            "The model did not predict any "
            "foreground pixels in this image. "
            "This does not prove that the MRI "
            "is tumour-free."
        )


    # ======================================
    # PDF DOWNLOAD
    # ======================================

    st.header("Download MRI Analysis Report")

    try:

        pdf_data = generate_pdf(
            original_rgb,
            colored_mask,
            overlay,
            tumor_pixels,
            tumor_percentage
        )

        st.download_button(
            label="Download PDF Report",

            data=pdf_data,

            file_name="NeuroFusion_MRI_Report.pdf",

            mime="application/pdf"
        )

        st.success(
            "PDF report generated successfully!"
        )

    except Exception as e:

        st.error(
            f"PDF generation failed: {e}"
        )


    # ======================================
    # DISCLAIMER
    # ======================================

    st.warning(
        "NeuroFusion is an academic research "
        "prototype. Predictions are not "
        "clinically verified and must not be "
        "used for medical diagnosis."
    )
