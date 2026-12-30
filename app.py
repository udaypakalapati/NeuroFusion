import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from pathlib import Path
from io import BytesIO
from datetime import datetime

# PDF libraries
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

st.set_page_config(page_title="NeuroFusion", layout="wide")

st.title("🧠 NeuroFusion")
st.subheader(
    "Multi-Modal MRI Fusion and Deep Learning "
    "for Brain Tumor Detection and Segmentation"
)

st.info("Research prototype only. Not intended for clinical diagnosis.")


# ---------------- MODEL ARCHITECTURE ----------------

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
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

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = ConvBlock(128, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = ConvBlock(64, 32)

        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = ConvBlock(32, 16)

        self.output = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.output(d1)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    model = UNet(num_classes=4)

    model_path = Path(__file__).parent / "neurofusion_unet.pth"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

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
    st.success("✅ U-Net model loaded successfully!")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ---------------- COLOURS ----------------

COLORS = np.array([
    [0, 0, 0],
    [0, 255, 0],
    [255, 0, 0],
    [0, 0, 255]
], dtype=np.uint8)


# ---------------- PDF GENERATION FUNCTION ----------------

def generate_pdf(original, mask, overlay, percentages):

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
        Paragraph("NeuroFusion MRI Analysis Report", styles["Title"])
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Multi-Modal MRI Fusion and Deep Learning "
            "for Brain Tumor Detection and Segmentation",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Analysis Date: " + datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 20))

    # Convert images into PNG memory files

    def convert_image(array):

        image_buffer = BytesIO()

        Image.fromarray(array).save(image_buffer, format="PNG")

        image_buffer.seek(0)

        return image_buffer

    original_buffer = convert_image(original)
    mask_buffer = convert_image(mask)
    overlay_buffer = convert_image(overlay)

    content.append(
        Paragraph("1. Original MRI Image", styles["Heading2"])
    )

    content.append(
        PDFImage(original_buffer, width=3*inch, height=3*inch)
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph("2. Coloured Segmentation Mask", styles["Heading2"])
    )

    content.append(
        PDFImage(mask_buffer, width=3*inch, height=3*inch)
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph("3. MRI Segmentation Overlay", styles["Heading2"])
    )

    content.append(
        PDFImage(overlay_buffer, width=3*inch, height=3*inch)
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph("4. Pixel Distribution Analysis", styles["Heading2"])
    )

    table_data = [
        ["Class", "Pixel Percentage"]
    ]

    for i, percentage in enumerate(percentages):
        table_data.append([
            f"Class {i}",
            f"{percentage:.2f}%"
        ])

    table = Table(table_data, colWidths=[200, 200])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 1, colors.black),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    content.append(table)

    content.append(Spacer(1, 20))

    content.append(
        Paragraph("5. Disclaimer", styles["Heading2"])
    )

    content.append(
        Paragraph(
            "This report contains experimental AI model predictions. "
            "Pixel percentages represent predicted class distribution "
            "and are not tumour probabilities, verified tumour grades, "
            "or a medical diagnosis. This application is intended "
            "for academic research and educational purposes only.",
            styles["Normal"]
        )
    )

    document.build(content)

    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()


# ---------------- MRI UPLOAD ----------------

st.header("Upload Brain MRI")

uploaded_file = st.file_uploader(
    "Choose MRI image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")
    image = image.resize((240, 240))

    img_array = np.array(image).astype(np.float32)

    img_array = (
        (img_array - img_array.min()) /
        (img_array.max() - img_array.min() + 1e-8)
    )

    input_tensor = torch.tensor(
        img_array,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    # ---------------- PREDICTION ----------------

    with torch.no_grad():

        prediction = model(input_tensor)

        predicted_mask = (
            torch.argmax(prediction, dim=1)
            .squeeze()
            .numpy()
        )
           # DEBUG PREDICTION
    st.subheader("Model Prediction Debugging")

    unique, counts = np.unique(predicted_mask, return_counts=True)

    for class_id, count in zip(unique, counts):
        percentage = (count / predicted_mask.size) * 100
        st.write(f"Class {class_id}: {count} pixels ({percentage:.2f}%)")

    # ---------------- COLOURED MASK ----------------

    colored_mask = COLORS[predicted_mask]

    original_rgb = np.stack(
        [img_array * 255] * 3,
        axis=-1
    ).astype(np.uint8)

    # ---------------- OVERLAY ----------------

    overlay = original_rgb.copy()

    foreground = predicted_mask > 0

    overlay[foreground] = (
        0.5 * original_rgb[foreground] +
        0.5 * colored_mask[foreground]
    ).astype(np.uint8)

    # ---------------- DISPLAY RESULTS ----------------

    st.header("MRI Segmentation Results")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            original_rgb,
            caption="Original MRI",
            use_container_width=True
        )

    with col2:
        st.image(
            colored_mask,
            caption="Coloured Segmentation Mask",
            use_container_width=True
        )

    st.subheader("MRI Segmentation Overlay")

    st.image(
        overlay,
        caption="Original MRI with Predicted Segmentation",
        use_container_width=True
    )

    # ---------------- PIXEL DISTRIBUTION ----------------

    st.header("📊 Pixel Distribution Analysis")

    total_pixels = predicted_mask.size

    percentages = []

    for i in range(4):

        percentage = (
            np.sum(predicted_mask == i) /
            total_pixels * 100
        )

        percentages.append(percentage)

        st.write(f"Class {i}: {percentage:.2f}%")

        st.progress(float(percentage / 100))

    # ---------------- COLOUR LEGEND ----------------

    st.header("Segmentation Colour Legend")

    st.markdown("""
    🟢 **Green** – Class 1

    🔴 **Red** – Class 2

    🔵 **Blue** – Class 3

    ⚫ **Black** – Class 0
    """)

    # ---------------- PDF DOWNLOAD ----------------

    st.header("📄 Download MRI Analysis Report")

    try:

        pdf_data = generate_pdf(
            original_rgb,
            colored_mask,
            overlay,
            percentages
        )

        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_data,
            file_name="NeuroFusion_MRI_Report.pdf",
            mime="application/pdf"
        )

        st.success("PDF report generated successfully!")

    except Exception as e:

        st.error(f"PDF generation failed: {e}")

    st.warning(
        "These are model predictions, not verified tumour "
        "probabilities or clinical diagnoses."
    )
