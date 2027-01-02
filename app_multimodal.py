import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import tempfile
import os
from pathlib import Path
from io import BytesIO
from reportlab.pdfgen import canvas

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NeuroFusion | Brain MRI Analysis",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f5f8fc;
}
h1, h2, h3 {
    color: #123b68;
}
.stButton>button {
    background-color: #1769aa;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL ARCHITECTURE
# ==========================================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class NeuroFusionUNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder1 = DoubleConv(4, 32)
        self.encoder2 = DoubleConv(32, 64)
        self.encoder3 = DoubleConv(64, 128)
        self.encoder4 = DoubleConv(128, 256)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(256, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.decoder4 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.decoder3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.decoder2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.decoder1 = DoubleConv(64, 32)

        self.output = nn.Conv2d(32, 4, 1)

    def forward(self, x):

        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.decoder4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        d3 = self.decoder3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.decoder2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.decoder1(torch.cat([d1, e1], dim=1))

        return self.output(d1)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    device = torch.device("cpu")

    model = NeuroFusionUNet()

    model_path = Path(__file__).parent / "neurofusion_final_fp16.pth"

    if not model_path.exists():
        raise FileNotFoundError(
            "neurofusion_final_fp16.pth not found in repository."
        )

    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model


# ==========================================
# MRI PREPROCESSING
# ==========================================

def normalize_volume(volume):

    volume = volume.astype(np.float32)

    mask = volume > 0

    if np.any(mask):

        mean = volume[mask].mean()
        std = volume[mask].std()

        volume[mask] = (
            volume[mask] - mean
        ) / (std + 1e-8)

    volume[~mask] = 0

    return volume


def read_mri(uploaded_file):

    data = uploaded_file.getvalue()

    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as temp:

        temp.write(data)
        temp.flush()

        nii = nib.load(temp.name)

        return nii.get_fdata().astype(np.float32), nii


# ==========================================
# MULTIMODAL PREDICTION
# ==========================================

def predict_segmentation(model, image):

    device = torch.device("cpu")

    predictions = []

    total_slices = image.shape[-1]

    with torch.inference_mode():

        for start in range(0, total_slices, 4):

            end = min(start + 4, total_slices)

            batch = np.stack(
                [
                    image[:, :, :, i]
                    for i in range(start, end)
                ],
                axis=0
            )

            batch = torch.from_numpy(batch).float().to(device)

            outputs = model(batch)

            predicted = torch.argmax(outputs, dim=1)

            predictions.extend(
                predicted.cpu().numpy()
            )

    return np.stack(predictions, axis=-1).astype(np.uint8)


# ==========================================
# PDF REPORT
# ==========================================

def create_report(prediction):

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer)

    pdf.setTitle("NeuroFusion MRI Segmentation Report")

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(50, 790, "NeuroFusion MRI Analysis")

    pdf.setFont("Helvetica", 11)

    pdf.drawString(
        50, 755,
        "Multimodal MRI Segmentation Report"
    )

    pdf.drawString(
        50, 715,
        "Model: Four-Modality U-Net"
    )

    pdf.drawString(
        50, 695,
        "Input: T1, T1ce, T2 and FLAIR"
    )

    labels = {
        1: "NCR/NET",
        2: "Edema",
        3: "Enhancing Tumour"
    }

    y = 650

    for class_id, name in labels.items():

        count = int(np.sum(prediction == class_id))

        pdf.drawString(
            50, y,
            f"{name}: {count} predicted voxels"
        )

        y -= 30

    pdf.setFont("Helvetica-Oblique", 9)

    pdf.drawString(
        50, 80,
        "Educational research prototype. Not for clinical diagnosis."
    )

    pdf.save()

    buffer.seek(0)

    return buffer


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("🧠 NeuroFusion")

st.subheader(
    "Multi-Modal MRI Fusion and Deep Learning "
    "for Brain Tumour Segmentation"
)

st.write(
    "Upload four MRI modalities to generate "
    "AI-based segmentation results."
)

st.info(
    "This is an educational research prototype, "
    "not a medical diagnostic tool."
)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "MRI Upload",
        "Segmentation",
        "Model Information",
        "About"
    ]
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("MRI Modalities", "4")
    col2.metric("Model Architecture", "2D U-Net")
    col3.metric("Output Classes", "4")

    st.markdown("""
    ### Project Features

    - Multi-modal MRI input
    - T1, T1ce, T2 and FLAIR processing
    - Deep learning-based segmentation
    - Four-class prediction
    - MRI visualization
    - Segmentation overlay
    - PDF report generation
    """)


# ==========================================
# MRI UPLOAD
# ==========================================

elif page == "MRI Upload":

    st.header("Upload MRI Modalities")

    t1_file = st.file_uploader(
        "Upload T1 MRI",
        type=["nii", "gz"],
        key="t1"
    )

    t1ce_file = st.file_uploader(
        "Upload T1ce MRI",
        type=["nii", "gz"],
        key="t1ce"
    )

    t2_file = st.file_uploader(
        "Upload T2 MRI",
        type=["nii", "gz"],
        key="t2"
    )

    flair_file = st.file_uploader(
        "Upload FLAIR MRI",
        type=["nii", "gz"],
        key="flair"
    )

    if all([t1_file, t1ce_file, t2_file, flair_file]):

        st.success("All four MRI files uploaded!")

        if st.button("Process MRI Scans"):

            try:

                with st.spinner("Loading MRI volumes..."):

                    files_list = [
                        t1_file,
                        t1ce_file,
                        t2_file,
                        flair_file
                    ]

                    volumes = []
                    reference_nii = None

                    for file in files_list:

                        volume, nii = read_mri(file)

                        if reference_nii is None:

                            reference_nii = nii

                        else:

                            if volume.shape != volumes[0].shape:

                                raise ValueError(
                                    "MRI volumes have different dimensions."
                                )

                            if not np.allclose(
                                nii.affine,
                                reference_nii.affine,
                                atol=1e-3
                            ):

                                raise ValueError(
                                    "MRI volumes have different spatial alignment."
                                )

                        volumes.append(normalize_volume(volume))

                    image = np.stack(volumes, axis=0)

                    if image.shape[:3] != (4, 240, 240):

                        raise ValueError(
                            "Expected four registered 240 x 240 MRI volumes."
                        )

                with st.spinner("Running NeuroFusion segmentation..."):

                    model = load_model()

                    prediction = predict_segmentation(
                        model,
                        image
                    )

                st.session_state["mri_image"] = image
                st.session_state["prediction"] = prediction
                st.session_state["reference_nii"] = reference_nii

                st.success(
                    "MRI segmentation completed successfully!"
                )

            except Exception as e:

                st.error(f"Processing error: {e}")

    else:

        st.warning(
            "Please upload all four MRI modalities."
        )


# ==========================================
# SEGMENTATION RESULTS
# ==========================================

elif page == "Segmentation":

    st.header("Tumour Segmentation Results")

    if "prediction" not in st.session_state:

        st.warning(
            "Please upload and process MRI scans first."
        )

    else:

        image = st.session_state["mri_image"]
        prediction = st.session_state["prediction"]

        slice_index = st.slider(
            "Select MRI Slice",
            0,
            prediction.shape[-1] - 1,
            prediction.shape[-1] // 2
        )

        modality_names = [
            "T1",
            "T1ce",
            "T2",
            "FLAIR"
        ]

        selected_modality = st.selectbox(
            "Select MRI Modality",
            modality_names,
            index=3
        )

        modality_index = modality_names.index(
            selected_modality
        )

        original = image[
            modality_index, :, :, slice_index
        ]

        mask = prediction[:, :, slice_index]

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Original MRI")

            fig, ax = plt.subplots()

            ax.imshow(original, cmap="gray")
            ax.axis("off")

            st.pyplot(fig)

            plt.close(fig)

        with col2:

            st.subheader("Predicted Segmentation")

            fig, ax = plt.subplots()

            ax.imshow(original, cmap="gray")

            ax.imshow(
                np.ma.masked_where(mask == 0, mask),
                cmap="jet",
                alpha=0.5,
                vmin=1,
                vmax=3
            )

            ax.axis("off")

            st.pyplot(fig)

            plt.close(fig)

        st.subheader("Predicted Tumour Regions")

        labels = {
            1: "NCR/NET",
            2: "Edema",
            3: "Enhancing Tumour"
        }

        for class_id, name in labels.items():

            count = int(np.sum(prediction == class_id))

            st.write(
                f"**{name}:** {count} predicted voxels"
            )

        st.caption(
            "These are model-predicted segmentation regions, "
            "not confirmed clinical findings."
        )

        # ==================================
        # DOWNLOAD SEGMENTATION NIFTI
        # ==================================

        reference_nii = st.session_state["reference_nii"]

        output_nii = nib.Nifti1Image(
            prediction,
            reference_nii.affine,
            reference_nii.header.copy()
        )

        output_nii.header.set_data_dtype(np.uint8)

        # Corrected NIfTI saving method

        temp_path = None

        try:

            with tempfile.NamedTemporaryFile(
                suffix=".nii.gz",
                delete=False
            ) as temp:

                temp_path = temp.name

            nib.save(output_nii, temp_path)

            with open(temp_path, "rb") as file:

                output_buffer = file.read()

        finally:

            if temp_path and os.path.exists(temp_path):

                os.unlink(temp_path)

        st.download_button(
            "Download Segmentation NIfTI",
            data=output_buffer,
            file_name="neurofusion_segmentation.nii.gz",
            mime="application/gzip"
        )

        # ==================================
        # PDF REPORT
        # ==================================

        report = create_report(prediction)

        st.download_button(
            "Download PDF Report",
            data=report,
            file_name="neurofusion_report.pdf",
            mime="application/pdf"
        )


# ==========================================
# MODEL INFORMATION
# ==========================================

elif page == "Model Information":

    st.header("NeuroFusion Model Information")

    st.write("**Architecture:** 2D U-Net")

    st.write("**Input Channels:** 4")

    st.write("**Output Classes:** 4")

    st.write(
        "**Input Modalities:** T1, T1ce, T2, FLAIR"
    )

    st.write(
        "**Training Dataset:** BraTS 2021 Task 1"
    )

    st.write(
        "**Training Framework:** PyTorch"
    )

    st.write(
        "**Fusion Method:** Early Fusion / Channel Concatenation"
    )

    st.write("**Training Patients:** 16")

    st.write("**Validation Patients:** 4")

    st.warning(
        "The current prototype was trained on a small patient subset. "
        "Its validation metrics are preliminary and are not "
        "evidence of clinical performance."
    )


# ==========================================
# ABOUT
# ==========================================

elif page == "About":

    st.header("About NeuroFusion")

    st.write("""
    NeuroFusion is a deep learning research project
    designed to explore multi-modal brain MRI segmentation.

    It combines four MRI modalities:

    - T1
    - T1ce
    - T2
    - FLAIR

    A U-Net architecture processes the four modalities
    together and predicts four segmentation classes.

    The project is intended for educational and research
    purposes only.
    """)

    st.caption(
        "Developed as a CSE final-year project."
    )
