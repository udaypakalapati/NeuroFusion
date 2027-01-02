```python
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
from datetime import datetime


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NeuroFusion | Medical AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# PROFESSIONAL CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

header {
    background-color: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #15365b;
}

[data-testid="stSidebar"] {
    background-color: #102b49;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2eaf3;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

.stButton > button {
    background-color: #1769aa;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #104b80;
    color: white;
}

.card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #e2eaf3;
    margin-bottom: 15px;
}

.hero {
    background: linear-gradient(110deg, #102b49, #1769aa);
    padding: 35px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 35px;
}

.hero p {
    color: #e1edfa;
    font-size: 16px;
}

.small-text {
    color: #64748b;
    font-size: 13px;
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

            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1
            ),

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

        self.up4 = nn.ConvTranspose2d(
            512, 256, 2, 2
        )

        self.decoder4 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(
            256, 128, 2, 2
        )

        self.decoder3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(
            128, 64, 2, 2
        )

        self.decoder2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(
            64, 32, 2, 2
        )

        self.decoder1 = DoubleConv(64, 32)

        self.output = nn.Conv2d(32, 4, 1)

    def forward(self, x):

        e1 = self.encoder1(x)

        e2 = self.encoder2(
            self.pool(e1)
        )

        e3 = self.encoder3(
            self.pool(e2)
        )

        e4 = self.encoder4(
            self.pool(e3)
        )

        b = self.bottleneck(
            self.pool(e4)
        )

        d4 = self.up4(b)

        d4 = self.decoder4(
            torch.cat([d4, e4], dim=1)
        )

        d3 = self.up3(d4)

        d3 = self.decoder3(
            torch.cat([d3, e3], dim=1)
        )

        d2 = self.up2(d3)

        d2 = self.decoder2(
            torch.cat([d2, e2], dim=1)
        )

        d1 = self.up1(d2)

        d1 = self.decoder1(
            torch.cat([d1, e1], dim=1)
        )

        return self.output(d1)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    device = torch.device("cpu")

    model = NeuroFusionUNet()

    model_path = (
        Path(__file__).parent /
        "neurofusion_final_fp16.pth"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            "Model file neurofusion_final_fp16.pth "
            "was not found."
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
# PATIENT ID DETECTION
# ==========================================

def get_patient_id(filename):

    name = Path(filename).name

    if name.lower().endswith(".nii.gz"):

        name = name[:-7]

    elif name.lower().endswith(".nii"):

        name = name[:-4]

    suffixes = [
        "_t1ce",
        "_flair",
        "_t1",
        "_t2"
    ]

    for suffix in suffixes:

        if name.lower().endswith(suffix):

            return name[:-len(suffix)]

    return None


# ==========================================
# PREPROCESSING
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

    with tempfile.NamedTemporaryFile(
        suffix=".nii.gz"
    ) as temp:

        temp.write(uploaded_file.getvalue())

        temp.flush()

        nii = nib.load(temp.name)

        volume = nii.get_fdata().astype(
            np.float32
        )

        return volume, nii


# ==========================================
# PREDICTION
# ==========================================

def predict_segmentation(model, image):

    predictions = []

    total_slices = image.shape[-1]

    with torch.inference_mode():

        for start in range(
            0,
            total_slices,
            4
        ):

            end = min(
                start + 4,
                total_slices
            )

            batch = np.stack(
                [
                    image[:, :, :, i]
                    for i in range(start, end)
                ],
                axis=0
            )

            batch = torch.from_numpy(
                batch
            ).float()

            outputs = model(batch)

            predicted = torch.argmax(
                outputs,
                dim=1
            )

            predictions.extend(
                predicted.cpu().numpy()
            )

    return np.stack(
        predictions,
        axis=-1
    ).astype(np.uint8)


# ==========================================
# PDF REPORT
# ==========================================

def create_report(prediction, patient_id):

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer)

    pdf.setTitle(
        "NeuroFusion MRI Report"
    )

    pdf.setFont(
        "Helvetica-Bold",
        20
    )

    pdf.drawString(
        50,
        790,
        "NEUROFUSION"
    )

    pdf.setFont(
        "Helvetica",
        12
    )

    pdf.drawString(
        50,
        760,
        "Multi-Modal Brain MRI Segmentation Report"
    )

    pdf.drawString(
        50,
        725,
        f"Patient ID: {patient_id}"
    )

    pdf.drawString(
        50,
        705,
        f"Date: {datetime.now().strftime('%d-%m-%Y')}"
    )

    pdf.drawString(
        50,
        675,
        "Predicted Segmentation Results"
    )

    labels = {
        1: "NCR/NET",
        2: "Edema",
        3: "Enhancing Tumour"
    }

    y = 640

    for class_id, name in labels.items():

        count = int(
            np.sum(prediction == class_id)
        )

        pdf.drawString(
            60,
            y,
            f"{name}: {count} predicted voxels"
        )

        y -= 30

    pdf.setFont(
        "Helvetica-Oblique",
        9
    )

    pdf.drawString(
        50,
        80,
        "Educational research prototype. "
        "Not intended for clinical diagnosis."
    )

    pdf.save()

    buffer.seek(0)

    return buffer


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown(
    "# 🧠 NeuroFusion"
)

st.sidebar.caption(
    "MULTIMODAL MEDICAL AI"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "MRI Upload",
        "MRI Visualization",
        "Tumour Segmentation",
        "Model Performance",
        "Patient Records",
        "Download Reports",
        "About NeuroFusion"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success(
    "Model: Multimodal 2D U-Net"
)

st.sidebar.caption(
    "Research Prototype | BraTS 2021"
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">

        <h1>NeuroFusion Medical AI</h1>

        <p>
        Multi-Modal MRI Fusion and Deep Learning
        for Brain Tumour Detection and Segmentation
        </p>

        <p>
        AI-powered experimental brain MRI segmentation platform
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MRI Modalities", "04")

    col2.metric("Output Classes", "04")

    col3.metric("Training Patients", "16")

    col4.metric("Validation Patients", "04")

    st.markdown(
        "### Supported MRI Modalities"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.markdown(
        '<div class="card"><h3>T1</h3><p>Structural MRI</p></div>',
        unsafe_allow_html=True
    )

    c2.markdown(
        '<div class="card"><h3>T1ce</h3><p>Contrast-enhanced MRI</p></div>',
        unsafe_allow_html=True
    )

    c3.markdown(
        '<div class="card"><h3>T2</h3><p>Fluid-sensitive MRI</p></div>',
        unsafe_allow_html=True
    )

    c4.markdown(
        '<div class="card"><h3>FLAIR</h3><p>Fluid-attenuated MRI</p></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        "### Application Workflow"
    )

    st.info(
        "MRI Upload → Preprocessing → Multimodal Fusion "
        "→ U-Net Segmentation → Visualization → Report"
    )

    st.markdown(
        "**Model:** 2D U-Net with four-channel early fusion."
    )


# ==========================================
# MRI UPLOAD
# ==========================================

elif page == "MRI Upload":

    st.title("📤 MRI Scan Upload")

    st.write(
        "Upload all four registered MRI modalities "
        "belonging to the same patient."
    )

    col1, col2 = st.columns(2)

    with col1:

        t1_file = st.file_uploader(
            "T1 MRI",
            type=["nii", "gz"],
            key="t1"
        )

        t1ce_file = st.file_uploader(
            "T1ce MRI",
            type=["nii", "gz"],
            key="t1ce"
        )

    with col2:

        t2_file = st.file_uploader(
            "T2 MRI",
            type=["nii", "gz"],
            key="t2"
        )

        flair_file = st.file_uploader(
            "FLAIR MRI",
            type=["nii", "gz"],
            key="flair"
        )

    if all([
        t1_file,
        t1ce_file,
        t2_file,
        flair_file
    ]):

        files_list = [
            t1_file,
            t1ce_file,
            t2_file,
            flair_file
        ]

        # Detect patient IDs from filenames

        patient_ids = [
            get_patient_id(file.name)
            for file in files_list
        ]

        if None in patient_ids:

            st.error(
                "Could not detect patient ID. "
                "Please upload original BraTS filenames."
            )

        elif len(set(patient_ids)) != 1:

            st.error(
                "Different patient IDs detected! "
                "Please upload all four modalities "
                "from the SAME patient."
            )

            st.write("Detected files:")

            for file in files_list:

                st.write(file.name)

        else:

            detected_patient_id = patient_ids[0]

            st.success(
                f"Patient automatically detected: "
                f"{detected_patient_id}"
            )

            st.markdown(
                "### Uploaded MRI Files"
            )

            for file in files_list:

                st.write(
                    "✅",
                    file.name
                )

            current_filenames = [
                file.name
                for file in files_list
            ]

            previous_filenames = st.session_state.get(
                "processed_filenames"
            )

            # Clear old patient results when new files arrive

            if (
                previous_filenames is not None
                and current_filenames != previous_filenames
            ):

                for key in [
                    "mri_image",
                    "prediction",
                    "reference_nii",
                    "patient_id",
                    "processed_filenames"
                ]:

                    st.session_state.pop(
                        key,
                        None
                    )

                st.info(
                    "New patient detected. "
                    "Previous results have been cleared. "
                    "Please process the new patient."
                )

            if st.button(
                "🚀 Process MRI Scans",
                use_container_width=True
            ):

                try:

                    volumes = []

                    reference_nii = None

                    with st.spinner(
                        "Preprocessing MRI scans..."
                    ):

                        for file in files_list:

                            volume, nii = read_mri(file)

                            if reference_nii is None:

                                reference_nii = nii

                            else:

                                if volume.shape != volumes[0].shape:

                                    raise ValueError(
                                        "MRI dimensions do not match."
                                    )

                                if not np.allclose(
                                    nii.affine,
                                    reference_nii.affine,
                                    atol=1e-3
                                ):

                                    raise ValueError(
                                        "MRI spatial alignment does not match."
                                    )

                            volumes.append(
                                normalize_volume(volume)
                            )

                        image = np.stack(
                            volumes,
                            axis=0
                        )

                        if image.shape[:3] != (
                            4, 240, 240
                        ):

                            raise ValueError(
                                "Expected four 240 x 240 MRI volumes."
                            )

                    with st.spinner(
                        "Running NeuroFusion AI model..."
                    ):

                        model = load_model()

                        prediction = predict_segmentation(
                            model,
                            image
                        )

                    # Store the newly processed patient

                    st.session_state["mri_image"] = image

                    st.session_state["prediction"] = prediction

                    st.session_state["reference_nii"] = reference_nii

                    st.session_state["patient_id"] = detected_patient_id

                    st.session_state["processed_filenames"] = current_filenames

                    st.success(
                        f"Segmentation completed for "
                        f"{detected_patient_id}!"
                    )

                    st.balloons()

                except Exception as e:

                    st.error(
                        f"Processing error: {e}"
                    )

    else:

        st.info(
            "Please upload all four MRI modalities "
            "to detect the patient automatically."
        )


# ==========================================
# MRI VISUALIZATION
# ==========================================

elif page == "MRI Visualization":

    st.title("🧠 MRI Visualization")

    if "mri_image" not in st.session_state:

        st.warning(
            "Upload and process MRI scans first."
        )

    else:

        image = st.session_state["mri_image"]

        patient_id = st.session_state["patient_id"]

        st.success(
            f"Current Patient: {patient_id}"
        )

        names = [
            "T1",
            "T1ce",
            "T2",
            "FLAIR"
        ]

        slice_index = st.slider(
            "Select MRI Slice",
            0,
            image.shape[-1] - 1,
            image.shape[-1] // 2,
            key="visualization_slice"
        )

        cols = st.columns(4)

        for i, name in enumerate(names):

            with cols[i]:

                st.subheader(name)

                fig, ax = plt.subplots()

                ax.imshow(
                    image[i, :, :, slice_index],
                    cmap="gray"
                )

                ax.axis("off")

                st.pyplot(fig)

                plt.close(fig)


# ==========================================
# TUMOUR SEGMENTATION
# ==========================================

elif page == "Tumour Segmentation":

    st.title("🎯 Tumour Segmentation")

    if "prediction" not in st.session_state:

        st.warning(
            "Please process an MRI scan first."
        )

    else:

        image = st.session_state["mri_image"]

        prediction = st.session_state["prediction"]

        patient_id = st.session_state["patient_id"]

        st.success(
            f"Patient ID: {patient_id}"
        )

        names = [
            "T1",
            "T1ce",
            "T2",
            "FLAIR"
        ]

        modality = st.selectbox(
            "Select MRI Modality",
            names,
            index=3
        )

        modality_index = names.index(
            modality
        )

        slice_index = st.slider(
            "Select Slice",
            0,
            prediction.shape[-1] - 1,
            prediction.shape[-1] // 2,
            key="segmentation_slice"
        )

        original = image[
            modality_index,
            :,
            :,
            slice_index
        ]

        mask = prediction[
            :,
            :,
            slice_index
        ]

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "Original MRI"
            )

            fig, ax = plt.subplots()

            ax.imshow(
                original,
                cmap="gray"
            )

            ax.axis("off")

            st.pyplot(fig)

            plt.close(fig)

        with col2:

            st.subheader(
                "AI Segmentation Overlay"
            )

            fig, ax = plt.subplots()

            ax.imshow(
                original,
                cmap="gray"
            )

            ax.imshow(
                np.ma.masked_where(
                    mask == 0,
                    mask
                ),
                cmap="jet",
                alpha=0.5,
                vmin=1,
                vmax=3
            )

            ax.axis("off")

            st.pyplot(fig)

            plt.close(fig)

        st.markdown(
            "### Predicted Region Statistics"
        )

        labels = {
            1: "NCR/NET",
            2: "Edema",
            3: "Enhancing Tumour"
        }

        c1, c2, c3 = st.columns(3)

        for col, (class_id, name) in zip(
            [c1, c2, c3],
            labels.items()
        ):

            count = int(
                np.sum(prediction == class_id)
            )

            col.metric(
                name,
                f"{count:,}"
            )

        st.caption(
            "Voxel counts represent model predictions, "
            "not confirmed clinical measurements."
        )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Preliminary pixel-aggregated validation metrics "
        "on 299 tumour-containing slices from four validation patients."
    )

    classes = [
        "NCR/NET",
        "Edema",
        "Enhancing Tumour"
    ]

    dice = [
        0.4129,
        0.7430,
        0.7600
    ]

    iou = [
        0.2602,
        0.5911,
        0.6129
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "NCR/NET Dice",
        "0.4129"
    )

    col2.metric(
        "Edema Dice",
        "0.7430"
    )

    col3.metric(
        "Enhancing Tumour Dice",
        "0.7600"
    )

    st.markdown(
        "### Class-wise Evaluation"
    )

    fig, ax = plt.subplots(
        figsize=(9, 4)
    )

    x = np.arange(
        len(classes)
    )

    width = 0.35

    ax.bar(
        x - width / 2,
        dice,
        width,
        label="Dice"
    )

    ax.bar(
        x + width / 2,
        iou,
        width,
        label="IoU"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(classes)

    ax.set_ylim(0, 1)

    ax.set_ylabel("Score")

    ax.legend()

    st.pyplot(fig)

    plt.close(fig)

    st.warning(
        "Preliminary results only. The model was trained "
        "on 16 patients and validated on four patients. "
        "These metrics are not clinical performance claims."
    )


# ==========================================
# PATIENT RECORDS
# ==========================================

elif page == "Patient Records":

    st.title("👥 Patient Records")

    st.write(
        "Use the BraTS 2021 patient records prepared "
        "for your project demonstration."
    )

    st.info(
        "20 patient records have been prepared for testing. "
        "Upload one patient's four MRI modalities at a time "
        "through the MRI Upload section."
    )

    if "patient_id" in st.session_state:

        st.success(
            f"Current patient: "
            f"{st.session_state['patient_id']}"
        )

        if "prediction" in st.session_state:

            st.write(
                "Segmentation has been generated for this patient."
            )

    else:

        st.write(
            "No patient has been processed in this session yet."
        )


# ==========================================
# DOWNLOAD REPORTS
# ==========================================

elif page == "Download Reports":

    st.title("📄 Download Reports")

    if "prediction" not in st.session_state:

        st.warning(
            "Process an MRI scan first."
        )

    else:

        prediction = st.session_state["prediction"]

        patient_id = st.session_state.get(
            "patient_id",
            "Unknown"
        )

        reference_nii = st.session_state[
            "reference_nii"
        ]

        output_nii = nib.Nifti1Image(
            prediction,
            reference_nii.affine,
            reference_nii.header.copy()
        )

        output_nii.header.set_data_dtype(
            np.uint8
        )

        temp_path = None

        try:

            with tempfile.NamedTemporaryFile(
                suffix=".nii.gz",
                delete=False
            ) as temp:

                temp_path = temp.name

            nib.save(
                output_nii,
                temp_path
            )

            with open(
                temp_path,
                "rb"
            ) as file:

                output_buffer = file.read()

        finally:

            if (
                temp_path
                and os.path.exists(temp_path)
            ):

                os.unlink(temp_path)

        st.download_button(
            "⬇️ Download NIfTI Segmentation",
            data=output_buffer,
            file_name=f"{patient_id}_segmentation.nii.gz",
            mime="application/gzip",
            use_container_width=True
        )

        report = create_report(
            prediction,
            patient_id
        )

        st.download_button(
            "⬇️ Download PDF Report",
            data=report,
            file_name=f"{patient_id}_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# ==========================================
# ABOUT NEUROFUSION
# ==========================================

elif page == "About NeuroFusion":

    st.title("ℹ️ About NeuroFusion")

    st.markdown("""
    ### Project Overview

    NeuroFusion is a multimodal brain MRI segmentation
    research project using deep learning.

    ### Technologies

    - Python
    - PyTorch
    - Streamlit
    - NumPy
    - NiBabel
    - Matplotlib
    - BraTS 2021 Dataset

    ### Model Architecture

    A 2D U-Net with four input channels.

    ### MRI Modalities

    - T1
    - T1ce
    - T2
    - FLAIR

    ### Segmentation Classes

    - Background
    - NCR/NET
    - Edema
    - Enhancing Tumour

    ### Research Disclaimer

    This application is an educational research prototype.
    It is not intended for clinical diagnosis or treatment decisions.
    """)
```
