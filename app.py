"""Streamlit UI for Bone Age Estimation from Left-Hand X-Rays (ResNet-50 + Sex)."""

from pathlib import Path
import pickle

import cv2
import numpy as np
import streamlit as st
import torch

from preprocessing import encode_sex, pad_and_resize_hand, to_model_tensor, validate_xray_image
from train_model import BUNDLE_PATH, BoneAgeNet, predict_boneage_with_uncertainty

st.set_page_config(
    page_title="Bone Age Assessment",
    layout="wide",
)


@st.cache_resource
def load_boneage_model():
    """Load BoneAgeNet checkpoint, sex OneHotEncoder, and stats from bone_age_bundle.pkl."""
    bundle_path = Path(BUNDLE_PATH)
    mean, std, img_size = 127.3, 41.2, 256
    sex_encoder = None

    if bundle_path.exists():
        with open(bundle_path, "rb") as f:
            bundle = pickle.load(f)
        sex_dim = int(bundle.get("sex_dim", 2))
        model = BoneAgeNet(pretrained=False, sex_dim=sex_dim)
        state_fp32 = {k: v.float() for k, v in bundle["model_state"].items()}
        model.load_state_dict(state_fp32)
        mean = float(bundle.get("mean", mean))
        std = float(bundle.get("std", std))
        img_size = int(bundle.get("image_size", img_size))
        sex_encoder = bundle.get("sex_encoder")
    else:
        model = BoneAgeNet(pretrained=True, sex_dim=2)

    model.eval()
    return model, mean, std, img_size, sex_encoder


def _make_demo_hand() -> np.ndarray:
    """Create a synthetic rectangular left-hand X-ray preview when no image is uploaded."""
    img = np.zeros((220, 150), dtype=np.uint8)
    cv2.rectangle(img, (55, 155), (95, 210), 155, -1)
    cv2.rectangle(img, (44, 100), (106, 155), 175, -1)
    for fx in [48, 64, 80, 96]:
        cv2.line(img, (fx, 100), (fx, 30), 205, 7)
    cv2.line(img, (44, 130), (22, 95), 195, 6)
    return img


model, mean, std, img_size, sex_encoder = load_boneage_model()

with st.sidebar:
    st.title("Bone Age Assessment")
    st.write(
        "Predicts skeletal bone age in months from a left-hand X-ray combined with the "
        "child's biological sex."
    )

st.title("Bone Age From Hand X-Rays")
st.write(
    "Upload a child's left-hand X-ray image, choose biological sex, and optionally enter their actual "
    "age in months to compare skeletal maturity."
)

with st.container(border=True):
    col_img, col_in = st.columns([1, 1.1])

    with col_in:
        sex_choice = st.selectbox("Biological Sex", options=["Male", "Female"])
        chronological_age = st.number_input(
            "Actual Age in Months (Optional Comparison)",
            min_value=0,
            max_value=240,
            value=120,
        )
        uploaded = st.file_uploader("Upload Left-Hand X-Ray (.png, .jpg)", type=["png", "jpg", "jpeg"])

    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        raw_gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    else:
        raw_gray = _make_demo_hand()

    padded_gray = pad_and_resize_hand(raw_gray, size=img_size)

    with col_img:
        st.subheader("Aspect-Preserved X-Ray Input")
        st.image(padded_gray, caption=f"Square-padded & resized ({img_size}x{img_size})", clamp=True)

    with col_in:
        valid_xray, xray_reason = validate_xray_image(padded_gray)
        if not valid_xray:
            st.warning(f"Input blocked from inference: {xray_reason}")
        elif st.button("Predict Bone Age", type="primary"):
            x = torch.from_numpy(to_model_tensor(padded_gray)).unsqueeze(0).float()
            male_val = 1.0 if sex_choice == "Male" else 0.0
            if sex_encoder is not None:
                sex_arr = encode_sex(sex_encoder, [male_val])
            else:
                sex_arr = np.array([[1.0 - male_val, male_val]], dtype=np.float32)
            sex_t = torch.from_numpy(sex_arr).float()
            pred_months, pred_std = predict_boneage_with_uncertainty(model, x, sex_t, mean, std, n_mc=6)
            st.session_state["bone_pred"] = pred_months
            st.session_state["bone_std"] = pred_std

        if "bone_pred" in st.session_state:
            months = st.session_state["bone_pred"]
            pred_std = st.session_state.get("bone_std", 0.0)
            years = months / 12.0
            m1, m2 = st.columns(2)
            m1.metric("Bone Age (Months)", f"{months:.1f}")
            m2.metric("Bone Age (Years)", f"{years:.1f}")
            st.write(f"Model stability (MC-Dropout uncertainty): **± {pred_std:.1f} months**")
            if pred_std >= 12.0:
                st.warning("High predictive uncertainty detected — confirm left-hand X-ray positioning and contrast.")
            elif chronological_age > 0:
                diff = months - chronological_age
                st.write(
                    f"Difference vs. actual age ({chronological_age} months): **{diff:+.1f} months**"
                )
                if abs(diff) <= 12:
                    st.info("Skeletal maturity is broadly aligned with the entered chronological age.")
                elif diff > 12:
                    st.write("Skeletal maturity appears advanced relative to the entered chronological age.")
                else:
                    st.write("Skeletal maturity appears delayed relative to the entered chronological age.")
