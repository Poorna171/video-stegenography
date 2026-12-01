import os
import tempfile
from pathlib import Path
import requests
import io
from PIL import Image

import streamlit as st
import cv2

from steg import embed_video_to_image, reveal_video_from_image, decode_metadata
from cnn_pipeline import embed_video_to_steg_cnn, reveal_video_from_steg_cnn


APP_TITLE = "Video Steganography Pipeline"
ARTIFACTS_DIR = "artifacts"
PREVIEW_WIDTH = 320
THUMB_WIDTH = 240


st.set_page_config(page_title=APP_TITLE, layout="wide")

st.title(APP_TITLE)
st.write(
    "Workflow: upload video -> frames -> autogenerate cover image -> vectorization -> CNN -> "
    "video hide -> steg image -> reveal video"
)

def render_pipeline(active_step: str) -> None:
    steps = [
        "upload video",
        "frames",
        "autogenerate cover image",
        "vectorization",
        "CNN",
        "video hide",
        "steg image",
        "reveal video",
    ]
    items = []
    for step in steps:
        css_class = "pipeline-step"
        if step == active_step:
            css_class += " active"
        items.append(f"<div class='{css_class}'>{step}</div>")

    st.markdown(
        """
<style>
.pipeline-wrap {display:flex; flex-wrap:wrap; gap:8px; margin:8px 0 16px 0;}
.pipeline-step {padding:6px 10px; border-radius:16px; background:#1f2937; color:#e5e7eb; font-size:12px; letter-spacing:0.2px;}
.pipeline-step.active {background:#0ea5e9; color:white; font-weight:600;}
</style>
""",
        unsafe_allow_html=True,
    )
    st.markdown(f"<div class='pipeline-wrap'>{''.join(items)}</div>", unsafe_allow_html=True)


def save_upload_to_temp(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> str:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


def load_binary(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


with st.sidebar:
    st.header("Settings")
    pipeline_mode = st.selectbox("Pipeline", options=["LSB (mosaic)", "CNN/AES (trained)"], index=0)
    if pipeline_mode == "CNN/AES (trained)":
        st.info(
            "CNN/AES mode stores encrypted full-video bytes inside the PNG steg file for exact reveal. "
            "Use the downloaded PNG as-is (do not convert/compress/edit it)."
        )
    model_path = ""
    passphrase = ""
    cnn_cover_mode = "AI Generated (Model Generator)"
    cnn_custom_cover_file = None
    custom_cover_file = None

    if pipeline_mode == "CNN/AES (trained)":
        model_path = st.text_input("Model path", value="models/cnn_aes.pt")
        passphrase = st.text_input("AES passphrase", type="password", help="Required for CNN/AES")
        cnn_cover_mode = st.selectbox(
            "Cover mode",
            options=["AI Generated (Model Generator)", "Upload Custom Image"],
            index=0,
        )
        if cnn_cover_mode == "Upload Custom Image":
            cnn_custom_cover_file = st.file_uploader(
                "Upload custom cover image",
                type=["png", "jpg", "jpeg"],
                help="Video latent vector will be embedded inside this image using CNN Hider.",
                key="custom_cover_cnn",
            )
            if cnn_custom_cover_file is not None:
                st.image(cnn_custom_cover_file, caption="Custom Cover Preview", width=180)
    if pipeline_mode == "LSB (mosaic)":
        passphrase = st.text_input("AES encryption password (optional)", type="password", help="Leave blank if you don't want to encrypt the hidden video.")
        bits = st.slider("LSB bits", min_value=1, max_value=4, value=4, step=1)
        tile = st.slider("Tile size", min_value=32, max_value=128, value=64, step=16)
        cover_mode = st.selectbox(
            "Cover mode",
            options=["abstract", "average", "Upload Custom Image", "Hugging Face (AI Generated)"],
            index=0,
        )
        
        hf_token = ""
        hf_prompt = ""
        if cover_mode == "Upload Custom Image":
            custom_cover_file = st.file_uploader(
                "Upload custom cover image",
                type=["png", "jpg", "jpeg"],
                help="Video frame mosaic pixels will be embedded inside this image.",
                key="custom_cover_lsb",
            )
            if custom_cover_file is not None:
                st.image(custom_cover_file, caption="Custom Cover Preview", width=180)
        elif cover_mode == "Hugging Face (AI Generated)":
            hf_token = st.text_input("HF API Token", type="password", help="Requires your Hugging Face access token for stabilityai/stable-diffusion-xl-base-1.0")
            hf_prompt = st.text_area("Image Prompt", value="a beautiful cyberpunk city at night, high quality, 4k", height=100)
            
        use_mask = st.checkbox("Use CNN mask (debug artifact)", value=False)
        postprocess = st.checkbox("Postprocess reveal (denoise + sharpen)", value=True)
        max_seconds = st.slider("Max seconds to embed (0 = full)", min_value=0, max_value=90, value=20, step=5)
        frame_stride = st.slider("Frame stride (skip frames)", min_value=1, max_value=6, value=1, step=1)
        st.caption("More bits = better recovery, more visible artifacts.")
    else:
        st.caption("CNN/AES embeds the video feature vector into a generated cover or your uploaded custom cover image.")


tab_embed, tab_reveal = st.tabs(["Embed (Hide)", "Reveal"])

with tab_embed:
    st.subheader("Embed: Create Steg Image")
    render_pipeline("upload video")
    upload = st.file_uploader("Upload input video", type=["mp4", "avi", "mov", "mkv"])

    if upload is not None:
        st.video(upload)

    if st.button("Run Embed", type="primary", disabled=upload is None):
        with st.spinner("Embedding video..."):
            render_pipeline("steg image")
            input_path = save_upload_to_temp(upload)
            output_path = os.path.join(tempfile.gettempdir(), "steg_output.png")
            os.makedirs(ARTIFACTS_DIR, exist_ok=True)

            if pipeline_mode == "CNN/AES (trained)":
                if not model_path:
                    st.error("Model path is required for CNN/AES pipeline.")
                    st.stop()
                if not passphrase:
                    st.error("AES passphrase is required for CNN/AES pipeline.")
                    st.stop()
                cnn_custom_path = None
                if cnn_cover_mode == "Upload Custom Image":
                    if cnn_custom_cover_file is None:
                        st.error("Please upload a custom cover image.")
                        st.stop()
                    cnn_custom_path = os.path.join(ARTIFACTS_DIR, "custom_cover_cnn.png")
                    with open(cnn_custom_path, "wb") as f:
                        f.write(cnn_custom_cover_file.getbuffer())
                embed_video_to_steg_cnn(
                    input_path,
                    output_path,
                    model_path,
                    passphrase,
                    custom_cover_path=cnn_custom_path,
                    artifacts_dir=ARTIFACTS_DIR,
                )
            else:
                custom_cover_path = None
                passed_cover_mode = cover_mode
                if cover_mode == "Upload Custom Image":
                    passed_cover_mode = "abstract"
                    if custom_cover_file is None:
                        st.error("Please upload a custom cover image.")
                        st.stop()
                    custom_cover_path = os.path.join(ARTIFACTS_DIR, "custom_cover_lsb.png")
                    with open(custom_cover_path, "wb") as f:
                        f.write(custom_cover_file.getbuffer())
                elif cover_mode == "Hugging Face (AI Generated)":
                    passed_cover_mode = "abstract"  # Fallback for mask and internal handling
                    if not hf_token:
                        st.error("Hugging Face API token is required for AI Generated cover.")
                        st.stop()
                    st.info("Generating prompt... Please wait while HF API returns the image.")
                    try:
                        API_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-xl-base-1.0"
                        headers = {"Authorization": f"Bearer {hf_token}"}
                        
                        import time
                        max_retries = 3
                        for attempt in range(max_retries):
                            response = requests.post(API_URL, headers=headers, json={"inputs": hf_prompt}, timeout=60)
                            if response.status_code == 200:
                                hf_image = Image.open(io.BytesIO(response.content))
                                custom_cover_path = os.path.join(ARTIFACTS_DIR, "hf_cover.png")
                                hf_image.save(custom_cover_path)
                                break
                            elif response.status_code == 503:
                                # Model is loading, wait and retry
                                wait_time = response.json().get("estimated_time", 20.0)
                                if attempt < max_retries - 1:
                                    st.warning(f"HF Model is warming up... Retrying in {int(wait_time)} seconds.")
                                    time.sleep(min(wait_time, 30.0))  # Don't sleep more than 30s per attempt
                                else:
                                    st.error(f"HF API timed out waiting for the model to load: {response.text}")
                                    st.stop()
                            else:
                                st.error(f"HF API Error: {response.status_code} {response.text}")
                                st.stop()
                    except Exception as e:
                        st.error(f"Failed to generate HF image: {e}")
                        st.stop()

                embed_video_to_image(
                    input_path,
                    output_path,
                    bits,
                    ARTIFACTS_DIR,
                    tile,
                    passed_cover_mode,
                    use_mask,
                    max_seconds=max_seconds,
                    frame_stride=frame_stride,
                    custom_cover_path=custom_cover_path,
                    passphrase=passphrase,
                )

            steg_bgr = cv2.imread(output_path)
            dim_str = ""
            if steg_bgr is not None:
                dim_str = f" ({steg_bgr.shape[1]}x{steg_bgr.shape[0]} px)"
            is_custom = bool(cnn_custom_path if pipeline_mode == "CNN/AES (trained)" else custom_cover_path)
            st.success(f"Steg image created successfully{dim_str}! Video is embedded inside the cover image.")
            st.image(output_path, caption="Steg Image (Hidden Video Embedded Inside)", width=PREVIEW_WIDTH)
            st.download_button(
                label="Download steg image",
                data=load_binary(output_path),
                file_name="steg_image.png",
                mime="image/png",
            )

            cover_path = os.path.join(ARTIFACTS_DIR, "cover.png")
            mask_path = os.path.join(ARTIFACTS_DIR, "mask.png")
            vector_path = os.path.join(ARTIFACTS_DIR, "cover_vector.npy")

            cols = st.columns(3)
            if os.path.exists(cover_path):
                cover_cap = "Uploaded Custom Cover Image" if is_custom else "Autogenerated Cover Image"
                cols[0].image(cover_path, caption=cover_cap, width=THUMB_WIDTH)
            if os.path.exists(mask_path):
                cols[1].image(mask_path, caption="CNN Mask (Edge Map)", width=THUMB_WIDTH)
            if os.path.exists(vector_path):
                cols[2].write("Vectorized cover saved:")
                cols[2].code(vector_path)
            if pipeline_mode == "LSB (mosaic)":
                try:
                    steg_bgr = cv2.imread(output_path)
                    if steg_bgr is not None:
                        steg_rgb = cv2.cvtColor(steg_bgr, cv2.COLOR_BGR2RGB)
                        meta = decode_metadata(steg_rgb)
                        st.write("Embedded metadata:")
                        st.json(meta)
                except Exception:
                    st.info("Metadata could not be decoded from this LSB steg image.")
            else:
                st.info("CNN/AES mode does not use LSB metadata fields.")

with tab_reveal:
    st.subheader("Reveal: Extract Hidden Video")
    render_pipeline("reveal video")
    reveal_types = ["png", "jpg", "jpeg"]
    steg_upload = st.file_uploader("Upload steg image", type=reveal_types, key="steg")
    reveal_use_mask = st.checkbox("Use CNN mask (legacy option)", value=False)
    if pipeline_mode == "LSB (mosaic)":
        st.caption("LSB reveal now uses robust full-frame extraction for better recovery quality.")
    skip_checksum = False
    if pipeline_mode == "CNN/AES (trained)":
        with st.expander("Advanced CNN debug", expanded=False):
            skip_checksum = st.checkbox("Skip AES checksum verification", value=False)
            st.caption("Keep this OFF unless you are debugging a custom model.")

    fps_hint = 0.0
    reveal_passphrase = ""
    is_encrypted = False
    
    if steg_upload is not None:
        st.image(steg_upload, caption="Steg Image", width=PREVIEW_WIDTH)
        steg_path_tmp = save_upload_to_temp(steg_upload)
        st.session_state["steg_tmp_path"] = steg_path_tmp
        if pipeline_mode == "LSB (mosaic)":
            try:
                steg_bgr = cv2.imread(steg_path_tmp)
                if steg_bgr is not None:
                    steg_rgb = cv2.cvtColor(steg_bgr, cv2.COLOR_BGR2RGB)
                    meta = decode_metadata(steg_rgb)
                    fps_hint = meta["fps100"] / 100.0
                    
                    display_meta = {k: v for k, v in meta.items() if k not in ("nonce", "tag")}
                    st.write("Embedded metadata:")
                    st.json(display_meta)
                    
                    if meta.get("is_encrypted", 0) == 1:
                        is_encrypted = True
            except Exception:
                fps_hint = 0.0
        else:
            st.info("CNN/AES mode does not expose LSB metadata in the image.")
            is_encrypted = True

    if is_encrypted:
        st.warning("🔒 This steganography video is AES Encrypted!")
        reveal_passphrase = st.text_input("Enter AES Decryption Key", type="password", key="reveal_pass")

    fps_override = st.number_input(
        "FPS Override (optional)",
        min_value=0.0,
        max_value=120.0,
        value=float(fps_hint),
        step=1.0,
    )

    if st.button("Run Reveal", type="primary", disabled=steg_upload is None):
        with st.spinner("Revealing hidden video..."):
            steg_path = st.session_state.get("steg_tmp_path") or save_upload_to_temp(steg_upload)
            output_path = os.path.join(tempfile.gettempdir(), "revealed_output.mp4")

            try:
                if pipeline_mode == "CNN/AES (trained)":
                    if not model_path:
                        st.error("Model path is required for CNN/AES pipeline.")
                        st.stop()
                    if not reveal_passphrase:
                        st.error("AES passphrase is required to decrypt this video.")
                        st.stop()
                    reveal_video_from_steg_cnn(
                        steg_path,
                        output_path,
                        model_path,
                        reveal_passphrase,
                        fps=fps_override or 8.0,
                        verify_checksum=not skip_checksum,
                    )
                else:
                    if is_encrypted and not reveal_passphrase:
                        st.error("AES passphrase is required to decrypt this video.")
                        st.stop()
                    reveal_video_from_image(
                        steg_path,
                        output_path,
                        bits,
                        fps_override,
                        postprocess,
                        use_mask=reveal_use_mask,
                        passphrase=reveal_passphrase,
                    )
            except ValueError as e:
                st.error(
                    f"Reveal failed: {e}. Use the same passphrase as embed and keep checksum verification enabled."
                )
                st.stop()
            except RuntimeError as e:
                st.error(
                    f"Reveal failed: {e}"
                )
                st.stop()

            st.success("Reveal complete.")
            st.video(output_path)
            st.download_button(
                label="Download revealed video",
                data=load_binary(output_path),
                file_name="revealed_video.mp4",
                mime="video/mp4",
            )

st.markdown("---")
st.caption("Note: This is a deterministic CNN-style mask. You can replace it with a trained model later.")
