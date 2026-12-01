# Video Steganography (Workflow-Matched)

This project follows the exact workflow you specified:

`upload video -> frames -> autogenerate cover image -> vectorization -> CNN -> video hide -> steg image`

`steg image -> reveal`

It is a **working, end-to-end baseline** with a deterministic CNN-based mask (Sobel-style conv filters) for hiding and revealing. The CNN stage is explicit in the code, so the pipeline aligns with the diagram and can be swapped later for a trained model.

## What It Does
- **Upload video**: provide a single input video.
- **Frames**: extract frames from the video.
- **Autogenerate cover image**: create a cover image from the average of frames.
- **Vectorization**: flatten the cover image and store the vector to disk.
- **CNN**: compute a texture mask using a small CNN (fixed conv kernels) to decide where to embed.
- **Video hide**: pack frames into a mosaic image and embed into the cover using masked LSB embedding.
- **Steg image**: save a single stego image that contains the hidden video.
- **Reveal**: extract and reconstruct the hidden frames from the stego image.

## Quick Start
```bash
pip install -r requirements.txt

# Hide video (creates steg image)
python steg.py embed --input input.mp4 --output steg.png --cover-mode abstract --bits 4

# Reveal hidden video from steg image (with cleanup)
python steg.py reveal --steg steg.png --output revealed.mp4 --postprocess
```

## Streamlit UI
```bash
streamlit run app.py
```
Then upload a video and run the embed/reveal workflow from the browser.

Artifacts are saved to `artifacts/`:
- `artifacts/cover.png`
- `artifacts/cover_vector.npy`
- `artifacts/mask.png`

## Notes
- The CNN stage is deterministic and not trained; it uses fixed convolution kernels to generate a mask.
- You can replace the CNN mask with a trained model later without changing the rest of the workflow.
- The stego image quality and recovery quality depend on `--bits` (default 2 LSBs).
- Frames are resized to a square mosaic using `--tile` (default 64). Recovered video is resized back to the original frame size stored in metadata.
- For high clarity, use more bits and disable the CNN mask (embeds across all pixels). For better stealth, enable `--use-mask`.
- The default cover mode is `abstract` so the cover image doesn't resemble the hidden video.
- For extra clarity on reveal, use `--postprocess` to denoise and sharpen frames.

## Example
```bash
python steg.py embed --input secret_video.mp4 --output steg_video.mp4 --bits 2
python steg.py reveal --steg steg_video.mp4 --output recovered.mp4 --bits 2
```
