import argparse
import math
import os
from typing import List, Tuple, Dict

import numpy as np
import cv2

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


def ensure_dir(path: str) -> None:
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def extract_frames(
    video_path: str,
    max_seconds: float = 0.0,
    frame_stride: int = 1,
) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    if frame_stride < 1:
        frame_stride = 1
    max_frames = 0
    if max_seconds and max_seconds > 0:
        max_frames = int(round(max_seconds * fps))
    frames = []
    frame_idx = 0
    kept = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_stride > 1 and (frame_idx % frame_stride) != 0:
            frame_idx += 1
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        kept += 1
        frame_idx += 1
        if max_frames and kept >= max_frames:
            break
    cap.release()
    if not frames:
        raise RuntimeError("No frames extracted from input video.")
    return frames, fps / frame_stride


def save_video(frames: List[np.ndarray], fps: float, output_path: str) -> None:
    height, width, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {output_path}")
    for frame in frames:
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()


def generate_cover_image(frames: List[np.ndarray], mode: str) -> np.ndarray:
    stack = np.stack(frames, axis=0).astype(np.float32)
    avg = np.mean(stack, axis=0)
    avg = np.clip(avg, 0, 255).astype(np.uint8)

    if mode == "average":
        return avg

    # Abstract cover: heavily stylized so it doesn't reveal video content.
    h, w, _ = avg.shape
    down = cv2.resize(avg, (24, 24), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (w, h), interpolation=cv2.INTER_NEAREST)
    blur = cv2.GaussianBlur(up, (21, 21), 0)

    hsv = cv2.cvtColor(blur, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + 90.0) % 180.0
    hsv[..., 1] = np.clip(hsv[..., 1] * 0.65, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * 0.95, 0, 255)
    stylized = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    rng = np.random.default_rng(12345)
    noise = rng.integers(-6, 7, size=stylized.shape, dtype=np.int16)
    stylized = np.clip(stylized.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return stylized


def vectorize_image(img: np.ndarray, path: str) -> np.ndarray:
    vec = img.reshape(-1).astype(np.float32) / 255.0
    np.save(path, vec)
    return vec


def compute_mask_torch(img: np.ndarray) -> np.ndarray:
    # Deterministic Sobel CNN mask
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    x = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)

    sobel_x = torch.tensor([[[-1.0, 0.0, 1.0],
                             [-2.0, 0.0, 2.0],
                             [-1.0, 0.0, 1.0]]])
    sobel_y = torch.tensor([[[-1.0, -2.0, -1.0],
                             [0.0, 0.0, 0.0],
                             [1.0, 2.0, 1.0]]])
    sobel_x = sobel_x.unsqueeze(0)
    sobel_y = sobel_y.unsqueeze(0)

    gx = F.conv2d(x, sobel_x, padding=1)
    gy = F.conv2d(x, sobel_y, padding=1)
    edge = torch.sqrt(gx * gx + gy * gy)

    edge_np = edge.squeeze(0).squeeze(0).numpy()
    thresh = float(edge_np.mean())
    mask = (edge_np > thresh).astype(np.uint8)
    return mask


def compute_mask_cv2(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 64, 128)
    mask = (edges > 0).astype(np.uint8)
    return mask


def compute_mask(img: np.ndarray) -> np.ndarray:
    if TORCH_AVAILABLE:
        return compute_mask_torch(img)
    return compute_mask_cv2(img)


def pack_frames_to_mosaic(
    frames: List[np.ndarray],
    tile_w: int,
    tile_h: int,
) -> Tuple[np.ndarray, int, int, int]:
    if tile_w <= 0 or tile_h <= 0:
        raise ValueError("tile size must be > 0")

    resized = [cv2.resize(f, (tile_w, tile_h)) for f in frames]
    count = len(resized)
    cols = int(math.ceil(math.sqrt(count)))
    rows = int(math.ceil(count / cols))

    mosaic = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for idx, frame in enumerate(resized):
        r = idx // cols
        c = idx % cols
        y0 = r * tile_h
        x0 = c * tile_w
        mosaic[y0:y0 + tile_h, x0:x0 + tile_w] = frame
    return mosaic, rows, cols, count


def unpack_mosaic_to_frames(
    mosaic: np.ndarray,
    rows: int,
    cols: int,
    tile_w: int,
    tile_h: int,
    count: int,
) -> List[np.ndarray]:
    frames = []
    for idx in range(count):
        r = idx // cols
        c = idx % cols
        y0 = r * tile_h
        x0 = c * tile_w
        tile_img = mosaic[y0:y0 + tile_h, x0:x0 + tile_w]
        frames.append(tile_img)
    return frames


def tile_cover_from_frames(
    frames: List[np.ndarray],
    tile_w: int,
    tile_h: int,
    rows: int,
    cols: int,
    mode: str,
) -> np.ndarray:
    resized = [cv2.resize(f, (tile_w, tile_h)) for f in frames]
    cover_tile = generate_cover_image(resized, mode)
    cover = np.tile(cover_tile, (rows, cols, 1))
    return cover


def _meta_capacity_pixels(width: int, height: int, bits_per_pixel: int, bit_length: int) -> int:
    pixels_needed = int(math.ceil(bit_length / bits_per_pixel))
    max_pixels = width * height
    if pixels_needed > max_pixels:
        raise RuntimeError("Stego image too small to store metadata.")
    return pixels_needed


def _meta_coords(width: int, height: int, pixels_needed: int) -> List[Tuple[int, int]]:
    coords = []
    for idx in range(pixels_needed):
        y = idx // width
        x = idx % width
        if y >= height:
            break
        coords.append((y, x))
    if len(coords) < pixels_needed:
        raise RuntimeError("Not enough pixels for metadata.")
    return coords


def encode_metadata(stego: np.ndarray, meta: Dict[str, int], nonce: bytes = b'\x00'*8, tag: bytes = b'\x00'*16) -> None:
    # 368 bits metadata stored in LSB2 of red channel
    bits_per_pixel = 2
    bit_length = 368
    height, width, _ = stego.shape
    pixels_needed = _meta_capacity_pixels(width, height, bits_per_pixel, bit_length)
    coords = _meta_coords(width, height, pixels_needed)

    magic = 0x5354  # 'ST'
    version = 3
    tile_h = int(meta.get("tile_h", 0))
    is_enc = int(meta.get("is_encrypted", 0))
    
    fields = [
        (magic, 16),
        (version, 8),
        (meta["count"], 32),
        (meta["rows"], 16),
        (meta["cols"], 16),
        (meta["tile"], 16),
        (meta["fps100"], 16),
        (meta["orig_w"], 16),
        (meta["orig_h"], 16),
        (tile_h, 16),
        (is_enc, 8),
    ]

    bits = []
    for value, size in fields:
        for shift in range(size - 1, -1, -1):
            bits.append((value >> shift) & 1)

    for b in nonce:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)
            
    for b in tag:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)

    if len(bits) != bit_length:
        raise RuntimeError("Metadata bit packing error.")

    bit_idx = 0
    for (y, x) in coords:
        red = int(stego[y, x, 0])
        b0 = bits[bit_idx]
        b1 = bits[bit_idx + 1]
        bit_idx += 2
        red = (red & 0xFC) | (b0 << 1) | b1
        stego[y, x, 0] = red


def decode_metadata(stego: np.ndarray) -> Dict[str, int]:
    bits_per_pixel = 2
    # Since older versions used 168 bits, we'll read up to 368 bits and check version
    bit_length = 368
    height, width, _ = stego.shape
    try:
        pixels_needed = _meta_capacity_pixels(width, height, bits_per_pixel, bit_length)
        coords = _meta_coords(width, height, pixels_needed)
    except RuntimeError:
        # Fallback to older length format if image is extremely small
        bit_length = 168
        pixels_needed = _meta_capacity_pixels(width, height, bits_per_pixel, bit_length)
        coords = _meta_coords(width, height, pixels_needed)

    bits = []
    for (y, x) in coords:
        red = int(stego[y, x, 0])
        bits.append((red >> 1) & 1)
        bits.append(red & 1)

    def read_bits(start: int, size: int) -> int:
        value = 0
        for i in range(size):
            value = (value << 1) | bits[start + i]
        return value

    magic = read_bits(0, 16)
    version = read_bits(16, 8)
    if magic != 0x5354 or version not in (1, 2, 3):
        raise RuntimeError("Metadata not found or invalid.")

    count = read_bits(24, 32)
    rows = read_bits(56, 16)
    cols = read_bits(72, 16)
    tile = read_bits(88, 16)
    fps100 = read_bits(104, 16)
    orig_w = read_bits(120, 16)
    orig_h = read_bits(136, 16)
    tile_h = read_bits(152, 16)
    if version == 1 or tile_h == 0:
        tile_h = tile
        
    is_enc = 0
    nonce = b''
    tag = b''
    
    if version == 3:
        is_enc = read_bits(168, 8)
        
        nonce_bytes = []
        for i in range(8):
            nonce_bytes.append(read_bits(176 + i*8, 8))
        nonce = bytes(nonce_bytes)
        
        tag_bytes = []
        for i in range(16):
            tag_bytes.append(read_bits(240 + i*8, 8))
        tag = bytes(tag_bytes)

    return {
        "count": count,
        "rows": rows,
        "cols": cols,
        "tile": tile,
        "tile_h": tile_h,
        "fps100": fps100,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "is_encrypted": is_enc,
        "nonce": nonce,
        "tag": tag,
    }


def zero_meta_region(mask: np.ndarray) -> np.ndarray:
    bits_per_pixel = 2
    bit_length = 368
    height, width = mask.shape
    try:
        pixels_needed = _meta_capacity_pixels(width, height, bits_per_pixel, bit_length)
        coords = _meta_coords(width, height, pixels_needed)
    except RuntimeError:
        return mask
    mask_out = mask.copy()
    for (y, x) in coords:
        mask_out[y, x] = 0
    return mask_out


def embed_lsb(cover: np.ndarray, secret: np.ndarray, mask: np.ndarray, bits: int) -> np.ndarray:
    if cover.shape != secret.shape:
        secret = cv2.resize(secret, (cover.shape[1], cover.shape[0]))

    cover_out = cover.copy()
    mask3 = np.stack([mask, mask, mask], axis=-1).astype(bool)

    shift = 8 - bits
    secret_q = (secret >> shift) & ((1 << bits) - 1)

    clear_mask = 0xFF ^ ((1 << bits) - 1)
    cover_out = cover_out & clear_mask
    cover_out[mask3] = cover_out[mask3] | secret_q[mask3]

    return cover_out


def extract_lsb(stego: np.ndarray, mask: np.ndarray, bits: int) -> np.ndarray:
    mask3 = np.stack([mask, mask, mask], axis=-1).astype(bool)
    extracted = stego & ((1 << bits) - 1)
    secret = extracted << (8 - bits)
    secret[~mask3] = 0
    return secret.astype(np.uint8)


def save_debug_artifacts(cover: np.ndarray, mask: np.ndarray, artifacts_dir: str) -> None:
    ensure_dir(artifacts_dir)
    cv2.imwrite(os.path.join(artifacts_dir, "cover.png"), cv2.cvtColor(cover, cv2.COLOR_RGB2BGR))
    mask_img = (mask * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(artifacts_dir, "mask.png"), mask_img)


def embed_video_to_image(
    input_path: str,
    output_path: str,
    bits: int,
    artifacts_dir: str,
    tile: int,
    cover_mode: str,
    use_mask: bool,
    max_seconds: float = 0.0,
    frame_stride: int = 1,
    custom_cover_path: str = None,
    passphrase: str = "",
) -> None:
    frames, fps = extract_frames(input_path, max_seconds=max_seconds, frame_stride=frame_stride)

    ensure_dir(artifacts_dir)
    orig_h, orig_w, _ = frames[0].shape
    count = len(frames)
    cols = int(math.ceil(math.sqrt(count)))
    rows = int(math.ceil(count / cols))

    custom_cover_rgb = None
    if custom_cover_path and os.path.exists(custom_cover_path):
        custom_cover_bgr = cv2.imread(custom_cover_path)
        if custom_cover_bgr is not None:
            custom_cover_rgb = cv2.cvtColor(custom_cover_bgr, cv2.COLOR_BGR2RGB)

    if custom_cover_rgb is not None:
        cov_h, cov_w, _ = custom_cover_rgb.shape
        tile_w = max(1, cov_w // cols)
        tile_h = max(1, cov_h // rows)
        mosaic = np.zeros((cov_h, cov_w, 3), dtype=np.uint8)
        for idx, frame in enumerate(frames):
            r = idx // cols
            c = idx % cols
            y0 = r * tile_h
            x0 = c * tile_w
            tile_img = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            mosaic[y0:y0 + tile_h, x0:x0 + tile_w] = tile_img
        cover = custom_cover_rgb
    else:
        if orig_w >= orig_h:
            tile_w = tile
            tile_h = max(1, int(round(tile * (orig_h / orig_w))))
        else:
            tile_h = tile
            tile_w = max(1, int(round(tile * (orig_w / orig_h))))
        mosaic, rows, cols, count = pack_frames_to_mosaic(frames, tile_w, tile_h)
        cover = tile_cover_from_frames(frames, tile_w, tile_h, rows, cols, cover_mode)

    nonce = b'\x00'*8
    tag = b'\x00'*16
    is_encrypted = 0
    
    if passphrase:
        from crypto_utils import derive_key
        from Crypto.Cipher import AES
        import hashlib
        
        is_encrypted = 1
        key = derive_key(passphrase)
        nonce = os.urandom(8)
        cipher = AES.new(key, AES.MODE_CTR, nonce=nonce)
        encrypted_bytes = cipher.encrypt(mosaic.tobytes())
        # Cryptographically bind the password key to the signature tag
        tag = hashlib.sha256(key + encrypted_bytes).digest()[:16]
        mosaic = np.frombuffer(encrypted_bytes, dtype=np.uint8).reshape(mosaic.shape)

    vectorize_image(cover, os.path.join(artifacts_dir, "cover_vector.npy"))

    if use_mask:
        debug_mask = compute_mask(cover)
    else:
        debug_mask = np.ones((cover.shape[0], cover.shape[1]), dtype=np.uint8)
    debug_mask = zero_meta_region(debug_mask)
    save_debug_artifacts(cover, debug_mask, artifacts_dir)

    payload_mask = np.ones((cover.shape[0], cover.shape[1]), dtype=np.uint8)
    payload_mask = zero_meta_region(payload_mask)
    steg = embed_lsb(cover, mosaic, payload_mask, bits)
    meta = {
        "count": count,
        "rows": rows,
        "cols": cols,
        "tile": tile_w,
        "tile_h": tile_h,
        "fps100": int(round(fps * 100.0)),
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "is_encrypted": is_encrypted,
    }
    encode_metadata(steg, meta, nonce, tag)
    cv2.imwrite(output_path, cv2.cvtColor(steg, cv2.COLOR_RGB2BGR))


def postprocess_frame(frame: np.ndarray) -> np.ndarray:
    denoised = cv2.fastNlMeansDenoisingColored(frame, None, 6, 6, 7, 21)
    blur = cv2.GaussianBlur(denoised, (0, 0), 1.2)
    sharpened = cv2.addWeighted(denoised, 1.4, blur, -0.4, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def reveal_video_from_image(
    steg_path: str,
    output_path: str,
    bits: int,
    fps_override: float = 0.0,
    postprocess: bool = False,
    use_mask: bool = False,
    passphrase: str = "",
) -> None:
    steg_bgr = cv2.imread(steg_path)
    if steg_bgr is None:
        raise RuntimeError(f"Failed to open stego image: {steg_path}")
    steg = cv2.cvtColor(steg_bgr, cv2.COLOR_BGR2RGB)

    meta = decode_metadata(steg)
    mask = np.ones((steg.shape[0], steg.shape[1]), dtype=np.uint8)
    mask = zero_meta_region(mask)
    mosaic = extract_lsb(steg, mask, bits)
    
    if meta.get("is_encrypted", 0) == 1:
        if not passphrase:
            raise ValueError("This video is AES encrypted. A passphrase is required.")
        from crypto_utils import derive_key
        from Crypto.Cipher import AES
        import hashlib
        
        expected_tag = meta["tag"]
        nonce = meta["nonce"]
        mosaic_bytes = mosaic.tobytes()
        
        key = derive_key(passphrase)
        # Verify the raw encrypted bytes AND the password key match the signature
        computed_tag = hashlib.sha256(key + mosaic_bytes).digest()[:16]
        if computed_tag != expected_tag:
            raise ValueError("Decryption key is wrong or the stego image is corrupted!")
            
        cipher = AES.new(key, AES.MODE_CTR, nonce=nonce)
        decrypted_bytes = cipher.decrypt(mosaic_bytes)
        mosaic = np.frombuffer(decrypted_bytes, dtype=np.uint8).reshape(mosaic.shape)

    frames = unpack_mosaic_to_frames(
        mosaic,
        meta["rows"],
        meta["cols"],
        meta["tile"],
        meta["tile_h"],
        meta["count"],
    )
    if meta.get("orig_w", 0) > 0 and meta.get("orig_h", 0) > 0:
        frames = [cv2.resize(f, (meta["orig_w"], meta["orig_h"])) for f in frames]
    if postprocess:
        frames = [postprocess_frame(f) for f in frames]

    fps = fps_override if fps_override > 0 else meta["fps100"] / 100.0
    save_video(frames, fps, output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Video Steganography Pipeline (Workflow-Matched)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    embed = sub.add_parser("embed", help="Hide a video into a generated cover image (steg image)")
    embed.add_argument("--input", required=True, help="Input video path")
    embed.add_argument("--output", required=True, help="Output steg image path (png)")
    embed.add_argument("--bits", type=int, default=4, help="Number of LSB bits to embed per channel")
    embed.add_argument("--artifacts", default="artifacts", help="Artifacts directory")
    embed.add_argument("--tile", type=int, default=64, help="Tile size for each frame in mosaic")
    embed.add_argument("--cover-mode", choices=["abstract", "average"], default="abstract", help="Cover image style")
    embed.add_argument("--use-mask", action="store_true", help="Generate CNN mask artifact (payload embedding remains full-frame)")
    embed.add_argument("--max-seconds", type=float, default=0.0, help="Limit duration to embed (0 = full)")
    embed.add_argument("--frame-stride", type=int, default=1, help="Keep every Nth frame")
    embed.add_argument("--custom-cover", default=None, help="Optional path to custom cover image")
    embed.add_argument("--passphrase", default="", help="Optional AES encryption password")

    reveal = sub.add_parser("reveal", help="Reveal hidden video from steg image")
    reveal.add_argument("--steg", required=True, help="Steg image path (png)")
    reveal.add_argument("--output", required=True, help="Output recovered video path")
    reveal.add_argument("--bits", type=int, default=2, help="Number of LSB bits used during embedding")
    reveal.add_argument("--fps", type=float, default=0.0, help="Override FPS (optional)")
    reveal.add_argument("--postprocess", action="store_true", help="Apply denoise + sharpen to recovered frames")
    reveal.add_argument("--use-mask", action="store_true", help="Legacy option (full-frame extraction is used)")
    reveal.add_argument("--passphrase", default="", help="Optional AES decryption passphrase")

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.cmd == "embed":
        embed_video_to_image(
            args.input,
            args.output,
            args.bits,
            args.artifacts,
            args.tile,
            args.cover_mode,
            args.use_mask,
            max_seconds=args.max_seconds,
            frame_stride=args.frame_stride,
            custom_cover_path=args.custom_cover,
            passphrase=args.passphrase,
        )
        print("Embed complete:")
        print(f"  input:  {args.input}")
        print(f"  output: {args.output}")
        print(f"  bits:   {args.bits}")
        print(f"  tile:   {args.tile}")
        print(f"  cover:  {args.cover_mode}")
        if args.custom_cover:
            print(f"  custom_cover: {args.custom_cover}")
        print(f"  mask:   {'on' if args.use_mask else 'off'}")
        print(f"  artifacts: {args.artifacts}")
    elif args.cmd == "reveal":
        reveal_video_from_image(
            args.steg,
            args.output,
            args.bits,
            args.fps,
            args.postprocess,
            use_mask=args.use_mask,
            passphrase=args.passphrase,
        )
        print("Reveal complete:")
        print(f"  steg:   {args.steg}")
        print(f"  output: {args.output}")
        print(f"  bits:   {args.bits}")


if __name__ == "__main__":
    main()
