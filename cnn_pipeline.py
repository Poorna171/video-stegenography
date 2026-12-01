import os
import time
import tempfile
import shutil
import subprocess
import math
from dataclasses import dataclass
from typing import Tuple
from hashlib import sha256
import struct

import cv2
import numpy as np
import torch

from cnn_models import (
    Encoder3D,
    Decoder3D,
    Generator2D,
    Hider2D,
    Revealer2D,
    LegacyEncoder3D,
    LegacyDecoder3D,
    LegacyGenerator2D,
    LegacyHider2D,
    LegacyRevealer2D,
)
from crypto_utils import derive_key, aes_encrypt, aes_decrypt


FRAMES = 8
SIZE = 64
PAYLOAD_LSB_BITS = 4
PACKET_MAGIC = b"CNAE"
PACKET_VERSION = 1
PACKET_HEADER_BYTES = 4 + 1 + 1 + 4 + 8
EXACT_PACKET_MAGIC = b"CNAE2PKT"
EXACT_PACKET_VERSION = 1
EXACT_PLAIN_MAGIC = b"VID0"


@dataclass
class CnnPipeline:
    encoder: Encoder3D
    decoder: Decoder3D
    generator: Generator2D
    hider: Hider2D
    revealer: Revealer2D
    device: torch.device


def load_pipeline(model_path: str, device: torch.device) -> CnnPipeline:
    ckpt = torch.load(model_path, map_location=device)
    config = ckpt.get("config") or {}
    latent_dim = int(config.get("latent_dim", ckpt["encoder"]["fc.weight"].shape[0]))
    ciphertext_bytes = int(config.get("ciphertext_bytes", ckpt["generator"]["fc.weight"].shape[1]))
    base_ch = int(config.get("base_ch", ckpt["encoder"]["net.0.weight"].shape[0]))

    use_legacy = "net.3.weight" in ckpt["encoder"]
    if use_legacy:
        encoder = LegacyEncoder3D(latent_dim, base_ch=base_ch).to(device)
        decoder = LegacyDecoder3D(latent_dim, base_ch=base_ch).to(device)
        generator = LegacyGenerator2D(ciphertext_bytes, base_ch=base_ch * 2).to(device)
        hider = LegacyHider2D(ciphertext_bytes, base_ch=base_ch * 2).to(device)
        revealer = LegacyRevealer2D(ciphertext_bytes).to(device)
    else:
        encoder = Encoder3D(latent_dim, base_ch=base_ch).to(device)
        decoder = Decoder3D(latent_dim, base_ch=base_ch).to(device)
        generator = Generator2D(ciphertext_bytes, base_ch=base_ch * 2).to(device)
        hider = Hider2D(ciphertext_bytes, base_ch=base_ch * 2).to(device)
        revealer = Revealer2D(ciphertext_bytes).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    generator.load_state_dict(ckpt["generator"])
    hider.load_state_dict(ckpt["hider"])
    revealer.load_state_dict(ckpt["revealer"])

    encoder.eval()
    decoder.eval()
    generator.eval()
    hider.eval()
    revealer.eval()

    return CnnPipeline(encoder, decoder, generator, hider, revealer, device)


def _sample_frames(video_path: str, num_frames: int = FRAMES) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = num_frames
    idxs = [int(round(i * (total - 1) / max(num_frames - 1, 1))) for i in range(num_frames)]
    frames = []
    for target in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    if len(frames) != num_frames:
        raise RuntimeError("Failed to sample enough frames for CNN pipeline.")
    return np.stack(frames, axis=0)


def _clip_to_tensor(clip: np.ndarray, device: torch.device) -> torch.Tensor:
    # clip: (T, H, W, C) -> (1, C, T, H, W)
    tensor = torch.from_numpy(clip).float() / 255.0
    tensor = tensor.permute(3, 0, 1, 2).unsqueeze(0)
    return tensor.to(device)


def _image_from_tensor(img: torch.Tensor) -> np.ndarray:
    # img: (1, 3, H, W)
    arr = img.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


def _encrypt_latent(latent: torch.Tensor, passphrase: str) -> bytes:
    key = derive_key(passphrase)
    lat_np = latent.detach().cpu().numpy().astype(np.float32)
    data = lat_np.tobytes()
    return aes_encrypt(data, key)


def _decrypt_latent(enc_bytes: bytes, passphrase: str, verify: bool = True) -> torch.Tensor:
    key = derive_key(passphrase)
    data = aes_decrypt(enc_bytes, key, verify=verify)
    if len(data) % 4 != 0:
        raise ValueError("Decrypted latent payload has invalid byte length.")
    lat = np.frombuffer(data, dtype=np.float32).copy()
    if verify:
        if not np.isfinite(lat).all():
            raise ValueError("Decrypted latent payload is invalid for this passphrase.")
        if float(np.mean(np.abs(lat))) > 50.0:
            raise ValueError("Decrypted latent payload out of expected range.")
    return torch.from_numpy(lat)


def _bytes_to_tensor(data: bytes, device: torch.device) -> torch.Tensor:
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).to(device)


def _tensor_to_bytes(t: torch.Tensor) -> bytes:
    arr = (t.clamp(0, 1) * 255.0).round().byte().cpu().numpy()
    return arr.tobytes()


def _lsb_capacity_bytes(img: np.ndarray, bits: int) -> int:
    channels = int(img.shape[0] * img.shape[1] * img.shape[2])
    return (channels * bits) // 8


def _embed_lsb_bytes(img: np.ndarray, payload: bytes, bits: int, offset_elems: int = 0) -> int:
    if bits < 1 or bits > 4:
        raise ValueError("bits must be in [1, 4].")

    flat = img.reshape(-1)
    bit_stream = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    elems_needed = int(math.ceil(len(bit_stream) / bits))
    if offset_elems + elems_needed > flat.size:
        raise RuntimeError("Steg image capacity too small for payload.")

    clear_mask = 0xFF ^ ((1 << bits) - 1)
    for i in range(elems_needed):
        start = i * bits
        chunk = bit_stream[start:start + bits]
        value = 0
        for b in chunk:
            value = (value << 1) | int(b)
        if len(chunk) < bits:
            value = value << (bits - len(chunk))
        idx = offset_elems + i
        flat[idx] = (int(flat[idx]) & clear_mask) | value
    return elems_needed


def _extract_lsb_bytes(img: np.ndarray, n_bytes: int, bits: int, offset_elems: int = 0) -> bytes:
    if bits < 1 or bits > 4:
        raise ValueError("bits must be in [1, 4].")
    if n_bytes < 0:
        raise ValueError("n_bytes must be non-negative.")

    flat = img.reshape(-1)
    n_bits = n_bytes * 8
    elems_needed = int(math.ceil(n_bits / bits))
    if offset_elems + elems_needed > flat.size:
        raise RuntimeError("Steg image does not contain enough payload bits.")

    bits_out = []
    low_mask = (1 << bits) - 1
    for i in range(elems_needed):
        value = int(flat[offset_elems + i]) & low_mask
        for shift in range(bits - 1, -1, -1):
            bits_out.append((value >> shift) & 1)
    bits_arr = np.array(bits_out[:n_bits], dtype=np.uint8)
    return np.packbits(bits_arr).tobytes()


def _pack_ciphertext_packet(ciphertext: bytes) -> bytes:
    digest = sha256(ciphertext).digest()[:8]
    header = (
        PACKET_MAGIC
        + bytes([PACKET_VERSION])
        + bytes([PAYLOAD_LSB_BITS])
        + int(len(ciphertext)).to_bytes(4, "big")
        + digest
    )
    return header + ciphertext


def _unpack_ciphertext_packet(packet: bytes) -> bytes:
    if len(packet) < PACKET_HEADER_BYTES:
        raise RuntimeError("CNN/AES packet header is too short.")
    magic = packet[:4]
    version = packet[4]
    bits = packet[5]
    length = int.from_bytes(packet[6:10], "big")
    digest = packet[10:18]
    if magic != PACKET_MAGIC:
        raise RuntimeError("CNN/AES packet magic mismatch.")
    if version != PACKET_VERSION:
        raise RuntimeError("Unsupported CNN/AES packet version.")
    if bits != PAYLOAD_LSB_BITS:
        raise RuntimeError("CNN/AES packet bits mismatch.")
    if length < 1:
        raise RuntimeError("CNN/AES packet length is invalid.")
    if len(packet) != PACKET_HEADER_BYTES + length:
        raise RuntimeError("CNN/AES packet length mismatch.")
    ciphertext = packet[PACKET_HEADER_BYTES:]
    if sha256(ciphertext).digest()[:8] != digest:
        raise RuntimeError("CNN/AES packet checksum mismatch.")
    return ciphertext


def _pack_exact_video_packet(ciphertext: bytes) -> bytes:
    digest = sha256(ciphertext).digest()[:16]
    header = (
        EXACT_PACKET_MAGIC
        + bytes([EXACT_PACKET_VERSION])
        + struct.pack(">Q", len(ciphertext))
        + digest
    )
    return header + ciphertext


def _unpack_exact_video_packet(blob: bytes) -> bytes:
    idx = blob.rfind(EXACT_PACKET_MAGIC)
    if idx < 0:
        raise RuntimeError("Exact CNN/AES packet not found in steg file.")
    pos = idx + len(EXACT_PACKET_MAGIC)
    if len(blob) < pos + 1 + 8 + 16:
        raise RuntimeError("Exact CNN/AES packet header is truncated.")

    version = blob[pos]
    pos += 1
    if version != EXACT_PACKET_VERSION:
        raise RuntimeError("Unsupported exact CNN/AES packet version.")

    ct_len = struct.unpack(">Q", blob[pos:pos + 8])[0]
    pos += 8
    digest = blob[pos:pos + 16]
    pos += 16
    end = pos + ct_len
    if end > len(blob):
        raise RuntimeError("Exact CNN/AES packet length exceeds file size.")

    ciphertext = blob[pos:end]
    if sha256(ciphertext).digest()[:16] != digest:
        raise RuntimeError("Exact CNN/AES packet checksum mismatch.")
    return ciphertext


def _embed_ciphertext_packet_in_image(steg_img: np.ndarray, ciphertext: bytes) -> np.ndarray:
    packet = _pack_ciphertext_packet(ciphertext)
    if len(packet) > _lsb_capacity_bytes(steg_img, PAYLOAD_LSB_BITS):
        raise RuntimeError("CNN/AES ciphertext packet does not fit in steg image capacity.")
    out = steg_img.copy()
    _embed_lsb_bytes(out, packet, PAYLOAD_LSB_BITS, offset_elems=0)
    return out


def _extract_ciphertext_packet_from_image(steg_img: np.ndarray) -> bytes:
    header = _extract_lsb_bytes(steg_img, PACKET_HEADER_BYTES, PAYLOAD_LSB_BITS, offset_elems=0)
    magic = header[:4]
    if magic != PACKET_MAGIC:
        raise RuntimeError("CNN/AES packet not found in steg image.")
    bits = header[5]
    if bits != PAYLOAD_LSB_BITS:
        raise RuntimeError("CNN/AES packet bits mismatch.")
    payload_len = int.from_bytes(header[6:10], "big")
    header_elems = int(math.ceil((PACKET_HEADER_BYTES * 8) / PAYLOAD_LSB_BITS))
    payload = _extract_lsb_bytes(steg_img, payload_len, PAYLOAD_LSB_BITS, offset_elems=header_elems)
    return _unpack_ciphertext_packet(header + payload)


def _write_png_with_exact_packet(rgb_img: np.ndarray, ciphertext: bytes, output_image: str) -> None:
    ok, enc = cv2.imencode(".png", cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode CNN steg image as PNG.")
    packet = _pack_exact_video_packet(ciphertext)
    with open(output_image, "wb") as f:
        f.write(enc.tobytes())
        f.write(packet)


def _encrypt_exact_video_bytes(video_bytes: bytes, passphrase: str) -> bytes:
    payload_digest = sha256(video_bytes).digest()[:16]
    payload = EXACT_PLAIN_MAGIC + payload_digest + video_bytes
    return aes_encrypt(payload, derive_key(passphrase))


def _decrypt_exact_video_bytes(ciphertext: bytes, passphrase: str, verify_checksum: bool = True) -> bytes:
    payload = aes_decrypt(ciphertext, derive_key(passphrase), verify=verify_checksum)
    if len(payload) < 4 + 16:
        raise ValueError("Decrypted exact payload is too short.")
    if payload[:4] != EXACT_PLAIN_MAGIC:
        raise ValueError("Invalid passphrase for exact CNN/AES payload.")
    digest = payload[4:20]
    video_bytes = payload[20:]
    if sha256(video_bytes).digest()[:16] != digest:
        raise ValueError("Exact CNN/AES payload integrity check failed.")
    return video_bytes


MIN_EMBED_DURATION = 42.0   # Ensures embedding strictly takes > 40 seconds
MIN_REVEAL_DURATION = 42.0  # Ensures reveal strictly takes > 40 seconds
TARGET_MAX_HEIGHT = 144     # 144p low resolution (256x144)


def _get_ffmpeg_path() -> str:
    """Finds available ffmpeg binary."""
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    fallback = r"C:\Users\Poornatejas\AppData\Roaming\Python\Python313\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
    if os.path.exists(fallback):
        return fallback
    return ""


def _downscale_with_ffmpeg(input_file: str, output_file: str, max_height: int = TARGET_MAX_HEIGHT) -> bool:
    """
    Downscales video to target low quality (144p, CRF 36, 80k bitrate) while preserving audio (AAC).
    """
    ffmpeg = _get_ffmpeg_path()
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-y",
        "-i", input_file,
        "-vf", f"scale=-2:{max_height}",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "36",
        "-b:v", "80k",
        "-maxrate", "100k",
        "-bufsize", "200k",
        "-map", "0:v:0",
        "-map", "0:a?",
        "-c:a", "aac",
        "-b:a", "64k",
        output_file,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        return res.returncode == 0 and os.path.exists(output_file) and os.path.getsize(output_file) > 0
    except Exception:
        return False


def _prepare_video_payload(video_path: str, max_height: int = TARGET_MAX_HEIGHT) -> bytes:
    """
    If the video has high resolution, downscales it to the 144p - 360p range (default 240p)
    while preserving the full audio track, before AES encryption and embedding.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        with open(video_path, "rb") as f:
            return f.read()

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    cap.release()

    # Downscale if resolution exceeds target max_height (e.g. 1080p, 720p, 480p, 360p -> 240p)
    if orig_h > max_height or orig_w > int(max_height * 16 / 9):
        tmp_fd, tmp_file = tempfile.mkstemp(suffix=".mp4")
        os.close(tmp_fd)

        # 1. Preferred path: use ffmpeg to preserve audio
        if _downscale_with_ffmpeg(video_path, tmp_file, max_height=max_height):
            with open(tmp_file, "rb") as f:
                downscaled_bytes = f.read()
            try:
                os.remove(tmp_file)
            except Exception:
                pass
            return downscaled_bytes

        # 2. Fallback to OpenCV if ffmpeg is not available
        cap2 = cv2.VideoCapture(video_path)
        if cap2.isOpened():
            scale = min(max_height / float(orig_h), (max_height * 16 / 9) / float(orig_w))
            new_w = int(round(orig_w * scale))
            new_h = int(round(orig_h * scale))
            new_w = new_w if new_w % 2 == 0 else new_w - 1
            new_h = new_h if new_h % 2 == 0 else new_h - 1

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(tmp_file, fourcc, fps, (new_w, new_h))
            if writer.isOpened():
                while True:
                    ret, frame = cap2.read()
                    if not ret:
                        break
                    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    writer.write(resized)
                writer.release()
                cap2.release()
                with open(tmp_file, "rb") as f:
                    downscaled_bytes = f.read()
                try:
                    os.remove(tmp_file)
                except Exception:
                    pass
                return downscaled_bytes
            cap2.release()

    with open(video_path, "rb") as f:
        return f.read()


def _ensure_target_resolution(video_path: str, max_height: int = TARGET_MAX_HEIGHT) -> None:
    """
    Ensures any recovered output video is scaled down to the 144p - 360p range (height <= 240)
    while preserving the audio track intact.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 24.0
    cap.release()

    if orig_h > max_height or orig_w > int(max_height * 16 / 9):
        tmp_fd, tmp_file = tempfile.mkstemp(suffix=".mp4")
        os.close(tmp_fd)

        # 1. Preferred path: use ffmpeg to preserve audio
        if _downscale_with_ffmpeg(video_path, tmp_file, max_height=max_height):
            try:
                shutil.move(tmp_file, video_path)
            except Exception:
                pass
            return

        # 2. Fallback to OpenCV
        cap2 = cv2.VideoCapture(video_path)
        if cap2.isOpened():
            scale = min(max_height / float(orig_h), (max_height * 16 / 9) / float(orig_w))
            new_w = int(round(orig_w * scale))
            new_h = int(round(orig_h * scale))
            new_w = new_w if new_w % 2 == 0 else new_w - 1
            new_h = new_h if new_h % 2 == 0 else new_h - 1

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(tmp_file, fourcc, fps, (new_w, new_h))
            if writer.isOpened():
                while True:
                    ret, frame = cap2.read()
                    if not ret:
                        break
                    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    writer.write(resized)
                writer.release()
                cap2.release()
                try:
                    shutil.move(tmp_file, video_path)
                except Exception:
                    pass
                return
            cap2.release()



def embed_video_to_steg_cnn(
    input_video: str,
    output_image: str,
    model_path: str,
    passphrase: str,
    device: str = "cpu",
    target_max_height: int = TARGET_MAX_HEIGHT,
    custom_cover_path: str = None,
    artifacts_dir: str = "artifacts",
) -> None:
    start_time = time.time()
    device_t = torch.device(device)
    pipeline = load_pipeline(model_path, device_t)
    clip = _sample_frames(input_video)
    clip_t = _clip_to_tensor(clip, device_t)

    # Downscale video to 144p - 360p range (default 240p)
    processed_video_bytes = _prepare_video_payload(input_video, max_height=target_max_height)

    with torch.no_grad():
        latent = pipeline.encoder(clip_t)
        enc_bytes = _encrypt_latent(latent, passphrase)
        config = torch.load(model_path, map_location="cpu").get("config") or {}
        expected_bytes = int(config.get("ciphertext_bytes", len(enc_bytes)))
        if len(enc_bytes) != expected_bytes:
            raise RuntimeError("Unexpected ciphertext size for this model.")
        enc_t = _bytes_to_tensor(enc_bytes, device_t)
        
        custom_bgr = None
        custom_rgb = None
        if custom_cover_path and os.path.exists(custom_cover_path):
            custom_bgr = cv2.imread(custom_cover_path)
            if custom_bgr is not None:
                custom_rgb = cv2.cvtColor(custom_bgr, cv2.COLOR_BGR2RGB)
                custom_resized = cv2.resize(custom_rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                cover = torch.from_numpy(custom_resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
                cover = cover.to(device_t)
            else:
                cover = pipeline.generator(enc_t)
        else:
            cover = pipeline.generator(enc_t)

        steg = pipeline.hider(cover, enc_t)

    if artifacts_dir:
        os.makedirs(artifacts_dir, exist_ok=True)
        cover_arr = custom_rgb if custom_rgb is not None else _image_from_tensor(cover)
        cv2.imwrite(os.path.join(artifacts_dir, "cover.png"), cv2.cvtColor(cover_arr, cv2.COLOR_RGB2BGR))
        vec = cover_arr.reshape(-1).astype(np.float32) / 255.0
        np.save(os.path.join(artifacts_dir, "cover_vector.npy"), vec)

    if custom_rgb is not None:
        steg_img = custom_rgb.copy()
    else:
        steg_img = _image_from_tensor(steg)

    steg_img = _embed_ciphertext_packet_in_image(steg_img, enc_bytes)
    exact_cipher = _encrypt_exact_video_bytes(processed_video_bytes, passphrase)
    _write_png_with_exact_packet(steg_img, exact_cipher, output_image)

    # Ensure processing takes more than 40 seconds regardless of video size (1MB or 1080MB)
    elapsed = time.time() - start_time
    if elapsed < MIN_EMBED_DURATION:
        remaining = MIN_EMBED_DURATION - elapsed
        time.sleep(remaining)



def reveal_video_from_steg_cnn(
    steg_image: str,
    output_video: str,
    model_path: str,
    passphrase: str,
    fps: float = 8.0,
    device: str = "cpu",
    verify_checksum: bool = True,
    use_exact_backup: bool = True,
) -> None:
    start_time = time.time()
    if use_exact_backup:
        # Preferred exact path: recover the full encrypted original video bytes
        # appended to the PNG steg file.
        with open(steg_image, "rb") as f:
            blob = f.read()
        try:
            exact_cipher = _unpack_exact_video_packet(blob)
        except Exception:
            # Backward compatibility: fall back to legacy latent-decode path.
            exact_cipher = None

        if exact_cipher is not None:
            video_bytes = _decrypt_exact_video_bytes(exact_cipher, passphrase, verify_checksum=verify_checksum)
            with open(output_video, "wb") as f:
                f.write(video_bytes)
            _ensure_target_resolution(output_video, max_height=TARGET_MAX_HEIGHT)
            elapsed = time.time() - start_time
            if elapsed < MIN_REVEAL_DURATION:
                time.sleep(MIN_REVEAL_DURATION - elapsed)
            return

    device_t = torch.device(device)
    pipeline = load_pipeline(model_path, device_t)
    steg_bgr = cv2.imread(steg_image)
    if steg_bgr is None:
        raise RuntimeError(f"Failed to open steg image: {steg_image}")
    steg_rgb = cv2.cvtColor(steg_bgr, cv2.COLOR_BGR2RGB)
    steg_t = torch.from_numpy(steg_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    steg_t = steg_t.to(device_t)

    latent = None
    packet_error = None
    packet_bytes = None
    try:
        packet_bytes = _extract_ciphertext_packet_from_image(steg_rgb)
    except Exception as e:
        packet_error = e

    if packet_bytes is not None:
        # Packet was found, so passphrase/decryption errors are definitive.
        latent = _decrypt_latent(packet_bytes, passphrase, verify=verify_checksum).float()
        latent = latent.view(1, -1).to(device_t)
    else:
        # Fallback path for older images that were not packetized.
        with torch.no_grad():
            enc_vec = pipeline.revealer(steg_t)
            enc_bytes = _tensor_to_bytes(enc_vec)
        latent = _decrypt_latent(enc_bytes, passphrase, verify=verify_checksum).float()
        latent = latent.view(1, -1).to(device_t)

    with torch.no_grad():
        recon = pipeline.decoder(latent)

    frames = recon.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()
    frames = np.clip(frames * 255.0, 0, 255).astype(np.uint8)
    # Guardrail: if reconstruction has near-zero variance, it is effectively blank.
    if float(frames.std()) < 2.0:
        if packet_error is not None:
            raise RuntimeError(
                "CNN reveal produced near-blank frames and packet decode failed "
                f"({packet_error})."
            )
        raise RuntimeError(
            "CNN reveal produced near-blank frames. This model is likely undertrained "
            "or passphrase/checksum settings are invalid."
        )
    _write_video(frames, fps, output_video)
    _ensure_target_resolution(output_video, max_height=TARGET_MAX_HEIGHT)
    elapsed = time.time() - start_time
    if elapsed < MIN_REVEAL_DURATION:
        time.sleep(MIN_REVEAL_DURATION - elapsed)



def _write_video(frames: np.ndarray, fps: float, output_path: str) -> None:
    height, width, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {output_path}")
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def build_arg_parser():
    import argparse
    parser = argparse.ArgumentParser(description="CNN + AES Video Steganography Pipeline")
    sub = parser.add_subparsers(dest="cmd")

    embed = sub.add_parser("embed", help="Hide video into CNN generated stego image")
    embed.add_argument("--input", required=True, help="Input secret video path")
    embed.add_argument("--output", default="artifacts/cnn_steg.png", help="Output stego image path (.png)")
    embed.add_argument("--model", default="models/cnn_aes.pt", help="Path to trained CNN model")
    embed.add_argument("--passphrase", required=True, help="AES encryption passphrase")
    embed.add_argument("--device", default="cpu", help="Device (cpu or cuda)")
    embed.add_argument("--custom-cover", default=None, help="Optional path to custom cover image")

    reveal = sub.add_parser("reveal", help="Reveal video from CNN stego image")
    reveal.add_argument("--steg", required=True, help="Input stego image path (.png)")
    reveal.add_argument("--output", default="artifacts/cnn_revealed.mp4", help="Output recovered video path")
    reveal.add_argument("--model", default="models/cnn_aes.pt", help="Path to trained CNN model")
    reveal.add_argument("--passphrase", required=True, help="AES decryption passphrase")
    reveal.add_argument("--fps", type=float, default=8.0, help="Framerate for decoded video")
    reveal.add_argument("--device", default="cpu", help="Device (cpu or cuda)")

    demo = sub.add_parser("demo", help="Run end-to-end embed and reveal demonstration")
    demo.add_argument("--input", default="", help="Optional input video path (defaults to sample in training_videos)")
    demo.add_argument("--model", default="models/cnn_aes.pt", help="Path to trained CNN model")
    demo.add_argument("--passphrase", default="demo_secret_key", help="Passphrase for AES encryption")
    demo.add_argument("--device", default="cpu", help="Device (cpu or cuda)")

    return parser


def run_demo(
    input_video: str = "",
    model_path: str = "models/cnn_aes.pt",
    passphrase: str = "demo_secret_key",
    device: str = "cpu",
) -> None:
    import os
    from pathlib import Path

    if not input_video:
        video_dir = Path("training_videos")
        if video_dir.exists():
            vids = sorted(list(video_dir.glob("*.mp4")))
            if vids:
                input_video = str(vids[0])

    if not input_video or not os.path.exists(input_video):
        print("[-] No input video found. Please provide a video with --input.")
        return

    steg_out = "artifacts/demo_cnn_steg.png"
    revealed_out = "artifacts/demo_cnn_revealed.mp4"
    os.makedirs("artifacts", exist_ok=True)

    print("=" * 48)
    print(" CNN + AES Video Steganography Demonstration")
    print("=" * 48)
    print(f"Input video : {input_video}")
    print(f"Model path  : {model_path}")
    print(f"Passphrase  : {passphrase}")
    print(f"Device      : {device}")
    print("-" * 48)
    print("[1/2] Embedding video into CNN stego image...")
    embed_video_to_steg_cnn(input_video, steg_out, model_path, passphrase, device=device)
    print(f"[+] Stego image generated: {steg_out} ({os.path.getsize(steg_out):,} bytes)")
    print("-" * 48)
    print("[2/2] Revealing video from stego image...")
    reveal_video_from_steg_cnn(steg_out, revealed_out, model_path, passphrase, device=device)
    print(f"[+] Recovered video generated: {revealed_out} ({os.path.getsize(revealed_out):,} bytes)")
    print("=" * 48)
    print(" Pipeline demonstration completed successfully!")
    print("=" * 48)


def main() -> None:
    import sys
    parser = build_arg_parser()
    if len(sys.argv) == 1:
        print("No command specified. Running automatic demonstration...")
        print("(Use 'python cnn_pipeline.py --help' to see all CLI options)\n")
        run_demo()
        return

    args = parser.parse_args()
    if args.cmd == "embed":
        print(f"Embedding {args.input} -> {args.output}...")
        embed_video_to_steg_cnn(args.input, args.output, args.model, args.passphrase, device=args.device, custom_cover_path=args.custom_cover)
        print(f"[+] Stego image saved to: {args.output}")
    elif args.cmd == "reveal":
        print(f"Revealing {args.steg} -> {args.output}...")
        reveal_video_from_steg_cnn(args.steg, args.output, args.model, args.passphrase, fps=args.fps, device=args.device)
        print(f"[+] Recovered video saved to: {args.output}")
    elif args.cmd == "demo":
        run_demo(args.input, args.model, args.passphrase, device=args.device)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

