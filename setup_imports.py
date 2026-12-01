# ==========================================
# PIP INSTALL COMMANDS
# ==========================================
# To install all the necessary external libraries for this project, 
# run the following command in your terminal:
#
# pip install opencv-python numpy torch pycryptodome streamlit
#
# Note: For PyTorch (torch), you might want to install the specific version 
# for your CUDA/CPU setup from https://pytorch.org/get-started/locally/
# ==========================================

# ==========================================
# IMPORT STATEMENTS FOR EXTERNAL PACKAGES
# ==========================================


import cv2                  
import numpy as np          
import torch                
from torch import nn
from torch.utils.data import Dataset, DataLoader
from Crypto.Cipher import AES 
import streamlit as st      
import os
import sys
import argparse
import math
import struct
import tempfile
from pathlib import Path
from typing import List, Tuple, Dict
from hashlib import sha256
from dataclasses import dataclass

print("All libraries imported successfully!")

# ==========================================
# KAGGLE DATASET IMPORT (DUMMY CODE)
# ==========================================
# To use Kaggle datasets, you should first install the library:
# pip install kagglehub
#
import kagglehub
print("Downloading dataset from Kaggle...")
path = kagglehub.dataset_download("/kaggle/input/datasets/abdallahwagih/ucf101-videos") 
print(f"Dataset downloaded to: {path}")
#
# # Now you can update your VideoClipDataset to read from `path`
# # my_dataset = VideoClipDataset(root=path)

# Install command: pip install opencv-python numpy torch pycryptodome streamlit


def _sample_frames(video_path: str, num_frames=8, size=64):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = [int(i * (total - 1) / (num_frames - 1)) for i in range(num_frames)]
    
    frames = []
    for target in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        _, frame = cap.read()
        # Resize all frames to standard 64x64 format
        frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames, axis=0) # Shape: (8, 64, 64, 3)

# Convert frames to standard PyTorch Tensor
clip_tensor = _clip_to_tensor(clip_frames, device_t)

with torch.no_grad():
    # Deep Learning AI compresses 3D Video into a Flat Latent Vector
    latent_vector = pipeline.encoder(clip_tensor) 


def _encrypt_latent(latent_vector, passphrase: str) -> bytes:
    # 1. Derive strong SHA-256 Key from user password
    key = derive_key(passphrase) 
    
    # 2. Standardize Neural Network output as flat bytes
    lat_np = latent_vector.detach().cpu().numpy().astype(np.float32)
    latent_bytes = lat_np.tobytes()
    
    # 3. Apply AES Cryptography to make data unbreakable
    return aes_encrypt(latent_bytes, key)


with torch.no_grad():
    encrypted_tensor = _bytes_to_tensor(enc_bytes, device_t)
    
    # 1. Generative AI hallucinates the Cover Image
    cover_image = pipeline.generator(encrypted_tensor)
    
    # 2. Hider AI natively embeds Payload inside Image matrix
    stego_image = pipeline.hider(cover_image, encrypted_tensor)

# 3. Pack to standard OS .PNG Image (Lossless)
steg_img_numpy = _image_from_tensor(stego_image)
_write_png_with_exact_packet(steg_img_numpy, enc_bytes, "steg.png")



# 1. Revealer AI scans PNG matrix to lift out AES bytes
with torch.no_grad():
    extracted_cipher_tensor = pipeline.revealer(stego_image_tensor)
    enc_bytes = _tensor_to_bytes(extracted_cipher_tensor)

# 2. AES Decoder security check restricts unauthorized access
decrypted_latent_vector = _decrypt_latent(enc_bytes, passphrase, verify=True)

# 3. Decoder AI mathematically rebuilds original Hidden Video (Frames)
with torch.no_grad():
    reconstructed_frames = pipeline.decoder(decrypted_latent_vector)

# 4. Save video locally to disk utilizing OpenCV
numpy_frames = reconstructed_frames.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()
_write_video(numpy_frames, fps=8.0, output_path="revealed.mp4")


