import os
from hashlib import sha256

from Crypto.Cipher import AES


def derive_key(passphrase: str) -> bytes:
    if not passphrase:
        raise ValueError("Passphrase required for AES.")
    return sha256(passphrase.encode("utf-8")).digest()


def _checksum(data: bytes) -> bytes:
    return sha256(data).digest()[:16]


def aes_encrypt(data: bytes, key: bytes) -> bytes:
    nonce = os.urandom(8)
    cipher = AES.new(key, AES.MODE_CTR, nonce=nonce)
    ct = cipher.encrypt(data)
    tag = _checksum(ct)
    return nonce + ct + tag


def aes_decrypt(data: bytes, key: bytes, verify: bool = True) -> bytes:
    if len(data) < 24:
        raise ValueError("Ciphertext too short.")
    nonce = data[:8]
    tag = data[-16:]
    ct = data[8:-16]
    if verify and _checksum(ct) != tag:
        raise ValueError("Ciphertext checksum mismatch.")
    cipher = AES.new(key, AES.MODE_CTR, nonce=nonce)
    return cipher.decrypt(ct)
