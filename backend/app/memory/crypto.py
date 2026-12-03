"""AES-256-GCM encryption of turn payloads (stored as {"v", "alg", "nonce", "ciphertext"}).

Each payload gets a fresh random 96-bit nonce. The associated data binds the ciphertext to its conversation, its turn
and the payload format version, so a payload copied to another turn or conversation fails to decrypt (TamperedData)
instead of being read in the wrong place.
"""

import base64
import json
import os
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.memory.errors import TamperedData

PAYLOAD_VERSION = 1
ALGORITHM = "AES-256-GCM"
_NONCE_BYTES = 12


def _aad(conversation_id: str, turn_id: str, version: int) -> bytes:
    return f"sashiai-memory|{conversation_id}|{turn_id}|v{version}".encode()


def encrypt_payload(key: bytes, conversation_id: str, turn_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """payload → {"v", "alg", "nonce", "ciphertext"} (base64 text, as stored)."""
    nonce = os.urandom(_NONCE_BYTES)
    plaintext = json.dumps(payload, separators=(",", ":"), default=str).encode()
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, _aad(conversation_id, turn_id, PAYLOAD_VERSION))
    return {
        "v": PAYLOAD_VERSION,
        "alg": ALGORITHM,
        "nonce": base64.b64encode(nonce).decode(),
        "ciphertext": base64.b64encode(ciphertext).decode(),
    }


def decrypt_payload(key: bytes, conversation_id: str, turn_id: str, stored: dict[str, Any]) -> dict[str, Any]:
    if stored.get("alg", ALGORITHM) != ALGORITHM:  # payloads written before "alg" was recorded are AES-256-GCM
        raise TamperedData(f"turn payload uses an unsupported algorithm ({stored.get('alg')!r})")
    try:
        version = int(stored["v"])
        nonce = base64.b64decode(stored["nonce"])
        ciphertext = base64.b64decode(stored["ciphertext"])
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, _aad(conversation_id, turn_id, version))
        return json.loads(plaintext)
    except (InvalidTag, KeyError, ValueError, TypeError) as exc:
        raise TamperedData(f"turn payload failed authentication ({type(exc).__name__})") from None
