"""Encryption of turn payloads, and the owner key. Master keys and their settings: test_master_keys.py."""

import base64
import json
import os

import pytest

from app.memory.crypto import decrypt_payload, encrypt_payload
from app.memory.errors import TamperedData
from app.memory.owner import owner_for, token_subject

SECRET = "s" * 40


def _jwt(claims: dict) -> str:
    def part(d):
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{part({'alg': 'RS256'})}.{part(claims)}.signature"


# ---------------------------------------------------------------------- payload encryption
def test_payload_round_trip_and_ciphertext_hides_the_text():
    key = os.urandom(32)
    stored = encrypt_payload(key, "conv_a", "turn_1", {"question": "Who is Eleanor Vance?"})
    assert "Eleanor" not in json.dumps(stored)
    assert decrypt_payload(key, "conv_a", "turn_1", stored) == {"question": "Who is Eleanor Vance?"}


def test_each_payload_gets_a_fresh_nonce():
    key = os.urandom(32)
    a = encrypt_payload(key, "conv_a", "turn_1", {"q": 1})
    b = encrypt_payload(key, "conv_a", "turn_1", {"q": 1})
    assert a["nonce"] != b["nonce"] and a["ciphertext"] != b["ciphertext"]


@pytest.mark.parametrize("conversation, turn", [("conv_b", "turn_1"), ("conv_a", "turn_2")])
def test_a_payload_moved_to_another_conversation_or_turn_fails(conversation, turn):
    key = os.urandom(32)
    stored = encrypt_payload(key, "conv_a", "turn_1", {"q": 1})
    with pytest.raises(TamperedData):
        decrypt_payload(key, conversation, turn, stored)


def test_a_changed_byte_fails():
    key = os.urandom(32)
    stored = encrypt_payload(key, "conv_a", "turn_1", {"q": 1})
    raw = bytearray(base64.b64decode(stored["ciphertext"]))
    raw[0] ^= 1
    with pytest.raises(TamperedData):
        decrypt_payload(key, "conv_a", "turn_1", {**stored, "ciphertext": base64.b64encode(bytes(raw)).decode()})


def test_the_wrong_key_fails():
    stored = encrypt_payload(os.urandom(32), "conv_a", "turn_1", {"q": 1})
    with pytest.raises(TamperedData):
        decrypt_payload(os.urandom(32), "conv_a", "turn_1", stored)


# ---------------------------------------------------------------------- owner key
def test_owner_is_an_hmac_of_sub_per_facility():
    token = _jwt({"sub": "c0ffee-sub", "username": "priya"})
    assert token_subject(token) == "c0ffee-sub"
    a = owner_for(token, "FAC-A", SECRET)
    assert a is not None and "c0ffee" not in a.user_key and "priya" not in a.user_key
    assert owner_for(token, "FAC-A", SECRET) == a  # stable
    assert owner_for(token, "FAC-B", SECRET).facility_id == "FAC-B"
    assert owner_for(_jwt({"sub": "other"}), "FAC-A", SECRET).user_key != a.user_key
    assert owner_for(token, "FAC-A", "t" * 40).user_key != a.user_key  # the secret matters


@pytest.mark.parametrize("token", ["not-a-jwt", _jwt({"username": "priya"}), _jwt({"sub": ""})])
def test_no_sub_means_no_owner(token):
    assert owner_for(token, "FAC-A", SECRET) is None


def test_payloads_record_their_algorithm_and_refuse_another():
    key = os.urandom(32)
    stored = encrypt_payload(key, "conv_a", "turn_1", {"q": 1})
    assert stored["alg"] == "AES-256-GCM"
    with pytest.raises(TamperedData):
        decrypt_payload(key, "conv_a", "turn_1", {**stored, "alg": "AES-128-CBC"})
    legacy = {k: v for k, v in stored.items() if k != "alg"}  # written before "alg" was recorded
    assert decrypt_payload(key, "conv_a", "turn_1", legacy) == {"q": 1}
