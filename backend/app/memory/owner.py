"""Who owns a conversation: HMAC-SHA256(MEMORY_USER_KEY_SECRET, Cognito sub) + facility.

The Cognito `sub` is immutable and never reused (a username can be re-created after deletion; a `sub` cannot), so it
is the identity. It is read from the request's access token only AFTER snf_mcp has accepted that same token for this
request (get_caller in api/routes.py; the caller lookup is cached per token, so a different token never reuses it).
The database stores only the HMAC, never the sub, the username or the email.
"""

import base64
import hashlib
import hmac
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Owner:
    user_key: str  # HMAC of the Cognito sub (hex)
    facility_id: str

    def as_doc(self) -> dict[str, str]:
        return {"userKey": self.user_key, "facilityId": self.facility_id}


def token_subject(access_token: str) -> str | None:
    """The `sub` claim of a JWT access token (payload only; the signature was verified by snf_mcp)."""
    try:
        payload = access_token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (IndexError, ValueError):
        return None
    sub = claims.get("sub") if isinstance(claims, dict) else None
    return sub if isinstance(sub, str) and sub.strip() else None


def owner_for(access_token: str, facility_id: str, secret: str) -> Owner | None:
    """The owner of the caller's conversation; None when the token carries no `sub` (no memory for this request)."""
    sub = token_subject(access_token)
    if sub is None or not facility_id:
        return None
    user_key = hmac.new(secret.encode(), sub.encode(), hashlib.sha256).hexdigest()
    return Owner(user_key=user_key, facility_id=facility_id)
