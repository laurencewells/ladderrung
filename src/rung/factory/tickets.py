"""Signed single-use HS256 verification and landing tickets."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

ISSUER = "rung-factory"
DEFAULT_TTL_S = 1800

_B64U_PART_RE = re.compile(r"\A[A-Za-z0-9_-]+\Z")


class TicketError(ValueError):
    """Raised when a factory ticket is malformed, tampered, unknown-key, or expired."""


@dataclass(frozen=True)
class TicketClaims:
    """Verified claims carried by a single-use factory execution ticket."""

    sub: str
    project: str
    job_id: int
    plan_hash: str
    candidate_sha: str
    env_hash: str
    iat: int
    exp: int
    jti: str
    iss: str = ISSUER


def key_id(secret: bytes) -> str:
    """Compute a deterministic key identifier for an HS256 signing secret."""
    if not isinstance(secret, bytes) or not secret:
        raise ValueError("secret must be non-empty bytes")
    return "hs256:" + hashlib.sha256(secret).hexdigest()[:16]


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(part: str, label: str) -> bytes:
    if not _B64U_PART_RE.match(part):
        raise TicketError(f"malformed base64url in ticket {label}")
    padded = part + ("=" * (-len(part) % 4))
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except (binascii.Error, ValueError) as exc:
        raise TicketError(f"invalid base64url in ticket {label}: {exc}") from exc


def _require_int(value: Any, field: str, *, allow_bool_error: type[ValueError]) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise allow_bool_error(f"ticket field {field!r} must be int, got {type(value).__name__}")
    return value


def _require_str(mapping: Mapping[str, Any], field: str, *, non_empty: bool = False) -> str:
    if field not in mapping:
        raise TicketError(f"ticket missing required claim {field!r}")
    val = mapping[field]
    if not isinstance(val, str):
        raise TicketError(f"ticket claim {field!r} must be str, got {type(val).__name__}")
    if non_empty and not val:
        raise TicketError(f"ticket claim {field!r} must be non-empty")
    return val


def issue_ticket(
    *,
    kid: str,
    secret: bytes,
    sub: str,
    project: str,
    job_id: int,
    plan_hash: str,
    candidate_sha: str,
    env_hash: str,
    ttl_s: int = DEFAULT_TTL_S,
    now: int | None = None,
) -> tuple[str, TicketClaims]:
    """Issue a compact HS256 JWS ticket and its corresponding `TicketClaims`."""
    if not isinstance(secret, bytes) or not secret:
        raise ValueError("secret must be non-empty bytes")
    if not isinstance(kid, str) or not kid:
        raise ValueError("kid must be a non-empty str")
    if not isinstance(sub, str) or not sub:
        raise ValueError("sub must be a non-empty str")
    if not isinstance(project, str) or not project:
        raise ValueError("project must be a non-empty str")
    _require_int(job_id, "job_id", allow_bool_error=ValueError)
    _require_int(ttl_s, "ttl_s", allow_bool_error=ValueError)
    if ttl_s <= 0:
        raise ValueError(f"ttl_s must be positive, got {ttl_s}")
    if now is not None:
        iat = _require_int(now, "now", allow_bool_error=ValueError)
    else:
        iat = int(time.time())

    claims = TicketClaims(
        sub=sub,
        project=project,
        job_id=job_id,
        plan_hash=plan_hash,
        candidate_sha=candidate_sha,
        env_hash=env_hash,
        iat=iat,
        exp=iat + ttl_s,
        jti=secrets.token_hex(16),
        iss=ISSUER,
    )
    header = {"alg": "HS256", "kid": kid, "typ": "JWT"}
    header_b64 = _b64u_encode(
        json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    payload_b64 = _b64u_encode(
        json.dumps(asdict(claims), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
    token = f"{header_b64}.{payload_b64}.{_b64u_encode(sig)}"
    return token, claims


def decode_and_verify(
    token: str,
    key_lookup: Callable[[str], bytes | None],
    *,
    now: int | None = None,
) -> TicketClaims:
    """Decode and cryptographically verify a compact HS256 ticket."""
    if not isinstance(token, str) or not token:
        raise TicketError("ticket must be a non-empty string")
    parts = token.split(".")
    if len(parts) != 3:
        raise TicketError(f"ticket must have 3 dot-separated parts, got {len(parts)}")
    header_b64, payload_b64, sig_b64 = parts

    header_raw = _b64u_decode(header_b64, "header")
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TicketError(f"invalid ticket header JSON: {exc}") from exc
    if not isinstance(header, Mapping):
        raise TicketError("ticket header must be a JSON object")

    alg = header.get("alg")
    if alg != "HS256":
        raise TicketError(f"unsupported ticket alg {alg!r}; expected 'HS256'")
    if "typ" in header and header["typ"] != "JWT":
        raise TicketError(f"unsupported ticket typ {header['typ']!r}; expected 'JWT'")
    kid = header.get("kid")
    if not isinstance(kid, str) or not kid:
        raise TicketError("ticket header missing non-empty 'kid'")

    secret = key_lookup(kid)
    if secret is None or not isinstance(secret, bytes) or not secret:
        raise TicketError(f"unknown signing key {kid!r}")

    sig_raw = _b64u_decode(sig_b64, "signature")
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(sig_raw, expected_sig):
        raise TicketError("ticket signature verification failed")

    payload_raw = _b64u_decode(payload_b64, "payload")
    try:
        payload = json.loads(payload_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TicketError(f"invalid ticket payload JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise TicketError("ticket payload must be a JSON object")

    iss = _require_str(payload, "iss", non_empty=True)
    if iss != ISSUER:
        raise TicketError(f"invalid ticket issuer {iss!r}; expected {ISSUER!r}")

    sub = _require_str(payload, "sub", non_empty=True)
    project = _require_str(payload, "project", non_empty=True)
    if "job_id" not in payload:
        raise TicketError("ticket missing required claim 'job_id'")
    job_id = _require_int(payload["job_id"], "job_id", allow_bool_error=TicketError)
    plan_hash = _require_str(payload, "plan_hash")
    candidate_sha = _require_str(payload, "candidate_sha")
    env_hash = _require_str(payload, "env_hash")
    if "iat" not in payload:
        raise TicketError("ticket missing required claim 'iat'")
    iat = _require_int(payload["iat"], "iat", allow_bool_error=TicketError)
    if "exp" not in payload:
        raise TicketError("ticket missing required claim 'exp'")
    exp = _require_int(payload["exp"], "exp", allow_bool_error=TicketError)
    jti = _require_str(payload, "jti", non_empty=True)

    if now is not None:
        current_time = _require_int(now, "now", allow_bool_error=TicketError)
    else:
        current_time = int(time.time())

    if current_time >= exp:
        raise TicketError(f"ticket expired at {exp} (now={current_time})")

    return TicketClaims(
        sub=sub,
        project=project,
        job_id=job_id,
        plan_hash=plan_hash,
        candidate_sha=candidate_sha,
        env_hash=env_hash,
        iat=iat,
        exp=exp,
        jti=jti,
        iss=iss,
    )
