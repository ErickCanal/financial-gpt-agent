"""Sign-in and tenant ids.

A tenant id is derived from who signed in (the identity provider and its subject id), never
from anything typed into the app, so one user cannot ask for another user's data. The same
person always gets the same tenant id.
"""
from __future__ import annotations

import hashlib
import hmac


def tenant_id_for(issuer: str, subject: str) -> str:
    if not issuer or not subject:
        raise ValueError("Both issuer and subject are required to derive a tenant id")
    digest = hashlib.sha256(f"{issuer}\x1f{subject}".encode()).hexdigest()
    return f"t_{digest[:24]}"


def check_local_password(users: dict, username: str, password: str) -> str | None:
    """Sign in against the `[paper_users]` table in Streamlit secrets (username = password).

    Returns the tenant id, or None. For local demos; use an identity provider (`st.login`)
    anywhere real.
    """
    expected = users.get(username) if username else None
    if expected is None or not password:
        # Compare anyway so a wrong username takes as long as a wrong password.
        hmac.compare_digest(b"x", b"y")
        return None
    if not hmac.compare_digest(str(expected).encode(), password.encode()):
        return None
    return tenant_id_for("local", username)
