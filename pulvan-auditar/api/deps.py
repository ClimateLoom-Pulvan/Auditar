"""FastAPI dependencies — shared auth and tenant validation."""

import hmac
from typing import Optional

from fastapi import Header, HTTPException

from storage.models import get_session
from storage.tenant_models import Organisation


def verify_api_key(org_id: str, x_api_key: Optional[str] = Header(None)) -> None:
    """Raise 401/403 if X-API-Key header is missing or doesn't match the org."""
    if not x_api_key or not x_api_key.strip():
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")
    session = get_session()
    try:
        org = session.get(Organisation, org_id)
        if not org:
            # Return 401 instead of 404 — don't reveal whether an org ID exists
            raise HTTPException(status_code=401, detail="Invalid credentials")
        if not hmac.compare_digest(org.api_key, x_api_key.strip()):
            raise HTTPException(status_code=403, detail="Invalid API key")
    finally:
        session.close()
