"""Prisma AIRS management API client (custom topics, security profiles).

Paths and schemas follow the OpenAPI spec:
https://pan.dev/openapi-specs/prisma-airs/management/mgmt-service_latest.yaml
"""
from __future__ import annotations

import logging
import time

import httpx

log = logging.getLogger(__name__)

MAX_PAGES = 100  # pagination guard
PAGE_SIZE = 100


class MgmtError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class TokenProvider:
    """OAuth2 client-credentials token for the SASE/SCM management APIs, cached until near expiry."""

    def __init__(self, token_url: str, client_id: str, client_secret: str, tsg_id: str, http: httpx.Client):
        self._url = token_url
        self._client_id = client_id
        self._client_secret = client_secret
        self._tsg_id = tsg_id
        self._http = http
        self._token: str | None = None
        self._expires_at = 0.0

    def get(self) -> str:
        if self._token and time.time() < self._expires_at - 60:
            return self._token
        resp = self._http.post(
            self._url,
            auth=(self._client_id, self._client_secret),
            data={"grant_type": "client_credentials", "scope": f"tsg_id:{self._tsg_id}"},
        )
        if resp.status_code != 200:
            raise MgmtError(f"OAuth token request failed ({resp.status_code}): {resp.text[:300]}", resp.status_code)
        body = resp.json()
        self._token = body["access_token"]
        self._expires_at = time.time() + float(body.get("expires_in", 900))
        return self._token


class MgmtClient:
    def __init__(self, base_url: str, tokens: TokenProvider, http: httpx.Client, workspace_id: str | None = None):
        self._base = base_url.rstrip("/")
        self._tokens = tokens
        self._http = http
        # AIRS workspace scoping: the x-workspace-id header takes the workspace identifier in "ws_..." form
        # (not the UUID). Without it, calls see the tenant's default scope.
        self._workspace_id = workspace_id or None

    def _request(self, method: str, path: str, **kwargs) -> dict:
        headers = {"Authorization": f"Bearer {self._tokens.get()}", "Accept": "application/json"}
        if self._workspace_id:
            headers["x-workspace-id"] = self._workspace_id
        resp = self._http.request(method, f"{self._base}{path}", headers=headers, **kwargs)
        if resp.status_code >= 400:
            try:
                body = resp.json()
                detail = (body.get("error_message") or body.get("error") or resp.text) if isinstance(body, dict) else body
            except ValueError:
                detail = resp.text
            raise MgmtError(f"{method} {path} failed ({resp.status_code}): {str(detail)[:500]}", resp.status_code)
        return resp.json() if resp.content else {}

    def _paginate(self, path: str, key: str, params: dict | None = None) -> list[dict]:
        items: list[dict] = []
        offset = 0
        for _ in range(MAX_PAGES):
            body = self._request("GET", path, params={**(params or {}), "offset": offset, "limit": PAGE_SIZE})
            page = body.get(key) or []
            items.extend(page)
            next_offset = body.get("next_offset")
            if not page or not next_offset or next_offset <= offset:
                return items
            offset = next_offset
        log.warning("pagination guard hit for %s after %d pages", path, MAX_PAGES)
        return items

    # ---- custom topics ----

    def list_topics(self) -> list[dict]:
        return self._paginate("/v1/mgmt/topics", "custom_topics")

    def create_topic(self, name: str, description: str) -> dict:
        body = {"topic_name": name, "description": description, "examples": [], "revision": 0, "active": True}
        return self._request("POST", "/v1/mgmt/topic", json=body)

    def update_topic(self, topic_id: str, name: str, description: str, revision: int) -> dict:
        body = {
            "topic_id": topic_id,
            "topic_name": name,
            "description": description,
            "examples": [],
            "revision": revision,
            "active": True,
        }
        return self._request("PUT", f"/v1/mgmt/topic/uuid/{topic_id}", json=body)

    def delete_topic(self, topic_id: str) -> dict:
        """Safe delete: the API returns 409 if any profile still references the topic (no force delete)."""
        return self._request("DELETE", f"/v1/mgmt/topic/{topic_id}")

    # ---- security profiles ----

    def get_profile_by_name(self, name: str) -> dict:
        profiles = self._paginate("/v1/mgmt/profiles", "ai_profiles", {"latest": "true"})
        matches = [p for p in profiles if p.get("profile_name") == name]
        if not matches:
            available = sorted({p.get("profile_name", "") for p in profiles})
            raise MgmtError(f"security profile {name!r} not found. Available: {', '.join(available)}")
        return max(matches, key=lambda p: p.get("revision", 0))

    def create_profile(self, profile: dict) -> dict:
        return self._request("POST", "/v1/mgmt/profile", json=profile)

    def update_profile(self, profile: dict) -> dict:
        profile_id = profile.get("profile_id")
        if not profile_id:
            raise MgmtError("profile has no profile_id")
        return self._request("PUT", f"/v1/mgmt/profile/uuid/{profile_id}", json=profile)


def build_client(base_url: str, token_url: str, client_id: str, client_secret: str, tsg_id: str,
                 timeout: float = 30.0, workspace_id: str | None = None) -> MgmtClient:
    http = httpx.Client(timeout=timeout)
    return MgmtClient(base_url, TokenProvider(token_url, client_id, client_secret, tsg_id, http), http,
                      workspace_id=workspace_id)
