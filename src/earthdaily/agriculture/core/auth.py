"""
Identity providers: Auth0 by default, the legacy Geosys login as the fallback.

Two providers can authenticate a call to the EarthDaily Agriculture APIs:

- ``auth0``: the EDS API-token exchange (``EDSAuthenticator``), an Auth0 JWT valid 24 h.
  Credentials: ``{ENV}_EDS_API_TOKEN`` or ``EDS_API_TOKEN``.
- ``geosys``: the legacy password grant (``EDAuthenticator``), valid 1 h.
  Credentials: ``{ENV}_API_USERNAME`` / ``{ENV}_API_PASSWORD`` (+ client id / secret).

``auth0`` is the default. Which provider an extractor actually uses is decided once, at
construction, by :func:`resolve_provider`:

1. what the extractor's API accepts (``AUTH0_SUPPORTED`` / ``GEOSYS_SUPPORTED`` class flags);
2. the **global choice**: ``WorkflowManager(auth_provider=)`` / workflow.yml
   ``settings.auth_provider`` > ``EDAGRO_AUTH_PROVIDER`` env var > default ``auth0``.
   ``geosys`` is the escape hatch that forces every extractor onto the legacy token;
3. whether Auth0 is usable here: the environment is linked (``config.urls.auth0_linked_envs``)
   and an EDS API token is configured. Otherwise the Geosys token is used, so an existing
   setup with only the Geosys credentials keeps working unchanged.

At run time, :func:`is_auth_refusal` recognizes an API that refuses the Auth0 token, so
:func:`~earthdaily.agriculture.core.base_extractor.requires_token` can switch that extractor
to the Geosys token once and retry (see ``BaseExtractor._fall_back_to_geosys``).

``"eds"`` is accepted everywhere as an alias of ``"auth0"`` (the name LRTS used first).
"""

from __future__ import annotations

import base64
import json
import os
from datetime import datetime
from typing import Any

from earthdaily.agriculture.config.urls import auth0_linked_envs

AUTH0 = "auth0"
GEOSYS = "geosys"
PROVIDERS = (AUTH0, GEOSYS)

#: Older names still accepted: ``"eds"`` is what LRTS and ``WorkflowManager.get_token`` used.
PROVIDER_ALIASES = {"eds": AUTH0}

#: Environment variable holding the global choice (parity with ``EDAGRO_EXPORT_FORMAT``).
AUTH_PROVIDER_ENV = "EDAGRO_AUTH_PROVIDER"

DEFAULT_PROVIDER = AUTH0


def normalize_provider(value: str) -> str:
    """Return the canonical provider name for ``value`` (case-insensitive, aliases resolved).

    Raises:
        ValueError: Not a known provider.
    """
    name = str(value).strip().lower()
    name = PROVIDER_ALIASES.get(name, name)
    if name not in PROVIDERS:
        raise ValueError(f"âŒ Unknown identity provider {value!r}: expected 'auth0' or 'geosys'")
    return name


def resolve_global_provider(explicit: str | None = None, config: dict | None = None) -> str:
    """The run-wide provider choice.

    Precedence: ``explicit`` (``WorkflowManager(auth_provider=)``) > ``config["auth_provider"]``
    (workflow.yml ``settings.auth_provider``, forwarded by WorkflowManager) >
    ``EDAGRO_AUTH_PROVIDER`` > ``auth0``.
    """
    for candidate in (explicit, (config or {}).get("auth_provider"), os.getenv(AUTH_PROVIDER_ENV)):
        if candidate:
            return normalize_provider(candidate)
    return DEFAULT_PROVIDER


def auth0_linked(env: str) -> bool:
    """Whether the Auth0 token is linked to a Geosys user on ``env`` (see ``auth0_linked_envs``)."""
    return bool(auth0_linked_envs.get(env, False))


def has_credentials(provider: str, env: str, api_token: str | None = None) -> bool:
    """Whether ``provider`` has what it needs in the environment (no network call).

    Args:
        provider: ``auth0`` or ``geosys``.
        env: ``prod`` / ``preprod``, selecting the ``{ENV}_`` prefixed variables.
        api_token: An explicit EDS API token (counts as Auth0 credentials).
    """
    provider = normalize_provider(provider)
    if provider == AUTH0:
        from earthdaily.agriculture.core.identity_eds import EDSAuthenticator

        return bool(EDSAuthenticator.get_api_token(env, api_token))

    from earthdaily.agriculture.core.identity import EDAuthenticator

    return bool(EDAuthenticator._get_env_var(env, "API_USERNAME") and EDAuthenticator._get_env_var(env, "API_PASSWORD"))


def resolve_provider(
    *,
    global_provider: str,
    env: str,
    auth0_supported: bool = True,
    geosys_supported: bool = True,
    auth0_env: str | None = None,
    api_token: str | None = None,
) -> tuple[str, str | None]:
    """Decide which provider one extractor uses.

    Args:
        global_provider: The run-wide choice (:func:`resolve_global_provider`).
        env: The extractor's environment (Geosys host and link check).
        auth0_supported: The extractor's API accepts the Auth0 token.
        geosys_supported: The extractor's API accepts the Geosys token (False for LRTS).
        auth0_env: Environment of the Auth0 exchange when it differs from ``env``
            (``WorkflowManager(eds_env=)``). Defaults to ``env``.
        api_token: An explicit EDS API token for this extractor.

    Returns:
        ``(provider, reason)``: ``reason`` says why the Geosys token is used although
        ``auth0`` was asked for, ``None`` otherwise (worth one log line).
    """
    global_provider = normalize_provider(global_provider)
    if not geosys_supported:
        return AUTH0, None  # its API takes nothing else: the global choice does not apply
    if not auth0_supported:
        reason = "its API does not accept the Auth0 token yet" if global_provider == AUTH0 else None
        return GEOSYS, reason
    if global_provider == GEOSYS:
        return GEOSYS, None
    if not auth0_linked(env):
        return GEOSYS, f"the Auth0 token is not linked to a Geosys user on {env} yet"
    if not has_credentials(AUTH0, auth0_env or env, api_token):
        return GEOSYS, "no EDS API token is set (EDS_API_TOKEN)"
    return AUTH0, None


def get_new_token(provider: str, env: str, api_token: str | None = None) -> tuple[str, Any]:
    """Get a fresh ``(token, expires_at)`` from ``provider``."""
    provider = normalize_provider(provider)
    if provider == AUTH0:
        from earthdaily.agriculture.core.identity_eds import EDSAuthenticator

        return EDSAuthenticator.get_new_token(env, api_token=api_token)

    from earthdaily.agriculture.core.identity import EDAuthenticator

    return EDAuthenticator.get_new_token(env=env)


def check_token(
    provider: str,
    token: str | None,
    expires_at: datetime | None,
    env: str,
    api_token: str | None = None,
) -> tuple[str, Any]:
    """Return ``(token, expires_at)``: the one in hand while valid, else a fresh one."""
    provider = normalize_provider(provider)
    if provider == AUTH0:
        from earthdaily.agriculture.core.identity_eds import EDSAuthenticator

        return EDSAuthenticator.check_token(expires_at, token, env=env, api_token=api_token)

    from earthdaily.agriculture.core.identity import EDAuthenticator

    return EDAuthenticator.check_token(expiration_date=expires_at, bearer_token=token, env=env)


#: JWT issuers, measured 2026-12-04: Geosys ``https://identity[.preprod].geosys-na.com/v2.1``,
#: Auth0 ``https://login.earthdaily.com/`` (prod) and ``https://test-login.earthdaily.com/``.
_ISSUER_MARKERS = ((GEOSYS, "geosys"), (AUTH0, "login.earthdaily.com"))


def token_provider(token: str | None) -> str | None:
    """Which provider issued ``token``, read from its JWT ``iss`` claim (not verified).

    Lets an extractor notice that the token it was handed (typically
    ``WorkflowManager.bearer_token``, the Geosys one) is not the one its provider
    needs, and get the right one instead of using the wrong one until it expires.

    Returns:
        ``"auth0"``, ``"geosys"``, or ``None`` when the token is missing, not a JWT,
        or from an unknown issuer (such a token is used as given).
    """
    if not token or not isinstance(token, str):
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        issuer = str(json.loads(base64.urlsafe_b64decode(payload)).get("iss", "")).lower()
    except Exception:
        return None
    for provider, marker in _ISSUER_MARKERS:
        if marker in issuer:
            return provider
    return None


#: Bodies of a 403 that mean "this token is not accepted here" rather than "this user may not
#: do that". Only these trigger the fallback: a plain 403 is a permission answer, and retrying
#: it as another identity could act on a different account.
_TOKEN_REFUSAL_403_MARKERS = ("geo6_sub", "token handler")


def is_auth_refusal(response: Any) -> bool:
    """Whether an HTTP response means the API refused the token itself.

    True for a 401; a 403 whose body names the token link (``geo6_sub`` / token handler);
    a 500 whose body says "Not Authorized" (processors that wrap their 401 in a 500); and a
    502, which the Auth0-enabled processors answer when the Geosys permissions service behind
    the Auth0 check is unavailable (ITPROD-3773, 2026-12-07): the Geosys token skips that
    service, so falling back is the way through. A plain 403 (missing permission) is NOT a
    refusal of the token.

    The fallback only ever happens on a call made with the Auth0 token, so a 502 on a Geosys
    call is still retried as before.
    """
    if response is None:
        return False
    status = getattr(response, "status_code", None)
    if status in (401, 502):
        return True
    if status not in (403, 500):
        return False
    try:
        body = (response.text or "").lower()
    except Exception:
        return False
    if status == 403:
        return any(marker in body for marker in _TOKEN_REFUSAL_403_MARKERS)
    return "not authorized" in body


def is_wrapped_auth_failure(response: Any) -> bool:
    """A 5xx that is really an authorization failure: retrying it cannot succeed."""
    if response is None or getattr(response, "status_code", None) is None:
        return False
    if not 500 <= response.status_code < 600:
        return False
    try:
        return "not authorized" in (response.text or "").lower()
    except Exception:
        return False
