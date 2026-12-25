# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import ipaddress
import os
import socket
import sys
import urllib.request
from collections.abc import Mapping, MutableMapping
from typing import Any
from urllib.parse import urlsplit


# Loopback spellings that must always bypass a proxy.
LOOPBACK_PROXY_BYPASS_HOSTS = ("localhost", "127.0.0.1", "::1")

# Proxy environment families (HTTP_PROXY, HTTPS_PROXY, ALL_PROXY) handled when merging proxy settings.
PROXY_SCHEMES = ("http", "https", "all")

# Hostnames and suffixes that denote internal targets and are rejected before any DNS lookup.
_INTERNAL_HOSTS = frozenset({
    "localhost",
    "localhost.localdomain",
    "metadata",
    "metadata.google.internal",
})
_INTERNAL_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".lan",
    ".home",
    ".corp",
    ".intranet",
)

# Reserved ranges that proxy fake-IP DNS responders use for synthetic hostname answers.
_PROXY_FAKE_IPV4_NETWORK = ipaddress.ip_network("198.18.0.0/15")
_PROXY_FAKE_IPV6_NETWORK = ipaddress.ip_network("fc00::/18")


# Return every non-empty value for one case-insensitive environment key.
def _environment_values(environ: Mapping[str, str], key: str) -> list[str]:
    normalized_key = key.casefold()
    return [
        str(value).strip()
        for env_key, value in environ.items()
        if str(env_key).casefold() == normalized_key and str(value).strip()
    ]


# Return whether an environment key is present, including an explicit empty value.
def _environment_has_key(environ: Mapping[str, str], key: str) -> bool:
    normalized_key = key.casefold()
    return any(str(env_key).casefold() == normalized_key for env_key in environ)


# Split comma- and Windows-style semicolon-delimited proxy bypass values.
def _split_bypass_values(values: list[Any]) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()

    for value in values:
        for raw_token in str(value or "").replace(";", ",").split(","):
            token = raw_token.strip()
            if not token:
                continue

            # HTTPX expects a bare IPv6 literal in NO_PROXY and adds URL
            # brackets itself. Preserving [::1] makes HTTPX parse ':1]' as a port.
            if token.casefold() == "[::1]" or token.casefold().startswith("[::1]:"):
                token = "::1"
            normalized = token.casefold()
            if normalized in seen:
                continue
            seen.add(normalized)
            tokens.append(token)

    return tokens


# Read Windows proxy exclusions before NO_PROXY makes urllib prefer the environment.
def _read_windows_proxy_override() -> str:
    if os.name != "nt":
        return ""

    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as internet_settings:
            proxy_enabled = bool(winreg.QueryValueEx(internet_settings, "ProxyEnable")[0])
            if not proxy_enabled:
                return ""
            return str(winreg.QueryValueEx(internet_settings, "ProxyOverride")[0] or "")
    except (ImportError, OSError, TypeError, ValueError):
        return ""


# Capture environment and platform proxy settings before installing NO_PROXY.
def _discover_system_proxy_settings() -> tuple[dict[str, str], list[str]]:
    discovered: dict[str, str] = {
        str(key).lower(): str(value)
        for key, value in urllib.request.getproxies().items()
        if value
    }
    bypass_values: list[str] = [discovered.get("no", "")]

    # urllib stops consulting the Windows registry or macOS System Configuration
    # as soon as any *_PROXY variable exists. Read the native source as well so
    # adding NO_PROXY does not accidentally disable the proxy for external URLs.
    native_getter = None
    if os.name == "nt":
        native_getter = getattr(urllib.request, "getproxies_registry", None)
        bypass_values.append(_read_windows_proxy_override())
    elif sys.platform == "darwin":
        native_getter = getattr(urllib.request, "getproxies_macosx_sysconf", None)

    if callable(native_getter):
        try:
            native_proxies = native_getter()
        except (OSError, TypeError, ValueError):
            native_proxies = {}
        if isinstance(native_proxies, dict):
            for key, value in native_proxies.items():
                normalized_key = str(key).lower()
                if value and normalized_key not in discovered:
                    discovered[normalized_key] = str(value)
            bypass_values.append(str(native_proxies.get("no", "") or ""))

    return discovered, bypass_values


# Merge loopback exclusions into one environment without changing explicit proxies.
def apply_loopback_proxy_bypass(
    environ: MutableMapping[str, str] | None = None,
    *,
    system_proxies: Mapping[str, str] | None = None,
    system_bypass: list[str] | tuple[str, ...] | None = None,
) -> str:
    target = os.environ if environ is None else environ

    if system_proxies is None or system_bypass is None:
        discovered_proxies, discovered_bypass = _discover_system_proxy_settings()
        if system_proxies is None:
            system_proxies = discovered_proxies
        if system_bypass is None:
            system_bypass = discovered_bypass

    # Preserve the effective platform proxy for external traffic. Explicit
    # environment values, including empty values used to disable a proxy, win.
    for scheme in PROXY_SCHEMES:
        proxy_key = f"{scheme}_proxy"
        if _environment_has_key(target, proxy_key):
            continue
        proxy_value = str((system_proxies or {}).get(scheme, "") or "").strip()
        if not proxy_value:
            continue
        target[proxy_key.upper()] = proxy_value
        target[proxy_key] = proxy_value

    bypass_values = [
        *_environment_values(target, "NO_PROXY"),
        *(system_bypass or []),
        *LOOPBACK_PROXY_BYPASS_HOSTS,
    ]
    bypass_tokens = _split_bypass_values(bypass_values)
    merged_bypass = "*" if "*" in bypass_tokens else ",".join(bypass_tokens)

    # Some clients prefer lowercase while others document uppercase. Keep both
    # synchronized; os.environ itself folds them together on Windows.
    target["NO_PROXY"] = merged_bypass
    target["no_proxy"] = merged_bypass
    return merged_bypass


# Build the restricted proxy-related overlay passed to user-owned subprocesses.
def build_proxy_environment_overlay(
    extra_environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    extra = {str(key): str(value) for key, value in (extra_environment or {}).items()}
    overlay = dict(extra)

    # MCP intentionally inherits only an allow-list. Add proxy families without
    # leaking unrelated parent variables, while keeping explicit MCP values authoritative.
    for scheme in PROXY_SCHEMES:
        proxy_key = f"{scheme}_proxy"
        if _environment_has_key(extra, proxy_key):
            continue
        for env_key, value in os.environ.items():
            if str(env_key).casefold() == proxy_key:
                overlay[str(env_key)] = str(value)

    parent_bypass = _environment_values(os.environ, "NO_PROXY")
    apply_loopback_proxy_bypass(
        overlay,
        system_proxies={},
        system_bypass=parent_bypass,
    )
    return overlay


# Return whether the configured environment or platform proxy routes requests to scheme://host.
def url_uses_proxy(scheme: str, host: str) -> bool:
    normalized_scheme = str(scheme or "").strip().lower()
    if normalized_scheme not in {"http", "https"}:
        return False
    try:
        proxies = urllib.request.getproxies()
        if not (proxies.get(normalized_scheme) or proxies.get("all")):
            return False
        return not urllib.request.proxy_bypass(str(host or ""))
    except Exception:
        # Proxy discovery is platform state; a failure falls back to a direct connection check.
        return False


# Error raised when a host fails the public-target SSRF policy.
class NonPublicHostError(ValueError):
    pass


# Normalize one host string for policy checks: lower-case, without brackets or trailing dot.
def _normalize_host(host: str) -> str:
    return str(host or "").strip().strip("[]").lower().rstrip(".")


# Return the parsed IP address of a literal host, or None when the host is a name.
def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


# Return True when the IP address is globally routable.
def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return ip.is_global


# Resolve host to policy-checkable IP addresses, excluding proxy fake-IP placeholders.
# Return an empty set when every answer is a placeholder, or None when local resolution fails
# and a configured proxy resolves the host instead.
def _resolve_policy_ips(
    host: str,
    scheme: str,
) -> set[ipaddress.IPv4Address | ipaddress.IPv6Address] | None:
    proxied = url_uses_proxy(scheme, host)
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError as exc:
        if proxied:
            return None
        raise NonPublicHostError(f"could not resolve host {host!r}: {exc}") from exc

    # Parse every returned address; unparsable answers fail closed.
    raw_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for info in infos:
        if not info or not info[4]:
            continue
        try:
            raw_ips.append(ipaddress.ip_address(str(info[4][0])))
        except ValueError as exc:
            raise NonPublicHostError(
                f"invalid address for host {host!r}: {info[4][0]!r}"
            ) from exc

    if not raw_ips:
        if proxied:
            return None
        raise NonPublicHostError(f"could not resolve host {host!r}: no addresses returned")

    # IPv4 fake-IP placeholders are always proxy routing answers. IPv6 fake-IP ranges live inside
    # private fc00::/7, so accept them only for proxied hosts or alongside an IPv4 fake-IP answer.
    has_fake_ipv4 = any(
        ip.version == 4 and ip in _PROXY_FAKE_IPV4_NETWORK for ip in raw_ips
    )
    real_ips: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()
    for ip in raw_ips:
        if ip.version == 4:
            if ip in _PROXY_FAKE_IPV4_NETWORK:
                continue
        elif (proxied or has_fake_ipv4) and ip in _PROXY_FAKE_IPV6_NETWORK:
            continue
        real_ips.add(ip)
    return real_ips


# Validate a host before an outbound fetch, raising NonPublicHostError with the reason when it is
# an internal name, a private literal IP, or resolves to a non-public address. Proxy fake-IP
# answers are ignored for hostnames, and a configured proxy may resolve a hostname on its own.
def validate_public_host(host: str, *, scheme: str = "https") -> None:
    normalized_host = _normalize_host(host)
    if not normalized_host:
        raise NonPublicHostError("URL host is empty")

    if normalized_host in _INTERNAL_HOSTS or any(
        normalized_host.endswith(suffix) for suffix in _INTERNAL_SUFFIXES
    ):
        raise NonPublicHostError(f"blocked internal host {normalized_host!r}")

    literal_ip = _parse_ip_literal(normalized_host)
    if literal_ip is not None:
        if not _is_public_ip(literal_ip):
            raise NonPublicHostError(
                f"blocked non-public address for {normalized_host!r}: {literal_ip}"
            )
        return

    if "." not in normalized_host:
        raise NonPublicHostError(f"blocked single-label host {normalized_host!r}")

    resolved_ips = _resolve_policy_ips(normalized_host, str(scheme or "https").strip().lower())
    if resolved_ips is None or not resolved_ips:
        return

    blocked = sorted(str(ip) for ip in resolved_ips if not _is_public_ip(ip))
    if blocked:
        raise NonPublicHostError(
            f"blocked non-public address for {normalized_host!r}: {', '.join(blocked[:3])}"
        )


# Return True when the host passes the shared public-target SSRF policy.
def is_public_host(host: str, *, scheme: str = "https") -> bool:
    try:
        validate_public_host(host, scheme=scheme)
    except NonPublicHostError:
        return False
    return True


# Open one HTTP request without consulting any proxy configuration.
def urlopen_direct(request: Any, *, timeout: float):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(request, timeout=timeout)


# Return whether a request URL targets one of the supported loopback spellings.
def is_loopback_url(request: Any) -> bool:
    url = getattr(request, "full_url", request)
    try:
        hostname = urlsplit(str(url or "")).hostname
    except ValueError:
        return False
    return str(hostname or "").strip().casefold() in {
        "localhost",
        "127.0.0.1",
        "::1",
    }


# Use a direct opener only for loopback and preserve normal proxy behavior elsewhere.
def urlopen_with_loopback_bypass(request: Any, *, timeout: float):
    if is_loopback_url(request):
        return urlopen_direct(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)
