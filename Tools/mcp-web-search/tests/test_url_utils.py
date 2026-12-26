# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import socket

import pytest

from core.fetch.url_utils import UnsafeFetchUrl, validate_public_fetch_url
from Settings import proxy_policy


# Point the shared host resolver at a fixed list of IP address strings for one test.
def _pin_dns(monkeypatch, *addresses):
    infos = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))
        for address in addresses
    ]
    monkeypatch.setattr(proxy_policy.socket, "getaddrinfo", lambda *_args, **_kwargs: infos)


# Verify that a public hostname passes validation when DNS returns only proxy fake-IP addresses.
def test_fake_ip_resolution_is_allowed(monkeypatch):
    _pin_dns(monkeypatch, "198.18.0.200")

    url = "https://example.com/page"
    assert validate_public_fetch_url(url) == url


# Verify that a fake-IP answer does not mask a real non-public address from the same resolution.
def test_fake_ip_does_not_mask_private_resolution(monkeypatch):
    _pin_dns(monkeypatch, "198.18.0.200", "10.0.0.5")

    with pytest.raises(UnsafeFetchUrl, match="10\\.0\\.0\\.5"):
        validate_public_fetch_url("https://example.com/page")


# Verify that a literal address in the fake-IP range stays blocked.
def test_literal_fake_ip_is_blocked():
    with pytest.raises(UnsafeFetchUrl, match="blocked non-public address"):
        validate_public_fetch_url("http://198.18.0.1/")


# Verify that a hostname resolving to a private address stays blocked.
def test_private_resolution_is_still_blocked(monkeypatch):
    _pin_dns(monkeypatch, "10.0.0.5")

    with pytest.raises(UnsafeFetchUrl, match="blocked non-public address"):
        validate_public_fetch_url("https://example.com/page")


# Verify that a hostname resolving to a public address stays allowed.
def test_public_resolution_is_still_allowed(monkeypatch):
    _pin_dns(monkeypatch, "93.184.216.34")

    url = "https://example.com/page"
    assert validate_public_fetch_url(url) == url
