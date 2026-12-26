# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import os
import socket
import threading
import pytest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from django.test import SimpleTestCase
from Settings.proxy_policy import apply_loopback_proxy_bypass, build_proxy_environment_overlay, urlopen_direct, urlopen_with_loopback_bypass
from Settings import proxy_policy


pytestmark = [pytest.mark.unit]


# Cover the loopback proxy bypass configuration and the transport behavior built on it.
class LoopbackProxyPolicyTests(SimpleTestCase):
    # Start a small HTTP server on a free localhost port that answers every GET with its label and
    # records the request paths; return the server, its thread and the recorded paths.
    def _start_http_server(self, label):
        requests = []

        # Request handler that records the path and replies with the server label as plain text.
        class Handler(BaseHTTPRequestHandler):
            # Answer one GET request with the server label.
            def do_GET(self):
                requests.append(self.path)
                body = label.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            # Silence the default per-request access log.
            def log_message(self, _format, *_args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread, requests

    # Stop one test HTTP server and wait for its thread to exit.
    def _stop_http_server(self, server, thread):
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Verify that applying the policy merges existing bypass entries from both NO_PROXY spellings with
    # the loopback hosts, and that a second application yields the same result.
    def test_policy_merges_existing_bypass_and_loopback_hosts_idempotently(self):
        environ = {
            "NO_PROXY": "corp.example;127.0.0.1;[::1]",
            "no_proxy": "internal.example,LOCALHOST",
        }

        # Act: apply the policy twice to the same environment.
        first = apply_loopback_proxy_bypass(
            environ,
            system_proxies={},
            system_bypass=[],
        )
        second = apply_loopback_proxy_bypass(
            environ,
            system_proxies={},
            system_bypass=[],
        )

        # Assert: both spellings hold the same merged, de-duplicated host set.
        self.assertEqual(first, second)
        self.assertEqual(environ["NO_PROXY"], environ["no_proxy"])
        tokens = {token.casefold() for token in first.split(",")}
        self.assertEqual(
            tokens,
            {
                "corp.example",
                "internal.example",
                "localhost",
                "127.0.0.1",
                "::1",
            },
        )

    # Verify that the policy copies the system proxies into both environment spellings and keeps the
    # native system bypass entries next to the loopback hosts.
    def test_policy_preserves_external_system_proxy_and_native_bypass(self):
        environ = {}

        apply_loopback_proxy_bypass(
            environ,
            system_proxies={
                "http": "http://proxy.example:8080",
                "https": "http://proxy.example:8080",
            },
            system_bypass=["<local>;corp.internal"],
        )

        self.assertEqual(environ["HTTP_PROXY"], "http://proxy.example:8080")
        self.assertEqual(environ["http_proxy"], "http://proxy.example:8080")
        self.assertEqual(environ["HTTPS_PROXY"], "http://proxy.example:8080")
        self.assertIn("corp.internal", environ["NO_PROXY"])
        self.assertIn("localhost", environ["NO_PROXY"])

    # Verify that an explicitly empty proxy variable and a wildcard NO_PROXY are respected and not
    # overridden by the system proxy.
    def test_policy_does_not_replace_explicit_empty_proxy_or_wildcard(self):
        environ = {"HTTP_PROXY": "", "NO_PROXY": "*"}

        merged = apply_loopback_proxy_bypass(
            environ,
            system_proxies={"http": "http://system-proxy.example:8080"},
            system_bypass=[],
        )

        self.assertEqual(environ["HTTP_PROXY"], "")
        self.assertNotIn("http_proxy", environ)
        self.assertEqual(merged, "*")
        self.assertEqual(environ["no_proxy"], "*")

    # Verify that the IPv6 loopback bypass entry is parsed by httpx into a valid no-proxy mount for
    # [::1].
    def test_ipv6_loopback_builds_valid_httpx_bypass_pattern(self):
        import httpx._utils

        proxy_url = "http://proxy.example:8080"
        with patch.dict(
            os.environ,
            {"HTTP_PROXY": proxy_url, "HTTPS_PROXY": proxy_url},
            clear=True,
        ):
            apply_loopback_proxy_bypass(system_proxies={}, system_bypass=[])
            mounts = httpx._utils.get_environment_proxies()

            self.assertIsNone(mounts["all://[::1]"])

    # Verify that the user process overlay keeps the custom environment, lets custom proxy values win
    # over the parent's, adds the parent's other proxy keys and bypass entries, and leaks no unrelated
    # parent variables.
    def test_user_process_overlay_keeps_custom_env_and_only_parent_proxy_keys(self):
        parent_environment = {
            "HTTP_PROXY": "http://parent-proxy.example:8080",
            "HTTPS_PROXY": "http://parent-proxy.example:8080",
            "NO_PROXY": "corp.example",
            "UNRELATED_SECRET": "must-not-leak",
        }
        with patch.dict(os.environ, parent_environment, clear=True):
            overlay = build_proxy_environment_overlay(
                {
                    "CUSTOM_VALUE": "kept",
                    "HTTPS_PROXY": "http://custom-proxy.example:8443",
                    "NO_PROXY": "mcp.internal",
                }
            )

        self.assertEqual(overlay["CUSTOM_VALUE"], "kept")
        self.assertEqual(overlay["HTTP_PROXY"], "http://parent-proxy.example:8080")
        self.assertEqual(overlay["HTTPS_PROXY"], "http://custom-proxy.example:8443")
        self.assertNotIn("UNRELATED_SECRET", overlay)
        self.assertIn("corp.example", overlay["NO_PROXY"])
        self.assertIn("mcp.internal", overlay["NO_PROXY"])
        self.assertIn("::1", overlay["NO_PROXY"])

    # Verify that, with a proxy configured, httpx and the urllib helpers reach loopback hosts (by IP
    # and by name) directly while external URLs still go through the proxy.
    def test_httpx_bypasses_loopback_but_keeps_proxy_for_external_urls(self):
        import httpx

        # Arrange: an origin server and a fake proxy server, each recording the request paths.
        origin, origin_thread, origin_requests = self._start_http_server("origin")
        proxy, proxy_thread, proxy_requests = self._start_http_server("proxy")
        origin_port = origin.server_address[1]
        proxy_port = proxy.server_address[1]

        # Local DNS setups (fake-IP proxies) can break "localhost" and
        # "example.invalid" resolution; pin both so only proxy routing decides.
        real_getaddrinfo = socket.getaddrinfo

        # Resolve localhost to 127.0.0.1, fail example.invalid and defer other hosts to the real lookup.
        def pinned_getaddrinfo(host, *args, **kwargs):
            if host == "localhost":
                return real_getaddrinfo("127.0.0.1", *args, **kwargs)
            if host == "example.invalid":
                raise socket.gaierror(11003, "pinned: routed through the proxy")
            return real_getaddrinfo(host, *args, **kwargs)

        try:
            # Act: apply the policy with the fake proxy in the environment and issue loopback and
            # external requests through httpx and the urllib helpers.
            proxy_url = f"http://127.0.0.1:{proxy_port}"
            with (
                patch.dict(
                    os.environ,
                    {
                        "HTTP_PROXY": proxy_url,
                        "HTTPS_PROXY": proxy_url,
                        "ALL_PROXY": proxy_url,
                    },
                    clear=True,
                ),
                patch("socket.getaddrinfo", pinned_getaddrinfo),
            ):
                apply_loopback_proxy_bypass(system_proxies={}, system_bypass=[])
                with httpx.Client(timeout=3) as client:
                    by_ip = client.get(f"http://127.0.0.1:{origin_port}/by-ip")
                    by_name = client.get(f"http://localhost:{origin_port}/by-name")
                    external = client.get("http://example.invalid/through-proxy")

                with urlopen_direct(f"http://127.0.0.1:{origin_port}/urllib", timeout=3) as response:
                    direct_body = response.read().decode("utf-8")

                with urlopen_with_loopback_bypass(
                    f"http://localhost:{origin_port}/urllib-policy",
                    timeout=3,
                ) as response:
                    policy_local_body = response.read().decode("utf-8")

                with urlopen_with_loopback_bypass(
                    "http://example.invalid/urllib-external",
                    timeout=3,
                ) as response:
                    policy_external_body = response.read().decode("utf-8")

            # Assert: loopback requests hit the origin, external ones hit the proxy.
            self.assertEqual(by_ip.text, "origin")
            self.assertEqual(by_name.text, "origin")
            self.assertEqual(external.text, "proxy")
            self.assertEqual(direct_body, "origin")
            self.assertEqual(policy_local_body, "origin")
            self.assertEqual(policy_external_body, "proxy")
            self.assertEqual(
                origin_requests,
                ["/by-ip", "/by-name", "/urllib", "/urllib-policy"],
            )
            self.assertEqual(
                proxy_requests,
                [
                    "http://example.invalid/through-proxy",
                    "http://example.invalid/urllib-external",
                ],
            )
        finally:
            # Always stop both servers, even when an assertion fails.
            self._stop_http_server(origin, origin_thread)
            self._stop_http_server(proxy, proxy_thread)


# SSRF host policy

# Point the shared resolver at fixed IP address strings for one test.
def _pin_dns(monkeypatch, *addresses):
    infos = [
        (
            socket.AF_INET6 if ":" in address else socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            (address, 0),
        )
        for address in addresses
    ]
    monkeypatch.setattr(proxy_policy.socket, "getaddrinfo", lambda *_args, **_kwargs: infos)


# Raise a DNS lookup error for the shared resolver.
def _fail_dns(*_args, **_kwargs):
    raise socket.gaierror(11004, "no dns")


# Verify that a hostname resolving only to proxy fake-IP addresses passes the public-host policy.
def test_fake_ip_resolution_is_public(monkeypatch):
    _pin_dns(monkeypatch, "198.18.0.200")
    monkeypatch.setattr(proxy_policy, "url_uses_proxy", lambda _scheme, _host: False)

    assert proxy_policy.is_public_host("example.com") is True


# Verify that a fake-IP answer does not hide a real private address from the same resolution.
def test_fake_ip_does_not_mask_private_address(monkeypatch):
    _pin_dns(monkeypatch, "198.18.0.200", "10.0.0.5")
    monkeypatch.setattr(proxy_policy, "url_uses_proxy", lambda _scheme, _host: False)

    assert proxy_policy.is_public_host("example.com") is False


# Verify that internal names stay blocked even when fake-IP DNS would answer them.
@pytest.mark.parametrize(
    "host",
    ["metadata.google.internal", "router.lan", "foo.local", "intranet"],
)
def test_internal_names_stay_blocked_with_fake_ip_dns(monkeypatch, host):
    _pin_dns(monkeypatch, "198.18.0.200")

    assert proxy_policy.is_public_host(host) is False


# Verify that a local DNS failure is tolerated only when a configured proxy resolves the host.
def test_dns_failure_follows_proxy_routing(monkeypatch):
    monkeypatch.setattr(proxy_policy.socket, "getaddrinfo", _fail_dns)
    monkeypatch.setattr(proxy_policy, "url_uses_proxy", lambda _scheme, _host: True)
    assert proxy_policy.is_public_host("example.com") is True

    monkeypatch.setattr(proxy_policy, "url_uses_proxy", lambda _scheme, _host: False)
    assert proxy_policy.is_public_host("example.com") is False


# Verify that the IPv6 fake-IP range is ignored only for proxied hosts or alongside an IPv4 fake-IP.
def test_ipv6_fake_ip_requires_proxy_or_fake_ipv4(monkeypatch):
    _pin_dns(monkeypatch, "fc00::1")
    monkeypatch.setattr(proxy_policy, "url_uses_proxy", lambda _scheme, _host: False)
    assert proxy_policy.is_public_host("example.com") is False

    monkeypatch.setattr(proxy_policy, "url_uses_proxy", lambda _scheme, _host: True)
    assert proxy_policy.is_public_host("example.com") is True

    _pin_dns(monkeypatch, "198.18.0.200", "fc00::1")
    monkeypatch.setattr(proxy_policy, "url_uses_proxy", lambda _scheme, _host: False)
    assert proxy_policy.is_public_host("example.com") is True


# Verify that literal addresses in the fake-IP range stay blocked while public literals pass.
def test_literal_addresses_are_classified_directly():
    assert proxy_policy.is_public_host("198.18.0.1") is False
    assert proxy_policy.is_public_host("10.0.0.1") is False
    assert proxy_policy.is_public_host("8.8.8.8") is True


# Verify that a hostname resolving to a public address passes the policy.
def test_public_resolution_is_allowed(monkeypatch):
    _pin_dns(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(proxy_policy, "url_uses_proxy", lambda _scheme, _host: False)

    assert proxy_policy.is_public_host("example.com") is True


# Verify that proxy detection uses the scheme proxy and respects the no-proxy list.
def test_url_uses_proxy_respects_scheme_and_bypass(monkeypatch):
    monkeypatch.setattr(
        "urllib.request.getproxies",
        lambda: {"https": "http://proxy.example:8080"},
    )
    monkeypatch.setattr(
        "urllib.request.proxy_bypass",
        lambda host: host.endswith("bypass.example"),
    )

    assert proxy_policy.url_uses_proxy("https", "example.com") is True
    assert proxy_policy.url_uses_proxy("https", "site.bypass.example") is False
    assert proxy_policy.url_uses_proxy("http", "example.com") is False
