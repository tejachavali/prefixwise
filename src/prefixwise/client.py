"""Read the trace API from Python. The token is for Prefixwise, not an inference provider."""

import http.client
import ipaddress
import json
import math
from urllib.parse import urlsplit

from .api import PREFIX


class ClientError(Exception):
    """A failed HTTP request. Never include a response body, credential or query."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"Prefixwise API returned HTTP {status}")


class Client:
    """Connect directly to the server origin. No redirects, proxies, saved tokens or automatic retries."""

    def __init__(self, base_url: str, *, token: str, timeout: float = 10):
        url = urlsplit(base_url)
        if (not url.hostname or url.scheme not in ("http", "https") or url.username is not None
                or url.path not in ("", "/") or url.query or url.fragment or url.port == 0
                or any(c.isspace() or ord(c) < 32 for c in base_url)):
            raise ValueError("expected a Prefixwise HTTP(S) origin without credentials, path or query")
        if url.scheme == "http" and url.hostname != "localhost":
            try:
                local = ipaddress.ip_address(url.hostname).is_loopback
            except ValueError:
                local = False
            if not local:
                raise ValueError("use HTTPS for a non-loopback Prefixwise server")
        if (not isinstance(token, str) or not token or not token.isascii()
                or not token.isprintable() or token.strip() != token):
            raise ValueError("expected a nonempty Prefixwise token")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number of seconds")
        self._url, self._token, self._timeout = url, token, timeout

    def _request(self, path, *, data=None, content_type=None):
        url = self._url
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = cls(url.hostname, url.port, timeout=self._timeout)
        headers = {"X-Prefixwise-Token": self._token, "Accept": "application/json"}
        if content_type:
            headers["Content-Type"] = content_type
        try:
            conn.request("GET" if data is None else "POST", PREFIX + path, body=data, headers=headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ClientError(response.status)
                return json.loads(response.read())
        finally:
            conn.close()

    def discover(self) -> dict:
        """List names registered by the server operator; does not read trace contents."""
        return self._request("/apps")

    def observe(self, app: str) -> dict:
        """Read one registered export's measurements, as in observe --json."""
        from . import registry

        registry._check_app(app, "app")
        return self._request(f"/apps/{app}/observe")
