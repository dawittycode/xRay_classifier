from __future__ import annotations

import ipaddress
import json
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass(frozen=True)
class LocalWebhook:
    url: str
    allowlist: tuple[str, ...]

    def send(self, payload: dict[str, object]) -> None:
        parsed = urlparse(self.url)
        if parsed.scheme != "https":
            raise ValueError("webhook must use HTTPS")
        host = parsed.hostname
        if not host:
            raise ValueError("webhook host is missing")
        address = ipaddress.ip_address(host)
        if not any(address in ipaddress.ip_network(network) for network in self.allowlist):
            raise ValueError("webhook destination is outside the configured private allowlist")
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=5) as response:
            if response.status >= 300:
                raise ValueError("local webhook rejected result")
