from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path


class LocalStorage:
    def __init__(self, root: Path, client_secret: bytes):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.client_secret = client_secret

    def pseudo_id(self, raw_uid: str, kind: str) -> str:
        return hmac.new(self.client_secret, raw_uid.encode("utf-8"), hashlib.sha256).hexdigest()

    def token_path(self, pseudo_id: str, suffix: str = ".dcm") -> Path:
        safe = "".join(ch for ch in pseudo_id if ch in "0123456789abcdef")
        if len(safe) != 64:
            raise ValueError("invalid storage token")
        path = (self.root / safe[:2] / (safe + suffix)).resolve()
        if self.root not in path.parents:
            raise ValueError("storage path escapes configured root")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_bytes(self, pseudo_id: str, content: bytes, suffix: str = ".dcm") -> Path:
        path = self.token_path(pseudo_id, suffix)
        temp = path.with_suffix(path.suffix + ".part")
        temp.write_bytes(content)
        os.replace(temp, path)
        return path

    def sha256(self, content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()
