"""Content-addressed archive of raw provider payloads (never overwritten)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class RawArchive:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def save(self, provider: str, content: bytes, suffix: str = ".csv") -> tuple[str, str]:
        """Store ``content``; return (sha256, path relative to the archive root)."""
        digest = sha256_bytes(content)
        relative = Path(provider) / f"{digest}{suffix}"
        target = self.root / relative
        if target.exists():
            if sha256_bytes(target.read_bytes()) != digest:
                raise RuntimeError(f"Archived payload is corrupted: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(content)
            os.replace(temporary, target)
        return digest, relative.as_posix()

    def load(self, relative: str) -> bytes:
        content = (self.root / relative).read_bytes()
        expected = Path(relative).stem
        if sha256_bytes(content) != expected:
            raise RuntimeError(f"Archived payload does not match its hash: {relative}")
        return content
