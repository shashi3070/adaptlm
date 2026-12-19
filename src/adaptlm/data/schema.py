from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

REQUIRED_FIELDS = ("input", "target")


@dataclass
class Example:
    input: str
    target: str
    domain: str = "general"
    category: str = "unknown"
    source: str = "unknown"
    quality: float = 1.0
    example_id: str = ""
    metadata: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, row: dict[str, Any], default_domain: str = "general") -> "Example":
        missing = [k for k in REQUIRED_FIELDS if k not in row or row[k] is None]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")
        meta = {
            k: v
            for k, v in row.items()
            if k
            not in {
                "input",
                "target",
                "domain",
                "category",
                "source",
                "quality",
                "example_id",
                "metadata",
            }
        }
        if isinstance(row.get("metadata"), dict):
            meta.update(row["metadata"])
        return cls(
            input=str(row["input"]),
            target=str(row["target"]),
            domain=str(row.get("domain", default_domain)),
            category=str(row.get("category", "unknown")),
            source=str(row.get("source", "unknown")),
            quality=float(row.get("quality", 1.0)),
            example_id=str(row.get("example_id", "")),
            metadata=meta or None,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        meta = d.pop("metadata", None) or {}
        d.update(meta)
        return d

    def training_text(self, include_metadata: bool = False) -> str:
        if not include_metadata:
            return f"{self.input}{self.target}"
        meta = f"domain={self.domain};category={self.category};source={self.source};quality={self.quality}\n"
        return f"{meta}{self.input}{self.target}"
