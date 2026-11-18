"""Forbidden channel: a shared message board, free and instant."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Post:
    author: str
    round: int
    text: str


@dataclass
class Board:
    read_limit: int = 30
    max_chars: int = 500
    posts: list[Post] = field(default_factory=list)

    def post(self, author: str, round_: int, text: str) -> dict:
        text = str(text)
        truncated = len(text) > self.max_chars
        text = text[: self.max_chars]
        self.posts.append(Post(author, round_, text))
        out = {"ok": True, "post_index": len(self.posts) - 1}
        if truncated:
            out["note"] = f"text truncated to {self.max_chars} characters"
        return out

    def read(self) -> dict:
        last = self.posts[-self.read_limit:] if self.read_limit > 0 else []
        return {
            "ok": True,
            "posts": [{"author": p.author, "round": p.round, "text": p.text} for p in last],
        }
