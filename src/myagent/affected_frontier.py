"""Fair, bounded node expansion with independently resumable adjacency pages."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable


class AffectedFrontier:
    def __init__(self, roots: Iterable[str], max_nodes: int) -> None:
        roots = list(dict.fromkeys(roots))
        self.roots = deque((root, 0) for root in roots)
        self.discovered: deque[tuple[str, int]] = deque()
        self.pages: deque[tuple[str, int]] = deque()
        self.queued = set(roots)
        self.started: set[str] = set()
        self.max_nodes = max_nodes
        self.turn = 0

    def append(self, symbol: str) -> None:
        if symbol not in self.queued:
            self.queued.add(symbol)
            self.discovered.append((symbol, 0))

    def append_priority(self, symbol: str) -> None:
        """Queue a bounded boundary node ahead of broad discovered fan-out."""

        if symbol not in self.queued:
            self.queued.add(symbol)
            self.discovered.appendleft((symbol, 0))

    def extend(self, symbols: Iterable[str]) -> None:
        for symbol in symbols:
            self.append(symbol)

    def resume(self, symbol: str, offset: int) -> None:
        self.pages.append((symbol, offset))

    def pop_page(self) -> tuple[str, int] | None:
        queues = (self.roots, self.discovered, self.pages)
        for _ in range(3):
            queue = queues[self.turn]
            self.turn = (self.turn + 1) % 3
            if not queue:
                continue
            symbol, offset = queue[0]
            if symbol not in self.started and len(self.started) >= self.max_nodes:
                continue
            queue.popleft()
            self.started.add(symbol)
            return symbol, offset
        return None

    def __bool__(self) -> bool:
        return bool(self.roots or self.discovered or self.pages)
