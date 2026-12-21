from __future__ import annotations

from dataclasses import dataclass

CODE_INDEX_DERIVATION_VERSION = "myagent-code-index-v171"


@dataclass(frozen=True)
class SymbolRecord:
    name: str
    qualified_name: str
    kind: str
    file_path: str
    start_line: int
    end_line: int
    file_hash: str
    confidence: float
    provenance: str


@dataclass(frozen=True)
class EdgeRecord:
    src_symbol: str
    dst_symbol: str
    edge_type: str
    file_path: str
    line: int
    file_hash: str
    confidence: float
    provenance: str
