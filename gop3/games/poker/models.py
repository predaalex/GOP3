"""Data models representing extracted Poker table state and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PokerTableState:
    """Snapshot of all extracted information from a Poker table frame."""

    my_money: Optional[int]
    pot: Optional[int]
    call_amount: Optional[int]
    hand: List[str] = field(default_factory=list)
    board: List[str] = field(default_factory=list)
    opponents: int = 0
    raw_ocr: Dict[str, str] = field(default_factory=dict)
