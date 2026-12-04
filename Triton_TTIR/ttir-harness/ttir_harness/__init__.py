"""An agent operates on frozen TTIR; a case supplies the kernel's call contract."""

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Case:
    args: tuple
    grid: tuple
    outputs: dict
    expected: dict
    tolerances: dict
    options: dict = field(default_factory=dict)
    reset: Callable = lambda: None
    check_extra: Callable = lambda: None
    repeat_safe: bool = True
