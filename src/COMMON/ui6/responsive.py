"""Responsive sizing helpers for Apollo PyQt6 pages.

Use layouts first. Qt 6 already handles high-DPI scaling; this module adapts
logical design dimensions to the available desktop resolution without double
scaling Windows DPI.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from PyQt6.QtCore import QRect
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QWidget

REFERENCE_WIDTH = 1920
REFERENCE_HEIGHT = 1080
MIN_SCALE = 0.72
MAX_SCALE = 1.30

def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))

@dataclass(frozen=True)
class ResponsiveMetrics:
    width: int
    height: int
    scale: float

    def px(self, value: float, minimum: int = 1) -> int:
        return max(minimum, int(round(value * self.scale)))

    def font_px(self, value: float, minimum: int = 10, maximum: int = 40) -> int:
        return max(minimum, min(maximum, self.px(value)))

    def radius(self, value: float = 12) -> int:
        return self.px(value, 2)

    def spacing(self, value: float = 12) -> int:
        return self.px(value, 2)

    @classmethod
    def from_rect(cls, rect: QRect) -> "ResponsiveMetrics":
        width = max(1, rect.width())
        height = max(1, rect.height())
        raw = min(width / REFERENCE_WIDTH, height / REFERENCE_HEIGHT)
        return cls(width, height, _clamp(raw, MIN_SCALE, MAX_SCALE))

    @classmethod
    def from_widget(cls, widget: Optional[QWidget] = None) -> "ResponsiveMetrics":
        if widget is not None and widget.windowHandle() is not None:
            screen = widget.windowHandle().screen()
        else:
            screen = QGuiApplication.primaryScreen()
        if screen is None:
            return cls(REFERENCE_WIDTH, REFERENCE_HEIGHT, 1.0)
        return cls.from_rect(screen.availableGeometry())

def current_metrics(widget: Optional[QWidget] = None) -> ResponsiveMetrics:
    return ResponsiveMetrics.from_widget(widget)
