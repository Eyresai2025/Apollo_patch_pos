"""Shared Apollo PyQt6 colour tokens and base styling."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ApolloTheme:
    PURPLE: str = "#6D28D9"
    PURPLE_2: str = "#7C3AED"
    PURPLE_3: str = "#8B5CF6"
    DEEP: str = "#160B2F"
    DEEP_2: str = "#241246"
    BG: str = "#F6F4FB"
    PANEL: str = "#FFFFFF"
    TEXT: str = "#171528"
    TEXT_2: str = "#4E485B"
    MUTED: str = "#817B8D"
    MUTED_2: str = "#9891A2"
    LINE: str = "#E6E1EF"
    SOFT: str = "#FCFBFE"
    SOFT_PURPLE: str = "#F3EFFF"
    SUCCESS: str = "#169B50"
    DANGER: str = "#DC3545"
    WARNING: str = "#D97706"

    @classmethod
    def app_stylesheet(cls) -> str:
        return f"""
        QToolTip {{
            background: {cls.PANEL}; color: {cls.TEXT};
            border: 1px solid {cls.LINE}; padding: 5px 8px;
        }}
        """
