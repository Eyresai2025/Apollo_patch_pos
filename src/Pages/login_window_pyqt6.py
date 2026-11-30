"""Apollo PyQt6 login page - migration step 1.

Preserves the existing SecurityService/UserPrincipal authentication backend and
replaces only the UI layer. During staged migration, test this module in its own
PyQt6 process; do not load it inside the current PyQt5 QApplication.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QEvent, QEasingCurve, QPropertyAnimation, QSettings, QSize, QTimer, Qt
from PyQt6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QFrame, QGraphicsDropShadowEffect,
    QGraphicsOpacityEffect, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from src.COMMON.security import SecurityService, UserPrincipal, get_security_service
from src.COMMON.structured_logging import get_logger
from src.COMMON.ui6.responsive import current_metrics
from src.COMMON.ui6.theme import ApolloTheme

logger = get_logger(__name__, component="AUTH_UI")
T = ApolloTheme


def _app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        if hasattr(sys, "_MEIPASS"):
            return Path(sys._MEIPASS)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


class HeroPanel(QFrame):
    """Industrial hero image shown slightly inset instead of aggressively cropped."""
    def __init__(self, image_path: Path, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._pixmap = QPixmap(str(image_path)) if image_path.exists() else QPixmap()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def paintEvent(self, event):  # noqa: N802
        # Draw the base frame first, then our custom image/background.
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = self.rect()
        painter.fillRect(rect, QColor(T.DEEP))

        # Keep the whole hero image visible. The previous version used
        # KeepAspectRatioByExpanding, which made the tyre/photo feel too large.
        if not self._pixmap.isNull():
            target_w = max(1, int(rect.width() * 0.94))
            target_h = max(1, int(rect.height() * 0.96))
            scaled = self._pixmap.scaled(
                target_w, target_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (rect.width() - scaled.width()) // 2
            y = (rect.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)

        # Blend the photo into the purple hero background.
        gradient = QLinearGradient(0, 0, max(1, rect.width()), 0)
        gradient.setColorAt(0.0, QColor(20, 9, 43, 238))
        gradient.setColorAt(0.48, QColor(28, 13, 60, 166))
        gradient.setColorAt(1.0, QColor(24, 12, 50, 70))
        painter.fillRect(rect, gradient)

        painter.setPen(QPen(QColor(255, 255, 255, 9), 1))
        step = max(32, int(rect.width() / 18))
        for x in range(0, rect.width(), step):
            painter.drawLine(x, 0, x, rect.height())
        for y in range(0, rect.height(), step):
            painter.drawLine(0, y, rect.width(), y)
        painter.end()


class NoticeDialog(QDialog):
    """Small Apollo-styled replacement for native QMessageBox popups."""
    def __init__(self, title: str, message: str, parent: Optional[QWidget] = None,
                 tone: str = "info"):
        super().__init__(parent)
        self.metrics = current_metrics(self)
        self.setModal(True)
        self.setWindowTitle(title)
        self.setMinimumWidth(self.metrics.px(430))
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        root = QVBoxLayout(self)
        root.setContentsMargins(self.metrics.px(24), self.metrics.px(22),
                                self.metrics.px(24), self.metrics.px(20))
        root.setSpacing(self.metrics.px(14))

        row = QHBoxLayout()
        row.setSpacing(self.metrics.px(14))
        icon = QLabel("i" if tone == "info" else "!")
        icon.setObjectName("noticeIcon")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setFixedSize(self.metrics.px(42), self.metrics.px(42))
        body = QVBoxLayout()
        heading = QLabel(title)
        heading.setObjectName("noticeTitle")
        text = QLabel(message)
        text.setObjectName("noticeText")
        text.setWordWrap(True)
        body.addWidget(heading)
        body.addWidget(text)
        row.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)
        row.addLayout(body, 1)
        root.addLayout(row)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        ok = QPushButton("OK")
        ok.setObjectName("noticeOk")
        ok.setDefault(True)
        ok.clicked.connect(self.accept)
        buttons.addWidget(ok)
        root.addLayout(buttons)

        accent = T.DANGER if tone == "error" else (T.WARNING if tone == "warning" else T.PURPLE)
        soft = "#FFF4F5" if tone == "error" else ("#FFF8EB" if tone == "warning" else "#F5F1FF")
        s = self.metrics.scale
        self.setStyleSheet(f"""
        QDialog {{ background:#FFFFFF; border:1px solid #D8CFE7; }}
        QLabel#noticeIcon {{ background:{soft}; color:{accent}; border:2px solid {accent};
          border-radius:{max(18,int(21*s))}px; font-size:{max(16,int(20*s))}px; font-weight:800; }}
        QLabel#noticeTitle {{ color:{T.TEXT}; font-size:{max(13,int(16*s))}px; font-weight:800; }}
        QLabel#noticeText {{ color:{T.TEXT_2}; font-size:{max(11,int(13*s))}px; }}
        QPushButton#noticeOk {{ min-width:{max(80,int(94*s))}px; min-height:{max(34,int(40*s))}px;
          background:{T.PURPLE}; color:white; border:0; border-radius:{max(7,int(9*s))}px; font-weight:700; }}
        QPushButton#noticeOk:hover {{ background:{T.PURPLE_2}; }}
        """)


def show_notice(parent: Optional[QWidget], title: str, message: str, tone: str = "info") -> None:
    NoticeDialog(title, message, parent, tone=tone).exec()


class PasswordChangeDialog(QDialog):
    def __init__(self, service: SecurityService, user: UserPrincipal,
                 current_password: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.service = service
        self.user = user
        self.current_password = current_password
        self.metrics = current_metrics(self)
        self.setModal(True)
        self.setWindowTitle("Change Temporary Password")
        self.setMinimumWidth(self.metrics.px(480))

        root = QVBoxLayout(self)
        root.setContentsMargins(self.metrics.px(28), self.metrics.px(28),
                                self.metrics.px(28), self.metrics.px(24))
        root.setSpacing(self.metrics.px(14))
        title = QLabel("Create a new password")
        title.setObjectName("dialogTitle")
        root.addWidget(title)
        rule = QLabel(
            f"Use at least {service.config.password_min_length} characters "
            "with at least one letter and one number."
        )
        rule.setWordWrap(True)
        rule.setObjectName("dialogHint")
        root.addWidget(rule)
        self.new_password = QLineEdit()
        self.new_password.setPlaceholderText("New password")
        self.new_password.setEchoMode(QLineEdit.EchoMode.Password)
        root.addWidget(self.new_password)
        self.confirm_password = QLineEdit()
        self.confirm_password.setPlaceholderText("Confirm password")
        self.confirm_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.confirm_password.returnPressed.connect(self._save)
        root.addWidget(self.confirm_password)

        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.setObjectName("secondaryButton")
        cancel.clicked.connect(self.reject)
        save = QPushButton("Change Password")
        save.setObjectName("primaryButton")
        save.clicked.connect(self._save)
        row.addWidget(cancel)
        row.addWidget(save)
        root.addLayout(row)

        s = self.metrics.scale
        self.setStyleSheet(f"""
        QDialog {{ background:{T.PANEL}; }}
        QLabel#dialogTitle {{ color:{T.TEXT}; font-size:{max(18,int(23*s))}px; font-weight:700; }}
        QLabel#dialogHint {{ color:{T.MUTED}; font-size:{max(11,int(13*s))}px; }}
        QLineEdit {{ min-height:{max(42,int(50*s))}px; border:1px solid {T.LINE};
          border-radius:{max(8,int(11*s))}px; background:{T.SOFT}; color:{T.TEXT};
          padding:0 {max(10,int(14*s))}px; font-size:{max(11,int(13*s))}px; }}
        QLineEdit:focus {{ border:1px solid {T.PURPLE_3}; background:white; }}
        QPushButton {{ min-height:{max(38,int(44*s))}px; padding:0 {max(14,int(18*s))}px;
          border-radius:{max(8,int(10*s))}px; font-weight:700; }}
        QPushButton#primaryButton {{ background:{T.PURPLE}; color:white; border:0; }}
        QPushButton#secondaryButton {{ background:white; color:{T.TEXT_2}; border:1px solid {T.LINE}; }}
        """)

    def _save(self, _checked: bool = False):
        new_password = self.new_password.text()
        confirm = self.confirm_password.text()
        if new_password != confirm:
            show_notice(self, "Password", "The passwords do not match.", tone="warning")
            return
        ok, message = self.service.change_password(self.user, self.current_password, new_password)
        if not ok:
            show_notice(self, "Password", message, tone="warning")
            return
        show_notice(self, "Password updated", message, tone="info")
        self.accept()


class LoginWindow(QDialog):
    """Simple responsive Apollo login backed by the existing RBAC service."""
    def __init__(self, media_path: Optional[str] = None,
                 service: Optional[SecurityService] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.service = service or get_security_service()
        self.logged_in_user: Optional[UserPrincipal] = None
        self.settings = QSettings("EyResAI", "ApolloSmartQC")
        self._password_visible = False
        self._fade_animation: Optional[QPropertyAnimation] = None

        base_dir = _app_base_dir()
        self.media_path = Path(media_path) if media_path else base_dir / "media"
        self.img_dir = self.media_path / "img"
        self.setModal(True)
        self.setWindowTitle("Apollo Tyres · Login")
        icon = self.img_dir / "Apollo.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.setWindowFlags(
            Qt.WindowType.Window | Qt.WindowType.WindowTitleHint |
            Qt.WindowType.WindowSystemMenuHint | Qt.WindowType.WindowMinimizeButtonHint |
            Qt.WindowType.WindowMaximizeButtonHint | Qt.WindowType.WindowCloseButtonHint
        )
        self.metrics = current_metrics(self)
        self.setMinimumSize(self.metrics.px(1024), self.metrics.px(640))
        self.resize(self.metrics.width, self.metrics.height)
        self._build_ui()
        self._restore_identifier()
        self._apply_responsive_styles()
        QTimer.singleShot(0, self.showMaximized)
        QTimer.singleShot(100, self.login_identifier.setFocus)

    def _build_ui(self):
        self.root_layout = QHBoxLayout(self)
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.root_layout.setSpacing(0)

        self.hero = HeroPanel(self.img_dir / "login_hero_simple.jpg")
        self.hero_layout = QVBoxLayout(self.hero)
        self._build_hero_content()

        self.login_side = QFrame()
        self.login_side.setObjectName("loginSide")
        self.login_side_layout = QVBoxLayout(self.login_side)

        self.version_label = QLabel("Version v1.0")
        self.version_label.setObjectName("versionLabel")
        self.version_label.setAlignment(Qt.AlignmentFlag.AlignRight)

        # Two-layer card creates a clearly separated, slightly 3D border on the
        # pale login background without making the design heavy.
        self.login_card_shell = QFrame()
        self.login_card_shell.setObjectName("loginCardShell")
        shell_layout = QVBoxLayout(self.login_card_shell)
        shell_layout.setContentsMargins(2, 2, 2, 2)
        shell_layout.setSpacing(0)

        self.login_card = QFrame()
        self.login_card.setObjectName("loginCard")
        self.card_layout = QVBoxLayout(self.login_card)
        self._build_login_card()
        shell_layout.addWidget(self.login_card)

        content = QVBoxLayout()
        content.addWidget(self.version_label)
        content.addStretch(1)
        card_row = QHBoxLayout()
        card_row.addStretch(1)
        card_row.addWidget(self.login_card_shell)
        card_row.addStretch(1)
        content.addLayout(card_row)
        content.addStretch(1)
        self.footer = QLabel("© EyRes.AI Solutions Pvt Ltd · Apollo Smart Tyre Inspection")
        self.footer.setObjectName("footerLabel")
        self.footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        content.addWidget(self.footer)
        self.login_side_layout.addLayout(content)

        self.root_layout.addWidget(self.hero, 55)
        self.root_layout.addWidget(self.login_side, 45)
        self._apply_card_shadow()

    def _apply_card_shadow(self):
        shadow = QGraphicsDropShadowEffect(self.login_card_shell)
        shadow.setBlurRadius(54)
        shadow.setOffset(0, 16)
        shadow.setColor(QColor(54, 34, 88, 76))
        self.login_card_shell.setGraphicsEffect(shadow)

    def _build_hero_content(self):
        top = QHBoxLayout()
        self.eyres_logo = QLabel()
        self.logo_divider = QFrame()
        self.logo_divider.setObjectName("logoDivider")
        self.apollo_logo = QLabel()
        top.addWidget(self.eyres_logo, 0, Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.logo_divider, 0, Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.apollo_logo, 0, Qt.AlignmentFlag.AlignVCenter)
        top.addStretch(1)

        self.hero_kicker = QLabel("SMART TYRE INSPECTION")
        self.hero_kicker.setObjectName("heroKicker")
        self.hero_title = QLabel("AI-powered quality inspection\nfor production.")
        self.hero_title.setObjectName("heroTitle")
        self.hero_title.setWordWrap(True)
        self.hero_description = QLabel(
            "One simple workspace for vision inspection, laser measurement "
            "and manufacturing traceability."
        )
        self.hero_description.setObjectName("heroDescription")
        self.hero_description.setWordWrap(True)
        self.hero_micro = QLabel("•  AI Vision     •  3D Measurement     •  Production QC")
        self.hero_micro.setObjectName("heroMicro")
        self.hero_micro.setWordWrap(True)

        inner = QVBoxLayout()
        inner.addLayout(top)
        inner.addStretch(1)
        inner.addWidget(self.hero_kicker)
        inner.addWidget(self.hero_title)
        inner.addWidget(self.hero_description)
        inner.addWidget(self.hero_micro)
        self.hero_layout.addLayout(inner)

    def _build_login_card(self):
        self.welcome_label = QLabel("WELCOME BACK")
        self.welcome_label.setObjectName("welcomeLabel")
        self.login_title = QLabel("Sign in to Apollo")
        self.login_title.setObjectName("loginTitle")
        self.login_description = QLabel(
            "Use your authorized account to access the tyre inspection system."
        )
        self.login_description.setObjectName("loginDescription")
        self.login_description.setWordWrap(True)
        self.card_layout.addWidget(self.welcome_label)
        self.card_layout.addWidget(self.login_title)
        self.card_layout.addWidget(self.login_description)

        user_label = QLabel("Username or Email")
        user_label.setObjectName("fieldLabel")
        self.card_layout.addWidget(user_label)
        self.user_field, self.login_identifier, _ = self._make_field(
            "✉", "Enter username or email", False
        )
        self.card_layout.addWidget(self.user_field)

        password_label = QLabel("Password")
        password_label.setObjectName("fieldLabel")
        self.card_layout.addWidget(password_label)
        self.password_field, self.login_password, self.password_toggle = self._make_field(
            "●", "Enter password", True
        )
        self.login_password.returnPressed.connect(self._handle_login)
        self.password_toggle.clicked.connect(self._toggle_password_visibility)
        self.card_layout.addWidget(self.password_field)

        options = QHBoxLayout()
        self.remember_checkbox = QCheckBox("Remember username")
        self.remember_checkbox.setObjectName("rememberCheck")
        self.forgot_button = QPushButton("Forgot password?")
        self.forgot_button.setObjectName("linkButton")
        self.forgot_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.forgot_button.clicked.connect(self._open_forgot_password_dialog)
        options.addWidget(self.remember_checkbox)
        options.addStretch(1)
        options.addWidget(self.forgot_button)
        self.card_layout.addLayout(options)

        self.status_label = QLabel("")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        self.status_label.hide()
        self.card_layout.addWidget(self.status_label)

        self.login_btn = QPushButton("Sign In")
        self.login_btn.setObjectName("signInButton")
        self.login_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.login_btn.clicked.connect(self._handle_login)
        self.card_layout.addWidget(self.login_btn)

        # Visual-only Google sign-in option for now. The OAuth/backend flow will
        # be wired later; keeping it isolated prevents any change to the current
        # SecurityService authentication behavior.
        self.or_row = QHBoxLayout()
        self.or_row.setSpacing(self.metrics.px(10))
        self.or_left = QFrame()
        self.or_left.setObjectName("orDivider")
        self.or_left.setFrameShape(QFrame.Shape.HLine)
        self.or_right = QFrame()
        self.or_right.setObjectName("orDivider")
        self.or_right.setFrameShape(QFrame.Shape.HLine)
        self.or_label = QLabel("OR")
        self.or_label.setObjectName("orLabel")
        self.or_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.or_row.addWidget(self.or_left, 1)
        self.or_row.addWidget(self.or_label, 0)
        self.or_row.addWidget(self.or_right, 1)
        self.card_layout.addLayout(self.or_row)

        self.google_btn = QPushButton("Continue with Google")
        self.google_btn.setObjectName("googleButton")
        self.google_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        google_icon = self.img_dir / "google_g.svg"
        if google_icon.exists():
            self.google_btn.setIcon(QIcon(str(google_icon)))
            self.google_btn.setIconSize(QSize(self.metrics.px(20), self.metrics.px(20)))
        self.google_btn.clicked.connect(self._google_signin_placeholder)
        self.card_layout.addWidget(self.google_btn)

        self.secure_label = QLabel("◇  Secure industrial access")
        self.secure_label.setObjectName("secureLabel")
        self.secure_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.card_layout.addWidget(self.secure_label)

    def _make_field(self, icon_text: str, placeholder: str, password: bool):
        frame = QFrame()
        frame.setObjectName("fieldFrame")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        icon = QLabel(icon_text)
        icon.setObjectName("fieldIcon")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        line_edit = QLineEdit()
        line_edit.setObjectName("fieldEdit")
        line_edit.setPlaceholderText(placeholder)
        line_edit.setFrame(False)
        line_edit.setClearButtonEnabled(not password)
        line_edit.installEventFilter(self)
        line_edit._apollo_field_frame = frame
        frame.setProperty("active", False)
        toggle = None
        if password:
            line_edit.setEchoMode(QLineEdit.EchoMode.Password)
            toggle = QToolButton()
            toggle.setObjectName("passwordToggle")
            toggle.setText("Show")
            toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(icon)
        layout.addWidget(line_edit, 1)
        if toggle is not None:
            layout.addWidget(toggle)
        return frame, line_edit, toggle

    def _apply_responsive_styles(self):
        self.metrics = current_metrics(self)
        px = self.metrics.px
        fp = self.metrics.font_px
        self.hero_layout.setContentsMargins(px(54), px(42), px(46), px(70))
        self.card_layout.setContentsMargins(px(38), px(38), px(38), px(32))
        self.card_layout.setSpacing(px(12))
        self.login_side_layout.setContentsMargins(px(28), px(22), px(28), px(18))
        self.login_card_shell.setMinimumWidth(px(400))
        self.login_card_shell.setMaximumWidth(px(485))
        self.login_card.setMinimumWidth(px(396))
        self.login_card.setMaximumWidth(px(481))
        self.hero_description.setMaximumWidth(px(500))
        self.hero_title.setMaximumWidth(px(560))
        self._set_scaled_logo(self.eyres_logo, self.img_dir / "eyres_white_transparent.png",
                              px(58), px(220))
        self._set_scaled_logo(self.apollo_logo,
                              self.img_dir / "Apollo_white-removebg-preview.png",
                              px(66), px(190))
        self.logo_divider.setFixedSize(1, px(48))
        self.setStyleSheet(f"""
        QDialog {{ background:{T.BG}; }}
        QFrame#loginSide {{ background:#F5F2F9; }}
        QLabel#versionLabel {{ color:#8D889A; font-size:{fp(11)}px; }}
        QLabel#footerLabel {{ color:#A39CAD; font-size:{fp(10)}px; padding:{px(6)}px 0; }}
        QFrame#loginCardShell {{ background:#E7E0F1; border:2px solid #CEC2E0; border-radius:{px(24)}px; }}
        QFrame#loginCard {{ background:#FFFFFF; border:1px solid #FFFFFF; border-radius:{px(21)}px; }}
        QLabel#welcomeLabel {{ color:#7D768B; font-size:{fp(12)}px; font-weight:700; }}
        QLabel#loginTitle {{ color:{T.TEXT}; font-size:{fp(30)}px; font-weight:700; margin-top:{px(2)}px; }}
        QLabel#loginDescription {{ color:{T.MUTED}; font-size:{fp(13)}px; margin-bottom:{px(10)}px; }}
        QLabel#fieldLabel {{ color:{T.TEXT_2}; font-size:{fp(12)}px; font-weight:700; margin-top:{px(5)}px; }}
        QFrame#fieldFrame {{ background:#FFFFFF; border:2px solid #D7CFE5; border-radius:{px(12)}px; min-height:{px(52)}px; }}
        QFrame#fieldFrame:hover {{ border:2px solid #BFAFDF; }}
        QFrame#fieldFrame[active="true"] {{ border:2px solid {T.PURPLE_2}; background:#FFFFFF; }}
        QLabel#fieldIcon {{ color:#7255D9; min-width:{px(48)}px; max-width:{px(48)}px; font-size:{fp(16)}px; }}
        QLineEdit#fieldEdit {{ background:transparent; border:0; color:{T.TEXT}; font-size:{fp(13)}px; padding:0 {px(10)}px 0 0; selection-background-color:{T.PURPLE_3}; }}
        QToolButton#passwordToggle {{ border:0; background:transparent; color:#746D83; font-size:{fp(11)}px; font-weight:600; padding:0 {px(12)}px; }}
        QToolButton#passwordToggle:hover {{ color:{T.PURPLE}; }}
        QCheckBox#rememberCheck {{ color:#686271; font-size:{fp(12)}px; spacing:{px(7)}px; }}
        QCheckBox#rememberCheck::indicator {{ width:{px(16)}px; height:{px(16)}px; }}
        QPushButton#linkButton {{ background:transparent; border:0; color:{T.PURPLE}; font-size:{fp(12)}px; font-weight:700; padding:{px(5)}px 0; }}
        QLabel#statusLabel {{ color:{T.DANGER}; background:#FFF4F5; border:1px solid #FFD9DE; border-radius:{px(8)}px; padding:{px(8)}px {px(10)}px; font-size:{fp(11)}px; }}
        QPushButton#signInButton {{ min-height:{px(54)}px; border:0; border-radius:{px(13)}px; color:white; font-size:{fp(15)}px; font-weight:800; background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 {T.PURPLE_2},stop:1 #5B4CF2); margin-top:{px(4)}px; }}
        QPushButton#signInButton:disabled {{ background:#B8A9E3; color:#F6F2FF; }}
        QFrame#orDivider {{ color:#E3DDEC; background:#E3DDEC; border:0; max-height:1px; min-height:1px; }}
        QLabel#orLabel {{ color:#948D9E; font-size:{fp(10)}px; font-weight:700; padding:0 {px(4)}px; }}
        QPushButton#googleButton {{ min-height:{px(50)}px; border:2px solid #D7CFE5; border-radius:{px(12)}px; background:#FFFFFF; color:{T.TEXT_2}; font-size:{fp(13)}px; font-weight:700; padding:0 {px(16)}px; text-align:center; }}
        QPushButton#googleButton:hover {{ border:2px solid #BFAFDF; background:#FAF8FF; }}
        QPushButton#googleButton:pressed {{ background:#F3EEFF; border:2px solid {T.PURPLE_3}; }}
        QLabel#secureLabel {{ color:{T.MUTED_2}; font-size:{fp(11)}px; margin-top:{px(4)}px; }}
        QLabel#heroKicker {{ color:#D5C7FF; font-size:{fp(13)}px; font-weight:700; }}
        QLabel#heroTitle {{ color:white; font-size:{fp(46, minimum=29, maximum=52)}px; font-weight:700; margin-top:{px(10)}px; }}
        QLabel#heroDescription {{ color:#D5CEE5; font-size:{fp(15)}px; margin-top:{px(8)}px; }}
        QLabel#heroMicro {{ color:#C8BEDD; font-size:{fp(12)}px; margin-top:{px(16)}px; }}
        QFrame#logoDivider {{ background:rgba(255,255,255,58); }}
        """)

    @staticmethod
    def _set_scaled_logo(label: QLabel, path: Path, height: int, max_width: int):
        if not path.exists():
            label.clear()
            return
        pixmap = QPixmap(str(path))
        scaled = pixmap.scaled(max_width, height, Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
        label.setPixmap(scaled)
        label.setFixedSize(scaled.size())

    def eventFilter(self, obj, event):  # noqa: N802
        if isinstance(obj, QLineEdit) and event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            frame = getattr(obj, "_apollo_field_frame", None)
            if isinstance(frame, QFrame):
                frame.setProperty("active", event.type() == QEvent.Type.FocusIn)
                frame.style().unpolish(frame)
                frame.style().polish(frame)
                frame.update()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        # Slightly reduce the hero/image footprint. Keep the form comfortable
        # on smaller desktop resolutions.
        if self.width() < 1280:
            self.root_layout.setStretch(0, 48)
            self.root_layout.setStretch(1, 52)
        else:
            self.root_layout.setStretch(0, 52)
            self.root_layout.setStretch(1, 48)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if self._fade_animation is not None:
            return
        effect = QGraphicsOpacityEffect(self.login_card_shell)
        self.login_card_shell.setGraphicsEffect(effect)
        effect.setOpacity(0.0)
        animation = QPropertyAnimation(effect, b"opacity", self)
        animation.setDuration(220)
        animation.setStartValue(0.0)
        animation.setEndValue(1.0)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.finished.connect(self._restore_shadow_after_fade)
        self._fade_animation = animation
        animation.start()

    def _restore_shadow_after_fade(self):
        self.login_card_shell.setGraphicsEffect(None)
        self._apply_card_shadow()

    def _restore_identifier(self):
        remember = self.settings.value("login/remember_username", False, type=bool)
        username = str(self.settings.value("login/username", "") or "")
        self.remember_checkbox.setChecked(remember)
        if remember and username:
            self.login_identifier.setText(username)

    def _persist_identifier_preference(self, identifier: str):
        remember = self.remember_checkbox.isChecked()
        self.settings.setValue("login/remember_username", remember)
        self.settings.setValue("login/username", identifier if remember else "")
        self.settings.sync()

    def _toggle_password_visibility(self, _checked: bool = False):
        self._password_visible = not self._password_visible
        self.login_password.setEchoMode(QLineEdit.EchoMode.Normal if self._password_visible
                                        else QLineEdit.EchoMode.Password)
        self.password_toggle.setText("Hide" if self._password_visible else "Show")

    def _set_status(self, text: str = "", error: bool = True):
        if not text:
            self.status_label.clear()
            self.status_label.hide()
            return
        self.status_label.setText(text)
        if not error:
            self.status_label.setStyleSheet(
                f"color:{T.SUCCESS}; background:#F1FBF5; border:1px solid #CFEFDC;"
                f"border-radius:{self.metrics.px(8)}px; padding:{self.metrics.px(8)}px {self.metrics.px(10)}px;"
            )
        self.status_label.show()

    def _handle_login(self, _checked: bool = False):
        identifier = self.login_identifier.text().strip()
        password = self.login_password.text()
        self._set_status()
        if not identifier or not password:
            self._set_status("Please enter your username/email and password.")
            (self.login_identifier if not identifier else self.login_password).setFocus()
            return

        self.login_btn.setEnabled(False)
        self.login_btn.setText("Signing in…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            result = self.service.authenticate(identifier, password)
        except Exception as exc:
            logger.exception("Login service failed", extra={"event_code":"AUTH_UI_LOGIN_EXCEPTION", "status":"FAILED"})
            self._set_status(f"Unable to sign in: {exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.login_btn.setEnabled(True)
            self.login_btn.setText("Sign In")

        if not result.success or result.user is None:
            self.login_password.clear()
            self.login_password.setFocus()
            self._set_status(result.message or "Login failed.")
            return

        user = result.user
        if user.must_change_password:
            dialog = PasswordChangeDialog(self.service, user, password, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                self._set_status("You must change the temporary password before entering the application.")
                return
            refreshed = self.service.get_user(user.user_id)
            if refreshed is None:
                self._set_status("Unable to reload the updated user account.")
                return
            user = refreshed

        self._persist_identifier_preference(identifier)
        self.logged_in_user = user
        logger.info("Login dialog accepted", extra={
            "event_code":"AUTH_UI_LOGIN_ACCEPTED", "user_id":user.user_id,
            "status":"SUCCESS", "details":{"username":user.username, "role":user.role.value},
        })
        self._set_status("Access granted.", error=False)
        self.login_btn.setText("Access granted")
        self.login_btn.setEnabled(False)
        QTimer.singleShot(180, self.accept)

    def _google_signin_placeholder(self, _checked: bool = False):
        """UI placeholder; real Google OAuth will be added in the auth phase."""
        show_notice(
            self,
            "Google sign-in",
            "Google sign-in is reserved in the new UI and will be connected to the "
            "approved Google authentication flow in a later migration step.",
            tone="info",
        )

    def _open_forgot_password_dialog(self, _checked: bool = False):
        show_notice(
            self,
            "Password reset",
            "Password resets are managed by an Administrator. Ask an Administrator "
            "to reset your password from User Management.",
            tone="info",
        )
