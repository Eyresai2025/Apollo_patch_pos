# login_window.py
import os
import sys
from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import (  # type: ignore
    QApplication, QDialog, QWidget, QHBoxLayout, QVBoxLayout, QLabel, QLineEdit,
    QPushButton, QTabWidget, QFrame, QSizePolicy, QMessageBox,
    QFormLayout, QSpacerItem, QDialogButtonBox
)
from PyQt5.QtGui import QIcon, QPixmap, QMovie  # type: ignore
from PyQt5.QtCore import Qt, QUrl, QTimer  # type: ignore

# ---- Optional multimedia (for MP4) ----
try:
    from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent, QMediaPlaylist  # type: ignore
    from PyQt5.QtMultimediaWidgets import QVideoWidget  # type: ignore
    MULTIMEDIA_AVAILABLE = True
except ImportError:
    MULTIMEDIA_AVAILABLE = False

from src.UI.phase2a_ui import (
    bind_width,
    FitPixmapLabel,
)

from src.UI.responsive_ui import scroll_container

from src.UI.phase2g_ui import (
    fit_dialog,
    dialog_layout,
    configure_form,
)

from src.COMMON.security import SecurityService, UserPrincipal, get_security_service
from src.COMMON.structured_logging import get_logger

logger = get_logger(__name__, component="AUTH_UI")


def _app_base_dir() -> Path:
    """
    Locate the base directory for bundled resources.
    - PyInstaller onefile: sys._MEIPASS
    - PyInstaller onedir: folder containing exe
    - Normal run: folder containing this file (login_window.py)
    """
    if getattr(sys, "frozen", False):
        if hasattr(sys, "_MEIPASS"):
            return Path(sys._MEIPASS)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


class ClickableLabel(QLabel):
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.linkActivated.emit("clicked")
        super().mousePressEvent(event)


class AnimatedLabel(QLabel):
    """Label that auto-scales a QMovie while keeping aspect ratio."""
    def __init__(self, movie: QMovie, parent=None):
        super().__init__(parent)
        self.movie = movie
        self.setMovie(self.movie)
        self.setAlignment(Qt.AlignCenter)

    def resizeEvent(self, event):
        if self.movie:
            frame_size = self.movie.currentPixmap().size()
            if frame_size.isValid():
                scaled = frame_size.scaled(
                    self.size(),
                    Qt.KeepAspectRatio
                )
                self.movie.setScaledSize(scaled)
        super().resizeEvent(event)


class PasswordChangeDialog(QDialog):
    """Force a user to replace a temporary password before entering Apollo."""

    def __init__(
        self,
        service: SecurityService,
        user: UserPrincipal,
        current_password: str,
        parent=None,
    ):
        super().__init__(parent)
        self.service = service
        self.user = user
        self.current_password = current_password
        self.setWindowTitle("Change Temporary Password")
        self.setModal(True)
        fit_dialog(self, 520, 380)
        self.setStyleSheet("""
            QDialog { background:#0F172A; }
            QLabel { color:#E5E7EB; font:12px 'Segoe UI'; }
            QLineEdit {
                background:#020617; color:#F8FAFC; border:1px solid #334155;
                border-radius:7px; padding:9px; min-height:22px;
            }
            QLineEdit:focus { border:1px solid #38BDF8; }
            QPushButton {
                background:#2563EB; color:white; border:none; border-radius:7px;
                padding:9px 18px; font:bold 12px 'Segoe UI';
            }
            QPushButton:hover { background:#1D4ED8; }
        """)

        layout = dialog_layout(self)
        title = QLabel("A new password is required before continuing.")
        title.setStyleSheet("font:bold 16px 'Segoe UI'; color:#F8FAFC;")
        title.setWordWrap(True)
        layout.addWidget(title)

        rule = QLabel(
            f"Use at least {service.config.password_min_length} characters "
            "with at least one letter and one number."
        )
        rule.setWordWrap(True)
        rule.setStyleSheet("color:#94A3B8;")
        layout.addWidget(rule)

        form = QFormLayout()
        configure_form(form)
        self.new_password = QLineEdit()
        self.new_password.setEchoMode(QLineEdit.Password)
        self.confirm_password = QLineEdit()
        self.confirm_password.setEchoMode(QLineEdit.Password)
        form.addRow("New password", self.new_password)
        form.addRow("Confirm password", self.confirm_password)
        layout.addLayout(form)

        self.save_button = QPushButton("Change Password")
        self.save_button.clicked.connect(self._save)
        layout.addWidget(self.save_button, alignment=Qt.AlignRight)

    def _save(self, _checked=False):
        new_password = self.new_password.text()
        confirm = self.confirm_password.text()
        if new_password != confirm:
            QMessageBox.warning(self, "Password", "The passwords do not match.")
            return

        ok, message = self.service.change_password(
            self.user,
            self.current_password,
            new_password,
        )
        if not ok:
            QMessageBox.warning(self, "Password", message)
            return

        QMessageBox.information(self, "Password", message)
        self.accept()


class LoginWindow(QDialog):
    """Original Apollo login design backed by the secure RBAC service."""

    def __init__(
        self,
        media_path: Optional[str] = None,
        service: Optional[SecurityService] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.service = service or get_security_service()
        self.logged_in_user: Optional[UserPrincipal] = None
        self.setModal(True)

        base_dir = _app_base_dir()
        self.media_path = media_path or str(base_dir / "media")

        self.setWindowTitle("Apollo Tyres • Login")
        self.setWindowIcon(QIcon(os.path.join(self.media_path, "img", "Apollo.ico")))

        flags = (
            Qt.Window
            | Qt.WindowTitleHint
            | Qt.WindowSystemMenuHint
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowMaximizeButtonHint
            | Qt.WindowCloseButtonHint
        )
        self.setWindowFlags(flags)

        screen = (
            self.screen() or QApplication.primaryScreen()
        ).availableGeometry()
        self.screen_w = screen.width()
        self.screen_h = screen.height()
        self.ui_scale = max(
            0.9,
            min(
                1.25,
                self.screen_w / 1920.0,
                self.screen_h / 1080.0
            )
        )

        self.resize(int(self.screen_w * 0.98), int(self.screen_h * 0.94))
        self.setMinimumSize(
            min(320, self.screen_w),
            min(240, self.screen_h)
        )

        # Open maximized, but keep the inner login panel centered and controlled
        QTimer.singleShot(0, self.showMaximized)

        self.setStyleSheet("""
            QDialog {
                background-color: #050B1E;
            }
        """)

        # Keep references so GC doesn't kill media
        self.player = None
        self.playlist = None
        self.video_widget = None
        self.movie = None

        self._build_ui()
        QTimer.singleShot(0, self.login_identifier.setFocus)

    def s(self, value):
        return max(1, int(value * self.ui_scale))

    def _build_ui(self):

        from pathlib import Path

        from PyQt5.QtCore import Qt, QRectF, QSize, QPointF

        from PyQt5.QtGui import (
            QColor, QPainter, QPainterPath, QPen,
            QPixmap, QMovie, QIcon, QLinearGradient
        )

        from PyQt5.QtWidgets import (
            QWidget, QFrame, QLabel, QLineEdit,
            QPushButton, QVBoxLayout, QHBoxLayout,
            QSizePolicy, QScrollArea
        )

        from src.UI.phase2a_ui import bind_width

        assets = Path(self.media_path) / "img"

        # Adjust only this value if the GIF contains
        # text above the tyre.
        GIF_CROP_TOP = 0.50

        # ==================================================
        # Custom gradient background
        # ==================================================

        class LoginBackground(QWidget):

            def paintEvent(self, event):

                painter = QPainter(self)

                painter.setRenderHint(
                    QPainter.Antialiasing
                )

                w = self.width()
                h = self.height()

                gradient = QLinearGradient(
                    0, 0, w, h
                )

                gradient.setColorAt(
                    0, QColor("#F7F8FF")
                )

                gradient.setColorAt(
                    0.6, QColor("#EEEAFB")
                )

                gradient.setColorAt(
                    1, QColor("#E6D7FA")
                )

                painter.fillRect(
                    self.rect(), gradient
                )

                for offset, color in (
                    (0, "#E1D2FA"),
                    (65, "#D0B4F3"),
                    (130, "#B984DF"),
                ):

                    wave = QPainterPath()

                    wave.moveTo(
                        0, h * 0.85 + offset
                    )

                    wave.cubicTo(
                        w * 0.35, h * 0.65 + offset,
                        w * 0.65, h * 1.10,
                        w, h * 0.66 + offset
                    )

                    wave.lineTo(w, h)
                    wave.lineTo(0, h)
                    wave.closeSubpath()

                    painter.fillPath(
                        wave, QColor(color)
                    )

                painter.end()

        # ==================================================
        # Animated tyre display
        # ==================================================

        class AnimatedTyre(QWidget):

            def __init__(self, gif_path, parent=None):

                super().__init__(parent)

                self.setMinimumHeight(210)

                self.setSizePolicy(
                    QSizePolicy.Ignored,
                    QSizePolicy.Expanding
                )

                self.movie = QMovie(str(gif_path))
                self.movie.setParent(self)

                self.movie.setCacheMode(
                    QMovie.CacheNone
                )

                self.movie.frameChanged.connect(
                    lambda _: self.update()
                )

            def sizeHint(self):
                return QSize(480, 280)

            def set_playing(self, enabled):

                if not self.movie.isValid():
                    return

                if enabled:

                    if self.movie.state() == QMovie.Paused:
                        self.movie.setPaused(False)

                    elif self.movie.state() != QMovie.Running:
                        self.movie.start()

                elif self.movie.state() == QMovie.Running:

                    self.movie.setPaused(True)

            def paintEvent(self, event):

                painter = QPainter(self)

                painter.setRenderHint(
                    QPainter.Antialiasing
                )

                painter.setRenderHint(
                    QPainter.SmoothPixmapTransform
                )

                w = self.width()
                h = self.height()

                if w <= 0 or h <= 0:
                    return

                target = QRectF(0, 0, w, h)

                clip = QPainterPath()
                clip.addRoundedRect(target, 16, 16)

                painter.setClipPath(clip)

                painter.fillRect(
                    target, QColor("#35165C")
                )

                pix = self.movie.currentPixmap()

                if pix.isNull():

                    painter.setPen(QColor("#E9DDF8"))

                    painter.drawText(
                        self.rect(),
                        Qt.AlignCenter,
                        "Apollo Tyre Inspection"
                    )

                    return

                # Crop the original branding text.
                # The GIF file itself is not modified.

                sw = float(pix.width())
                sh = float(pix.height())

                crop_y = sh * GIF_CROP_TOP

                source = QRectF(
                    0,
                    crop_y,
                    sw,
                    max(1, sh - crop_y)
                )

                # Preserve aspect ratio without stretching.

                target_ratio = w / h

                source_ratio = (
                    source.width() / source.height()
                )

                if source_ratio > target_ratio:

                    new_width = (
                        source.height() * target_ratio
                    )

                    source.setX(
                        (sw - new_width) / 2
                    )

                    source.setWidth(new_width)

                else:

                    new_height = (
                        source.width() / target_ratio
                    )

                    source.setHeight(new_height)

                painter.drawPixmap(
                    target,
                    pix,
                    source
                )

                # Blend the GIF into the purple panel.

                fade = QLinearGradient(
                    0, 0, 0, min(85, h / 3)
                )

                fade.setColorAt(
                    0, QColor("#40206D")
                )

                fade.setColorAt(
                    1, QColor(64, 32, 109, 0)
                )

                painter.fillRect(
                    QRectF(
                        0, 0, w, min(85, h / 3)
                    ),
                    fade
                )

                painter.end()

        # ==================================================
        # Input field icons
        # ==================================================

        def make_icon(kind):

            pix = QPixmap(24, 24)
            pix.fill(Qt.transparent)

            painter = QPainter(pix)

            painter.setRenderHint(
                QPainter.Antialiasing
            )

            pen = QPen(QColor("#79738D"), 1.7)

            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)

            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)

            if kind == "user":

                painter.drawEllipse(
                    QRectF(8, 3, 8, 8)
                )

                painter.drawRoundedRect(
                    QRectF(4, 14, 16, 7),
                    3, 3
                )

            elif kind == "lock":

                painter.drawRoundedRect(
                    QRectF(5, 10, 14, 11),
                    2, 2
                )

                painter.drawArc(
                    QRectF(8, 2, 8, 15),
                    0, 180 * 16
                )

                painter.drawPoint(
                    QPointF(12, 15)
                )

            elif kind in ("eye", "eye_off"):

                eye = QPainterPath()

                eye.moveTo(2, 12)

                eye.quadTo(12, 1, 22, 12)
                eye.quadTo(12, 23, 2, 12)

                painter.drawPath(eye)

                painter.drawEllipse(
                    QRectF(9, 9, 6, 6)
                )

                if kind == "eye_off":

                    painter.drawLine(
                        QPointF(3, 3),
                        QPointF(21, 21)
                    )

            painter.end()

            return QIcon(pix)

        # ==================================================
        # Application style
        # ==================================================

        self.setObjectName("ApolloFinalLogin")

        self.setWindowIcon(
            QIcon(str(assets / "Apollo.ico"))
        )

        self.setStyleSheet("""
            QDialog#ApolloFinalLogin {
                background: #F4F1FC;
            }

            QScrollArea#LoginScroll {
                border: none;
                background: transparent;
            }

            QFrame#LoginCard {
                background: white;
                border: 1px solid #D9D5E6;
                border-radius: 22px;
            }

            QFrame#BrandPanel {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:1,
                    stop:0 #35144F,
                    stop:0.6 #532580,
                    stop:1 #40206D
                );
                border: none;
                border-radius: 18px;
            }

            QLabel {
                background: transparent;
                border: none;
                color: #344054;
                font: 14px 'Segoe UI';
            }

            QLineEdit {
                background: #F8F8FC;
                color: #172033;
                border: 1px solid #CCC8DB;
                border-radius: 10px;
                padding: 9px 12px;
                font: 15px 'Segoe UI';
            }

            QLineEdit:focus {
                background: white;
                border: 2px solid #8950B7;
            }

            QPushButton#SignIn {
                background: #681A90;
                color: white;
                border: none;
                border-radius: 10px;
                font: 700 16px 'Segoe UI';
            }

            QPushButton#SignIn:hover {
                background: #8032AB;
            }

            QPushButton#SignIn:pressed {
                background: #50136F;
            }

            QPushButton#SignIn:disabled {
                background: #B6A3CB;
            }

            QPushButton#Forgot {
                background: transparent;
                border: none;
                color: #681A90;
                font: 600 13px 'Segoe UI';
                padding: 4px;
            }

            QPushButton#Forgot:hover {
                text-decoration: underline;
            }

            QScrollBar:vertical {
                background: #F0EBF8;
                width: 10px;
            }

            QScrollBar::handle:vertical {
                background: #C7B2DC;
                border-radius: 5px;
                min-height: 25px;
            }

            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0px;
            }
        """)

        # ==================================================
        # Responsive page container
        # ==================================================

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()

        scroll.setObjectName("LoginScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        scroll.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Ignored
        )

        background = LoginBackground()

        scroll.setWidget(background)
        root.addWidget(scroll)

        background_layout = QVBoxLayout(background)

        background_layout.setContentsMargins(
            24, 24, 24, 24
        )

        background_layout.addStretch(1)

        center = QHBoxLayout()
        center.addStretch(1)

        card = QFrame()
        card.setObjectName("LoginCard")

        card_layout = QHBoxLayout(card)
        card_layout.setContentsMargins(4, 4, 4, 4)
        card_layout.setSpacing(0)

        center.addWidget(card)

        center.addStretch(1)

        background_layout.addLayout(center)
        background_layout.addStretch(1)

        # ==================================================
        # Left branding panel
        # ==================================================

        brand = QFrame()
        brand.setObjectName("BrandPanel")

        brand_layout = QVBoxLayout(brand)
        brand_layout.setContentsMargins(0, 0, 0, 0)
        brand_layout.setSpacing(0)

        brand_content = QWidget()

        bc = QVBoxLayout(brand_content)

        bc.setContentsMargins(
            30, 30, 30, 15
        )

        bc.setSpacing(12)

        logo_row = QHBoxLayout()
        logo_row.setSpacing(12)

        apollo_logo = QLabel()
        eyres_logo = QLabel()

        for label in (apollo_logo, eyres_logo):

            label.setAlignment(Qt.AlignCenter)

            label.setMinimumWidth(0)
            label.setFixedHeight(60)

            label.setSizePolicy(
                QSizePolicy.Ignored,
                QSizePolicy.Fixed
            )

        apollo_pixmap = QPixmap(
            str(assets / "Apollo_white-removebg-preview.png")
        )

        eyres_pixmap = QPixmap(
            str(assets / "eyres_white_transparent.png")
        )

        logo_row.addWidget(apollo_logo, 1)

        separator = QFrame()
        separator.setFixedSize(1, 38)

        separator.setStyleSheet(
            "background:#BA9BD7;"
        )

        logo_row.addWidget(separator)

        logo_row.addWidget(eyres_logo, 1)

        bc.addLayout(logo_row)

        bc.addSpacing(18)

        brand_title = QLabel("EyRes QC+")

        brand_title.setWordWrap(True)

        brand_title.setStyleSheet(
            "color:white;"
            "font:800 40px 'Segoe UI';"
        )

        bc.addWidget(brand_title)

        brand_subtitle = QLabel(
            "INTELLIGENT TYRE INSPECTION"
        )

        brand_subtitle.setWordWrap(True)

        brand_subtitle.setStyleSheet(
            "color:#E8D9F5;"
            "font:600 12px 'Segoe UI';"
            "letter-spacing:2px;"
        )

        bc.addWidget(brand_subtitle)

        bc.addSpacing(12)

        features = [
            ("login_ai_inspection.png", "AI-powered visual inspection"),
            ("login_quality_management.png", "Integrated quality management"),
            ("login_industrial_workspace.png", "Industrial inspection workspace"),
        ]

        for symbol, description in features:

            row = QHBoxLayout()
            row.setSpacing(12)

            icon_box = QLabel()

            icon_pixmap = QPixmap(str(assets / symbol))

            icon_box.setPixmap(
                icon_pixmap.scaled(
                    24, 24,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
            )

            icon_box.setFixedSize(38, 38)
            icon_box.setAlignment(Qt.AlignCenter)

            icon_box.setStyleSheet(
                "background:rgba(255,255,255,30);"
                "color:white;"
                "border-radius:9px;"
                "font:700 12px 'Segoe UI';"
            )

            text = QLabel(description)

            text.setWordWrap(True)

            text.setStyleSheet(
                "color:#F5EDFF;"
                "font:14px 'Segoe UI';"
            )

            row.addWidget(icon_box)
            row.addWidget(text, 1)

            bc.addLayout(row)

        brand_layout.addWidget(brand_content)

        # ==================================================
        # Load the existing GIF
        # ==================================================

        gif_path = assets / "login_ai.gif"

        if not gif_path.is_file():

            gif_path = (
                Path(__file__).resolve().parents[2]
                / "img"
                / "login_ai.gif"
            )

        tyre = AnimatedTyre(gif_path)

        self.movie = tyre.movie

        brand_layout.addWidget(tyre, 1)

        card_layout.addWidget(brand)

        # ==================================================
        # Right authentication panel
        # ==================================================

        form_panel = QWidget()

        form_layout = QVBoxLayout(form_panel)

        form_layout.setContentsMargins(
            46, 38, 46, 38
        )

        form_layout.setSpacing(12)

        form_layout.addStretch(1)

        title = QLabel("Welcome back")
        title.setWordWrap(True)

        title.setStyleSheet(
            "color:#171331;"
            "font:800 36px 'Segoe UI';"
        )

        form_layout.addWidget(title)

        subtitle = QLabel(
            "Sign in to your Apollo workspace."
        )

        subtitle.setWordWrap(True)

        subtitle.setStyleSheet(
            "color:#77758C;"
            "font:15px 'Segoe UI';"
        )

        form_layout.addWidget(subtitle)

        form_layout.addSpacing(20)

        # Username

        user_label = QLabel("Username or email")

        user_label.setStyleSheet(
            "color:#201B35;"
            "font:600 14px 'Segoe UI';"
        )

        form_layout.addWidget(user_label)

        self.login_identifier = QLineEdit()

        self.login_identifier.setPlaceholderText(
            "Enter username or email"
        )

        self.login_identifier.setMinimumHeight(50)

        self.login_identifier.addAction(
            make_icon("user"),
            QLineEdit.LeadingPosition
        )

        form_layout.addWidget(
            self.login_identifier
        )

        form_layout.addSpacing(8)

        # Password

        password_label = QLabel("Password")

        password_label.setStyleSheet(
            "color:#201B35;"
            "font:600 14px 'Segoe UI';"
        )

        form_layout.addWidget(password_label)

        self.login_password = QLineEdit()

        self.login_password.setEchoMode(
            QLineEdit.Password
        )

        self.login_password.setPlaceholderText(
            "Enter your password"
        )

        self.login_password.setMinimumHeight(50)

        self.login_password.addAction(
            make_icon("lock"),
            QLineEdit.LeadingPosition
        )

        password_action = (
            self.login_password.addAction(
                make_icon("eye"),
                QLineEdit.TrailingPosition
            )
        )

        password_action.setText("Show password")
        password_action.setToolTip("Show password")
        password_action.setCheckable(True)

        def toggle_password(visible):

            self.login_password.setEchoMode(
                QLineEdit.Normal
                if visible
                else QLineEdit.Password
            )

            password_action.setIcon(
                make_icon(
                    "eye_off" if visible else "eye"
                )
            )

            caption = (
                "Hide password"
                if visible
                else "Show password"
            )

            password_action.setText(caption)
            password_action.setToolTip(caption)

        password_action.toggled.connect(
            toggle_password
        )

        form_layout.addWidget(
            self.login_password
        )

        self.login_identifier.returnPressed.connect(
            lambda: self.login_password.setFocus()
        )

        self.login_password.returnPressed.connect(
            self._handle_login
        )

        # Forgot password

        forgot = QPushButton("Forgot password?")
        forgot.setObjectName("Forgot")

        forgot.setAutoDefault(False)

        forgot.setCursor(Qt.PointingHandCursor)

        forgot.clicked.connect(
            self._open_forgot_password_dialog
        )

        form_layout.addWidget(
            forgot, 0, Qt.AlignRight
        )

        form_layout.addSpacing(12)

        # Sign in

        self.login_btn = QPushButton("Sign In")

        self.login_btn.setObjectName("SignIn")
        self.login_btn.setFixedHeight(52)
        self.login_btn.setAutoDefault(False)

        self.login_btn.setCursor(
            Qt.PointingHandCursor
        )

        self.login_btn.clicked.connect(
            self._handle_login
        )

        form_layout.addWidget(self.login_btn)

        form_layout.addSpacing(10)

        line = QFrame()
        line.setFixedHeight(1)

        line.setStyleSheet(
            "background:#E3DFEC;"
        )

        form_layout.addWidget(line)

        account_note = QLabel(
            "Accounts are managed by your Administrator."
        )

        account_note.setAlignment(Qt.AlignCenter)
        account_note.setWordWrap(True)

        account_note.setStyleSheet(
            "color:#69657D;"
            "font:12px 'Segoe UI';"
        )

        form_layout.addWidget(account_note)

        footer = QLabel(
            "© Eyres.AI Solutions Pvt Ltd & Apollo Tyres"
        )

        footer.setAlignment(Qt.AlignCenter)
        footer.setWordWrap(True)

        footer.setStyleSheet(
            "color:#8A859C;"
            "font:11px 'Segoe UI';"
        )

        form_layout.addWidget(footer)

        form_layout.addStretch(1)

        card_layout.addWidget(form_panel, 1)

        # ==================================================
        # Responsive geometry
        # ==================================================

        def resize_login(width):

            compact = width < 920

            margin = 12 if compact else 24

            background_layout.setContentsMargins(
                margin, margin, margin, margin
            )

            available = max(
                1, width - 2 * margin
            )

            card_width = min(
                540 if compact else 1440,
                available
            )

            card.setFixedWidth(card_width)

            brand.setVisible(not compact)

            tyre.set_playing(not compact)

            if compact:

                card.setMinimumHeight(0)

                form_layout.setContentsMargins(
                    22, 26, 22, 26
                )

            else:

                brand_width = int(
                    card_width * 0.44
                )

                brand.setFixedWidth(brand_width)

                card.setMinimumHeight(650)

                form_layout.setContentsMargins(
                    46, 38, 46, 38
                )

                logo_width = max(
                    90,
                    min(
                        220,
                        (brand_width - 110) // 2
                    )
                )

                for label, pix, fallback in (
                    (
                        apollo_logo,
                        apollo_pixmap,
                        "Apollo Tyres"
                    ),
                    (
                        eyres_logo,
                        eyres_pixmap,
                        "EyRes.AI"
                    ),
                ):

                    if pix.isNull():

                        label.setText(fallback)

                        label.setStyleSheet(
                            "color:white;"
                            "font:700 17px 'Segoe UI';"
                        )

                    else:

                        label.setPixmap(
                            pix.scaled(
                                QSize(logo_width, 60),
                                Qt.KeepAspectRatio,
                                Qt.SmoothTransformation
                            )
                        )

            card.updateGeometry()
            background.updateGeometry()

        self._final_login_scroll = scroll
        self._final_login_card = card

        resize_login(max(1, self.width()))

        bind_width(
            scroll.viewport(),
            resize_login
        )

        self.setTabOrder(
            self.login_identifier,
            self.login_password
        )

        self.setTabOrder(
            self.login_password,
            forgot
        )

        self.setTabOrder(
            forgot,
            self.login_btn
        )

    def _style_line_edit(self, le: QLineEdit):
        le.setMinimumHeight(self.s(44))
        le.setStyleSheet(f"""
            QLineEdit {{
                background-color: #020617;
                border-radius: {self.s(10)}px;
                border: 1px solid #1E293B;
                padding: {self.s(8)}px {self.s(10)}px;
                color: #E5E7EB;
                font: {self.s(13)}px 'Segoe UI';
            }}
            QLineEdit:focus {{
                border: 1px solid #38BDF8;
            }}
        """)

    def _show_message(self, icon, title, text, parent=None):
        if parent is None:
            parent = self

        msg = QMessageBox(parent)
        msg.setWindowTitle(title)
        msg.setText(text)
        msg.setIcon(icon)
        msg.setStyleSheet(f"""
            QMessageBox {{
                background-color: #020617;
            }}
            QLabel {{
                color: #FFFFFF;
                font: {self.s(13)}px 'Segoe UI';
            }}
            QPushButton {{
                background-color: #2563EB;
                color: #FFFFFF;
                padding: {self.s(4)}px {self.s(12)}px;
                border-radius: {self.s(6)}px;
                min-width: {self.s(90)}px;
                min-height: {self.s(30)}px;
            }}
            QPushButton:hover {{
                background-color: #1D4ED8;
            }}
        """)
        msg.exec_()

    def _check_password_rules(self, pwd: str):
        if len(pwd) < 5:
            return False, "Password must be at least 5 characters long."
        if len(pwd) > 10:
            return False, "Password cannot be more than 10 characters."
        return True, ""

    def _handle_login(self, _checked=False):
        identifier = self.login_identifier.text().strip()
        password = self.login_password.text()

        if not identifier or not password:
            self._show_message(
                QMessageBox.Warning,
                "Missing Fields",
                "Please enter username/email and password.",
            )
            return

        self.login_btn.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = self.service.authenticate(identifier, password)
        finally:
            QApplication.restoreOverrideCursor()
            self.login_btn.setEnabled(True)

        if not result.success or result.user is None:
            self.login_password.clear()
            self.login_password.setFocus()
            self._show_message(QMessageBox.Critical, "Login failed", result.message)
            return

        user = result.user
        if user.must_change_password:
            dialog = PasswordChangeDialog(self.service, user, password, self)
            if dialog.exec_() != QDialog.Accepted:
                self._show_message(
                    QMessageBox.Warning,
                    "Password required",
                    "You must change the temporary password before entering the application.",
                )
                return
            refreshed = self.service.get_user(user.user_id)
            if refreshed is None:
                self._show_message(
                    QMessageBox.Critical,
                    "Login",
                    "Unable to reload the updated user account.",
                )
                return
            user = refreshed

        self.logged_in_user = user
        logger.info(
            "Login dialog accepted",
            extra={
                "event_code": "AUTH_UI_LOGIN_ACCEPTED",
                "user_id": user.user_id,
                "status": "SUCCESS",
                "details": {"username": user.username, "role": user.role.value},
            },
        )
        self._show_message(QMessageBox.Information, "Success", "Login successful.")
        self.accept()

    def _handle_signup(self, _checked=False):
        self._show_message(
            QMessageBox.Information,
            "Administrator-managed accounts",
            "For security, self-sign-up is disabled. "
            "Ask an Administrator to create your account from User Management.",
        )

    def _open_forgot_password_dialog(self, _link=None):
        self._show_message(
            QMessageBox.Information,
            "Password reset",
            "Password resets are managed by an Administrator. "
            "Ask an Administrator to reset your password from User Management.",
        )
