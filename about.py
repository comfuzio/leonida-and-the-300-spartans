"""About box: who made Leonida, links, version, and the update check."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

import ui
from version import APP_NAME, AUTHOR, AUTHOR_GITHUB, AUTHOR_URL, LICENSE, REPO_URL, __version__


def _link(url: str, text: str | None = None) -> str:
    return f'<a style="color:{ui.ACCENT}; text-decoration:none" href="{url}">{text or url.split("://", 1)[-1]}</a>'


class AboutDialog(QDialog):
    def __init__(self, parent, auto_check: bool, install_kind: str, beta: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(10)

        title = QLabel(f"{APP_NAME}  <span style='color:{ui.MUTED}; font-size:11pt'>v{__version__}</span>")
        title.setObjectName("appTitle")
        lay.addWidget(title)
        tagline = QLabel("Leonida and the 300 Spartans - an AI autopilot for open-world driving games.")
        tagline.setObjectName("hint")
        tagline.setWordWrap(True)
        lay.addWidget(tagline)

        made = QLabel(f"Made by <b>{AUTHOR}</b><br>{_link(AUTHOR_URL)}  ·  {_link(AUTHOR_GITHUB)}")
        made.setOpenExternalLinks(True)
        made.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        lay.addSpacing(6)
        lay.addWidget(made)

        info = QLabel(f"Source code: {_link(REPO_URL, 'GitHub repository')}  ·  {LICENSE} License<br>"
                      "Independent fan project, not affiliated with Rockstar Games, Take-Two, Sony, "
                      "Microsoft or the AI providers.<br>"
                      f"GTA VI place data: {_link('https://map.gtadb.org', 'gtadb.org')} and contributors, CC BY 4.0.")
        info.setObjectName("hint")
        info.setWordWrap(True)
        info.setOpenExternalLinks(True)
        lay.addWidget(info)

        lay.addSpacing(8)
        self.status = QLabel("Install: " + {"git": "git clone (updates with git)",
                                            "frozen": "packaged app (Leonida.exe)"}.get(install_kind,
                                                                                        "downloaded source copy"))
        self.status.setObjectName("hint")
        self.status.setWordWrap(True)
        self.status.setOpenExternalLinks(True)
        lay.addWidget(self.status)
        self.auto = QCheckBox("Check for updates when Leonida starts (once a day)")
        self.auto.setChecked(auto_check)
        lay.addWidget(self.auto)
        self.beta = QCheckBox("Include test builds (pre-releases)")
        self.beta.setChecked(beta)
        self.beta.setToolTip("Also offer test versions such as 0.6.2-beta.1, published to try new features "
                             "before everyone gets them. They may have bugs. Untick it to go back to "
                             "normal releases: you stay on the test build until a newer release comes out.")
        lay.addWidget(self.beta)

        row = QHBoxLayout()
        self.check_btn = QPushButton("Check for updates")
        self.check_btn.setMinimumHeight(36)
        close = QPushButton("Close")
        close.setMinimumHeight(36)
        close.clicked.connect(self.accept)
        row.addWidget(self.check_btn)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)

    def set_status(self, text: str, color: str = ui.MUTED) -> None:
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {color};")
