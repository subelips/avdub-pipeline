"""Best-effort Telegram progress / error / download-link notifier.

All network failures are swallowed with a warning: a dead chat must never take
down a running GPU kernel.  Tokens come exclusively from the environment.
"""
from __future__ import annotations

import html
import logging
import traceback
from typing import Any, Optional

import requests

from .config import PHASE_LABELS, Settings
from .utils import utcnow_iso

log = logging.getLogger("avdub.telegram")


class TelegramNotifier:
    API = "https://api.telegram.org/bot{token}/{method}"

    def __init__(
        self,
        bot_token: Optional[str],
        chat_id: Optional[str],
        timeout: int = 15,
        enabled: bool = True,
    ) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.timeout = timeout
        self.enabled = enabled and bool(bot_token and chat_id)
        if not self.enabled:
            log.warning("Telegram notifier disabled (missing TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")

    @classmethod
    def from_settings(cls, settings: Settings) -> "TelegramNotifier":
        return cls(settings.telegram_bot_token, settings.telegram_chat_id)

    # ------------------------------------------------------------------ #
    @staticmethod
    def esc(value: Any) -> str:
        return html.escape(str(value), quote=False)

    @staticmethod
    def short_traceback(exc: BaseException, limit: int = 8, max_chars: int = 1200) -> str:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=limit))
        lines = tb.strip().splitlines()
        compact = "\n".join(lines[-limit:])
        return compact[-max_chars:]

    # ------------------------------------------------------------------ #
    def _post(self, method: str, payload: dict) -> bool:
        if not self.enabled:
            return False
        try:
            resp = requests.post(
                self.API.format(token=self.bot_token, method=method),  # type: ignore[arg-type]
                json=payload,
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                log.warning("Telegram %s returned %s: %s", method, resp.status_code, resp.text[:200])
                return False
            return True
        except requests.RequestException as exc:  # pragma: no cover - network
            log.warning("Telegram send failed: %s", exc)
            return False

    def send(self, text: str, parse_mode: str = "HTML", preview: bool = False) -> bool:
        return self._post(
            "sendMessage",
            {
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": parse_mode,
                "disable_web_page_preview": not preview,
            },
        )

    def info(self, message: str) -> bool:
        return self.send(f"ℹ️ <b>AVDub</b>\n{self.esc(message)}")

    # ------------------------------------------------------------------ #
    def phase_started(self, phase: int, job_id: str, detail: str = "") -> bool:
        label = PHASE_LABELS.get(phase, f"Phase {phase}")
        text = (
            f"🚀 <b>Phase {phase} started</b> · <code>{self.esc(job_id)}</code>\n"
            f"{self.esc(label)}\n🕐 {utcnow_iso()}"
        )
        if detail:
            text += f"\n{self.esc(detail)}"
        return self.send(text)

    def phase_completed(self, phase: int, job_id: str, detail: str = "") -> bool:
        label = PHASE_LABELS.get(phase, f"Phase {phase}")
        text = (
            f"✅ <b>Phase {phase} completed</b> · <code>{self.esc(job_id)}</code>\n"
            f"{self.esc(label)}\n🕐 {utcnow_iso()}"
        )
        if detail:
            text += f"\n{self.esc(detail)}"
        return self.send(text)

    def phase_failed(self, phase: int, job_id: str, exc: BaseException, context: str = "") -> bool:
        text = (
            f"🚨 <b>PIPELINE FAILURE</b> · <code>{self.esc(job_id)}</code>\n"
            f"Phase: {self.esc(PHASE_LABELS.get(phase, phase))}\n"
            f"Error: <code>{self.esc(type(exc).__name__)}: {self.esc(exc)}</code>\n"
        )
        if context:
            text += f"Context: {self.esc(context)}\n"
        text += f"\n<pre>{self.esc(self.short_traceback(exc))}</pre>"
        return self.send(text)

    def final_link(self, job_id: str, download_url: str, size_mb: Optional[float] = None) -> bool:
        size = f" ({size_mb:.1f} MB)" if size_mb is not None else ""
        text = (
            f"🎉 <b>DUBBING COMPLETE</b> · <code>{self.esc(job_id)}</code>\n"
            f"📥 <a href=\"{self.esc(download_url)}\">Download final MP4</a>{self.esc(size)}\n"
            f"🕐 {utcnow_iso()}"
        )
        return self.send(text, preview=True)
