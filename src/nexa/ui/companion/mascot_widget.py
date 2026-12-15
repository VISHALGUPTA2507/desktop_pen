"""Vector QPainter renderer for NEXA's Friendly Futuristic Robot mascot."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from nexa.ui.companion.state_machine import CompanionState, MascotStateMachine

_ACCENT_BY_STATE: dict[CompanionState, tuple[QColor, QColor]] = {
    CompanionState.IDLE: (QColor("#38bdf8"), QColor("#0284c7")),
    CompanionState.LISTENING: (QColor("#2dd4bf"), QColor("#0ea5e9")),
    CompanionState.THINKING: (QColor("#fbbf24"), QColor("#0ea5e9")),
    CompanionState.SPEAKING: (QColor("#22d3ee"), QColor("#38bdf8")),
    CompanionState.HAPPY: (QColor("#34d399"), QColor("#38bdf8")),
    CompanionState.SLEEPING: (QColor("#64748b"), QColor("#475569")),
    CompanionState.ERROR: (QColor("#f87171"), QColor("#dc2626")),
}


class MascotWidget(QWidget):
    """Lightweight procedural vector robot mascot rendered with QPainter."""

    def __init__(
        self,
        state_machine: MascotStateMachine,
        size: int = 96,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._machine = state_machine
        self._character_size = size
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._machine.frame_updated.connect(self.update)

    @property
    def state_machine(self) -> MascotStateMachine:
        """Return the associated MascotStateMachine."""
        return self._machine

    def set_character_size(self, size: int) -> None:
        """Resize the mascot canvas cleanly."""
        self._character_size = size
        self.setFixedSize(size, size)
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        """Paint the Friendly Futuristic Robot for the current state and frame."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        scale = min(w, h) / 100.0
        bob = self._machine.bob_offset * scale
        hover_boost = self._machine.hover_level

        primary, secondary = _ACCENT_BY_STATE[self._machine.state]
        if hover_boost > 0.01 and self._machine.state == CompanionState.IDLE:
            primary = primary.lighter(int(100 + 18 * hover_boost))

        painter.save()
        painter.translate(w / 2.0, h / 2.0 + bob)
        painter.scale(scale, scale)

        self._draw_shadow(painter, bob / max(scale, 0.1))
        self._draw_antenna(painter, primary, hover_boost)
        self._draw_body(painter, primary, secondary, hover_boost)
        self._draw_visor(painter, primary, hover_boost)
        self._draw_expression(painter, primary)

        painter.restore()

    def _draw_shadow(self, painter: QPainter, bob_units: float) -> None:
        shadow_width = max(24.0, 42.0 - bob_units * 1.1)
        shadow = QRadialGradient(QPointF(0.0, 39.0), shadow_width * 0.65)
        shadow.setColorAt(0.0, QColor(2, 6, 23, 120))
        shadow.setColorAt(1.0, QColor(2, 6, 23, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(shadow)
        painter.drawEllipse(QRectF(-shadow_width / 2.0, 34.0, shadow_width, 10.0))

    def _draw_antenna(self, painter: QPainter, accent: QColor, hover_boost: float) -> None:
        stem_pen = QPen(QColor("#64748b"), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(stem_pen)
        painter.drawLine(QPointF(0.0, -30.0), QPointF(0.0, -39.0))

        pulse = 0.5 + 0.5 * math.sin(self._machine.phase * 2.5)
        glow_alpha = int(75 + 85 * (pulse if self._machine.animations_enabled else 0.5))
        glow_alpha = min(220, glow_alpha + int(40 * hover_boost))
        glow = QColor(accent)
        glow.setAlpha(glow_alpha)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(QPointF(0.0, -41.5), 6.2, 6.2)

        painter.setBrush(accent)
        painter.drawEllipse(QPointF(0.0, -41.5), 3.3, 3.3)

    def _draw_body(
        self,
        painter: QPainter,
        primary: QColor,
        secondary: QColor,
        hover_boost: float,
    ) -> None:
        # Side ear pods
        pod_color = QColor("#1e293b")
        painter.setPen(QPen(QColor("#475569"), 1.6))
        painter.setBrush(pod_color)
        painter.drawRoundedRect(QRectF(-38.0, -9.0, 8.0, 18.0), 4.0, 4.0)
        painter.drawRoundedRect(QRectF(30.0, -9.0, 8.0, 18.0), 4.0, 4.0)

        # Outer halo rim on hover or active states
        if hover_boost > 0.05 or self._machine.state in (
            CompanionState.LISTENING,
            CompanionState.SPEAKING,
            CompanionState.THINKING,
            CompanionState.HAPPY,
            CompanionState.ERROR,
        ):
            halo = QColor(primary)
            halo.setAlpha(int(45 + 65 * hover_boost))
            painter.setPen(QPen(halo, 3.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(-33.5, -31.5, 67.0, 59.0), 23.0, 23.0)

        # Main rounded head/body capsule
        body_grad = QLinearGradient(QPointF(0.0, -30.0), QPointF(0.0, 28.0))
        body_grad.setColorAt(0.0, QColor("#1e293b"))
        body_grad.setColorAt(1.0, QColor("#0f172a"))
        border = QColor(secondary)
        border.setAlpha(190)
        painter.setPen(QPen(border, 2.0))
        painter.setBrush(body_grad)
        painter.drawRoundedRect(QRectF(-31.0, -29.0, 62.0, 54.0), 21.0, 21.0)

        # Subtle base chest core accent
        core = QColor(primary)
        core.setAlpha(180)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(core)
        painter.drawRoundedRect(QRectF(-8.0, 18.5, 16.0, 3.2), 1.6, 1.6)

    def _draw_visor(self, painter: QPainter, accent: QColor, hover_boost: float) -> None:
        visor_grad = QLinearGradient(QPointF(0.0, -18.0), QPointF(0.0, 12.0))
        visor_grad.setColorAt(0.0, QColor("#020617"))
        visor_grad.setColorAt(1.0, QColor("#0f172a"))
        rim = QColor(accent)
        rim.setAlpha(int(120 + 70 * hover_boost))
        painter.setPen(QPen(rim, 1.4))
        painter.setBrush(visor_grad)
        painter.drawRoundedRect(QRectF(-23.0, -17.0, 46.0, 28.0), 12.0, 12.0)

    def _draw_expression(self, painter: QPainter, accent: QColor) -> None:
        state = self._machine.state
        if state == CompanionState.LISTENING:
            self._draw_listening_visor(painter, accent)
            return
        if state == CompanionState.HAPPY:
            self._draw_happy_eyes(painter, accent)
            return
        if state == CompanionState.SLEEPING:
            self._draw_sleeping_eyes(painter, accent)
            return
        if state == CompanionState.THINKING:
            self._draw_thinking_visor(painter, accent)
            return
        if state == CompanionState.SPEAKING:
            self._draw_speaking_visor(painter, accent)
            return
        if state == CompanionState.ERROR:
            self._draw_error_eyes(painter, accent)
            return
        self._draw_idle_eyes(painter, accent)

    def _draw_idle_eyes(self, painter: QPainter, accent: QColor) -> None:
        blink = self._machine.blink_amount
        eye_h = max(1.8, 10.0 * (1.0 - blink * 0.85))
        if self._machine.is_hovered:
            eye_h = max(eye_h, 11.2 * (1.0 - blink * 0.85))
        y = -5.0 - eye_h / 2.0

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawRoundedRect(QRectF(-13.5, y, 7.2, eye_h), 3.6, 3.6)
        painter.drawRoundedRect(QRectF(6.3, y, 7.2, eye_h), 3.6, 3.6)

        # Gentle tiny smile arc
        smile_pen = QPen(accent, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(smile_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        path.moveTo(-4.5, 4.5)
        path.quadTo(0.0, 7.5, 4.5, 4.5)
        painter.drawPath(path)

    def _draw_listening_visor(self, painter: QPainter, accent: QColor) -> None:
        # Wide attentive eyes + pulsing audio ring dots
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawRoundedRect(QRectF(-14.0, -9.5, 7.6, 10.5), 3.8, 3.8)
        painter.drawRoundedRect(QRectF(6.4, -9.5, 7.6, 10.5), 3.8, 3.8)

        pulse = 0.5 + 0.5 * math.sin(self._machine.phase * 4.0)
        ring_r = 2.6 + (1.4 * pulse if self._machine.animations_enabled else 0.7)
        painter.drawEllipse(QPointF(0.0, 5.2), ring_r, ring_r)

    def _draw_happy_eyes(self, painter: QPainter, accent: QColor) -> None:
        pen = QPen(accent, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        for cx in (-10.0, 10.0):
            arc = QPainterPath()
            arc.moveTo(cx - 4.5, -3.5)
            arc.quadTo(cx, -10.5, cx + 4.5, -3.5)
            painter.drawPath(arc)

        smile = QPainterPath()
        smile.moveTo(-6.0, 3.0)
        smile.quadTo(0.0, 8.2, 6.0, 3.0)
        painter.drawPath(smile)

    def _draw_thinking_visor(self, painter: QPainter, accent: QColor) -> None:
        # Three pulsing dots inside the visor
        painter.setPen(Qt.PenStyle.NoPen)
        for idx, cx in enumerate((-11.0, 0.0, 11.0)):
            wave = 0.5 + 0.5 * math.sin(self._machine.phase * 3.0 - idx * 1.0)
            radius = 2.6 + (1.6 * wave if self._machine.animations_enabled else 0.8)
            dot_color = QColor(accent)
            dot_color.setAlpha(int(130 + 125 * wave))
            painter.setBrush(dot_color)
            painter.drawEllipse(QPointF(cx, -3.0), radius, radius)

    def _draw_speaking_visor(self, painter: QPainter, accent: QColor) -> None:
        blink = self._machine.blink_amount
        eye_h = max(1.8, 8.2 * (1.0 - blink * 0.85))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawRoundedRect(QRectF(-13.5, -8.5 - eye_h / 2.0, 6.8, eye_h), 3.4, 3.4)
        painter.drawRoundedRect(QRectF(6.7, -8.5 - eye_h / 2.0, 6.8, eye_h), 3.4, 3.4)

        # Animated voice/waveform bars for streaming text
        for idx, cx in enumerate((-8.0, -2.7, 2.7, 8.0)):
            amp = 0.5 + 0.5 * math.sin(self._machine.phase * 4.5 + idx * 1.1)
            bar_h = 2.5 + (6.0 * amp if self._machine.animations_enabled else 3.5)
            painter.drawRoundedRect(QRectF(cx - 1.5, 4.5 - bar_h / 2.0, 3.0, bar_h), 1.5, 1.5)

    def _draw_sleeping_eyes(self, painter: QPainter, accent: QColor) -> None:
        pen = QPen(accent, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for cx in (-10.0, 10.0):
            arc = QPainterPath()
            arc.moveTo(cx - 4.5, -3.5)
            arc.quadTo(cx, -0.5, cx + 4.5, -3.5)
            painter.drawPath(arc)

        # Tiny 'z' indicator inside top-right visor
        z_color = QColor("#94a3b8")
        z_pen = QPen(z_color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(z_pen)
        z_path = QPainterPath()
        z_path.moveTo(13.0, -12.5)
        z_path.lineTo(18.0, -12.5)
        z_path.lineTo(13.0, -7.5)
        z_path.lineTo(18.0, -7.5)
        painter.drawPath(z_path)

    def _draw_error_eyes(self, painter: QPainter, accent: QColor) -> None:
        pen = QPen(accent, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        # Sympathetic 'X' / alert eyes
        for cx in (-10.0, 10.0):
            painter.drawLine(QPointF(cx - 3.5, -8.0), QPointF(cx + 3.5, -1.0))
            painter.drawLine(QPointF(cx + 3.5, -8.0), QPointF(cx - 3.5, -1.0))

        # Flat concerned mouth
        painter.drawLine(QPointF(-5.5, 5.0), QPointF(5.5, 5.0))
