"""What the window is made of: colours, the style sheet, the few widgets and the drawn pictures."""
import numpy as np
from PySide6.QtCore import QEvent, QLocale, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QValidator
from PySide6.QtWidgets import (QAbstractButton, QButtonGroup, QCheckBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QSlider, QToolButton,
                               QVBoxLayout, QWidget)
import solids
from scene import Beam, Grip, within

INK, SOFT, LINE, RULE, PALE = "#1a1f26", "#4b5563", "#7b8794", "#d3d9df", "#f1f3f6"
AMBER, DEEP, TINT, BAD, PULL, PROP = "#e08600", "#9a5400", "#fff0d9", "#a3121f", "#c8142a", "#4c97cf"
GRIPS, GROWN = "#a3b0bc", "#f59300"                                  # the two parts of the plastic, as they are in the view
TICKS = 1000

SHEET = f"""
QWidget {{ color: {INK} }}
#window, #top, #foot, Card, #body {{ background: white }}
#stage {{ background: {INK} }}
#top {{ border-bottom: 1px solid {RULE} }}
#foot {{ border-top: 1px solid {RULE} }}
Card {{ border: 1px solid {LINE} }}
QPushButton, QToolButton {{ min-height: 32px; padding: 0 12px; border: 1px solid {LINE}; border-radius: 6px; background: white }}
QPushButton:hover, QToolButton:hover {{ background: {PALE} }}
QPushButton:pressed, QToolButton:pressed {{ background: #e2e7ec }}
QPushButton:disabled, QToolButton:disabled {{ color: #66707c; background: {PALE}; border-color: #a9b2bc }}
QToolButton:checked {{ background: {TINT}; border: 2px solid {DEEP}; padding: 0 11px }}
QPushButton:focus, QToolButton:focus {{ border: 2px solid {INK}; padding: 0 11px }}
#top QToolButton, #plain {{ border-color: transparent }}
#top QToolButton:disabled {{ background: white }}
#top QToolButton:focus, #plain:focus {{ border-color: {INK} }}
#tile {{ padding: 4px 0 }}
#main {{ background: {AMBER}; border-color: {DEEP}; font-weight: 600; padding: 0 20px }}
#main:hover {{ background: #ee9a1c }}
#main:focus {{ border: 2px solid {INK}; padding: 0 19px }}
#main:disabled {{ background: {PALE}; border-color: #a9b2bc }}
QDoubleSpinBox {{ min-height: 30px; padding: 0 8px; border: 1px solid {LINE}; border-radius: 6px; background: white;
    selection-background-color: #ffd590; selection-color: {INK} }}
QDoubleSpinBox:focus {{ border: 2px solid {INK}; padding: 0 7px }}
QDoubleSpinBox:disabled {{ color: #66707c; background: {PALE} }}
QSlider {{ min-height: 32px }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {LINE} }}
QSlider::sub-page:horizontal {{ border-radius: 2px; background: {SOFT} }}
QSlider::handle:horizontal {{ width: 16px; height: 16px; margin: -7px 0; border: 1px solid {INK}; border-radius: 9px; background: {SOFT} }}
QSlider::handle:horizontal:hover {{ background: #6b7683 }}
#material QSlider::groove:horizontal {{ height: 6px; border-radius: 3px }}
#material QSlider::sub-page:horizontal {{ border-radius: 3px; background: {AMBER} }}
#material QSlider::handle:horizontal {{ margin: -6px 0; border-color: {DEEP}; background: {AMBER} }}
#material QSlider::handle:horizontal:hover {{ background: #ee9a1c }}
#material QLabel {{ font-size: 17px; font-weight: 600 }}
#material QDoubleSpinBox {{ font-size: 22px; font-weight: 600; min-height: 38px }}
QSlider::handle:horizontal:focus {{ width: 14px; height: 14px; border: 2px solid {INK} }}
QMenu {{ background: white; border: 1px solid {LINE}; padding: 6px 0 }}
QMenu::item {{ padding: 8px 32px 8px 18px }}
QMenu::item:selected {{ background: {TINT} }}
QMenu::separator {{ height: 1px; background: {RULE}; margin: 6px 0 }}
QToolTip {{ background: white; color: {INK}; border: 1px solid {LINE}; padding: 4px }}
"""


def amount(cm3):
    return f"{cm3:.0f}" if cm3 >= 10 else f"{cm3:.1f}" if cm3 >= 1 else f"{cm3:.2f}"


class Box(QDoubleSpinBox):
    """A typed value with its unit. A comma is a decimal point too, Ctrl+Z is the program's undo and not the field's."""

    def __init__(self, name, unit, lo=-1e4, hi=1e4, step=1.0, decimals=1):
        super().__init__(keyboardTracking=False, buttonSymbols=QDoubleSpinBox.NoButtons, alignment=Qt.AlignRight, decimals=decimals,
                         minimum=lo, maximum=hi, singleStep=step, suffix=f" {unit}" if unit not in ("", "°") else unit)
        self.setLocale(QLocale.c())                                  # elsewhere the point would be taken for a mistake
        for w in (self, self.lineEdit()):
            w.setAccessibleName(name)
        self.setFocusPolicy(Qt.StrongFocus)

    def textFromValue(self, v):
        v = round(v, self.decimals()) + 0.0                          # never -0
        return f"{v:.{self.decimals()}f}".rstrip("0").rstrip(".") if self.decimals() else f"{v:.0f}"

    def valueFromText(self, text):
        return super().valueFromText(text.replace(",", "."))

    def _beyond(self, text):
        """The limit that the typed number is beyond, or None."""
        try:
            v = float(text.replace(self.suffix().strip(), "").replace(",", "."))
        except ValueError:
            return None
        return None if self.minimum() <= v <= self.maximum() else within(v, self.minimum(), self.maximum())

    def validate(self, text, at):
        """A number beyond the limits may be typed, Enter makes it the limit."""
        found = super().validate(text.replace(",", "."), at)
        return found if found[0] != QValidator.Invalid or self._beyond(text) is None else (QValidator.Intermediate, text, at)

    def fixup(self, text):
        v = self._beyond(text)
        return text if v is None else self.textFromValue(v) + self.suffix()

    def event(self, e):
        if e.type() == QEvent.ShortcutOverride and (e.matches(QKeySequence.Undo) or e.matches(QKeySequence.Redo)):
            e.ignore()
            return False
        return super().event(e)

    def wheelEvent(self, e):
        e.ignore()                                                   # it would change by accident while the card is scrolled


class Slider(QSlider):
    """Moves by the steps of the box beside it."""

    def __init__(self, box):
        super().__init__(Qt.Horizontal, minimum=0, maximum=TICKS, pageStep=TICKS // 10)
        self.box = box

    def keyPressEvent(self, e):
        n = {Qt.Key_Left: -1, Qt.Key_Down: -1, Qt.Key_Right: 1, Qt.Key_Up: 1, Qt.Key_PageDown: -10, Qt.Key_PageUp: 10}.get(e.key())
        if n:
            self.box.stepBy(n)
        elif e.key() in (Qt.Key_Home, Qt.Key_End):
            self.box.setValue(self.box.minimum() if e.key() == Qt.Key_Home else self.box.maximum())
        else:
            super().keyPressEvent(e)

    def wheelEvent(self, e):
        e.ignore()


class Number(QWidget):
    """A slider with the value typed beside it. log: the slider goes by ratios, for values that span orders. wide: all in one row, with a box
    of this width."""

    def __init__(self, name, lo, hi, unit, told, step=1.0, decimals=0, log=False, wide=0, spoken=None):
        super().__init__()
        self.log, self.box, self.limits = log, Box(spoken or name, unit, lo, hi, step, decimals), (lo, hi)
        self.bar, text = Slider(self.box), QLabel(name)
        self.bar.setAccessibleName(spoken or name)
        self.box.setFixedWidth(wide or 104)
        text.setBuddy(self.box)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(0)
        grid.setHorizontalSpacing(16)
        grid.setColumnStretch(1 if wide else 0, 1)
        grid.addWidget(text, 0, 0)
        grid.addWidget(self.box, 0, 2 if wide else 1)                # first by the keyboard too: typing is the quickest way
        grid.addWidget(self.bar, *((0, 1) if wide else (1, 0, 1, 2)))
        self.bar.valueChanged.connect(lambda k: self.box.setValue(round(self._value(k / TICKS) / self.box.singleStep()) * self.box.singleStep()))
        self.box.valueChanged.connect(told)

    def span(self, lo, hi, step=None, decimals=None):
        """Other limits. What is shown stays until the next show_value."""
        if (lo, hi) != self.limits:
            self.limits, box = (lo, hi), self.box
            box.blockSignals(True)
            box.setDecimals(box.decimals() if decimals is None else decimals)
            box.setSingleStep(step or box.singleStep())
            box.setRange(lo, hi)
            box.blockSignals(False)

    def _value(self, k):
        lo, hi = self.box.minimum(), self.box.maximum()
        return lo * (hi / lo) ** k if self.log else lo + (hi - lo) * k

    def show_value(self, v):
        lo, hi, box, bar = self.box.minimum(), self.box.maximum(), self.box, self.bar
        k = 0 if hi <= lo else np.log(max(v, lo) / lo) / np.log(hi / lo) if self.log else (v - lo) / (hi - lo)
        for w, x in ((box, v), (bar, round(float(np.clip(k, 0, 1)) * TICKS))):
            if w is bar and bar.isSliderDown() or w is box and abs(box.value() - v) < 0.4 * 10 ** -box.decimals():
                continue                                             # nothing is taken out of the user's hand
            w.blockSignals(True)
            w.setValue(x)
            w.blockSignals(False)
        bar.setAccessibleDescription(box.text())


def stop_at_chosen(buttons):
    """Tab stops once at buttons of which one is down, at that one. Arrows go on to the others."""
    chosen = next((b for b in buttons if b.isChecked()), buttons[0])
    for b in buttons:
        b.setFocusPolicy(Qt.StrongFocus if b is chosen else Qt.ClickFocus)
    if any(b.hasFocus() for b in buttons):
        chosen.setFocus()


class Choice(QWidget):
    """Buttons of which one is down. icons: tiles with a picture over the name."""

    def __init__(self, name, items, told, icons=None, columns=None, size=54):
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        self.group, self.buttons = QButtonGroup(self), {}
        for n, (key, text) in enumerate(items.items()):
            b = QToolButton(checkable=True, text=text, accessibleName=f"{name}: {text}")
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setMinimumWidth(1)
            if icons:
                b.setObjectName("tile")
                b.setIcon(icons[key])
                b.setIconSize(QSize(size, size))
                b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                b.setStyleSheet(f"min-height: {size + 24}px")
            else:
                b.setStyleSheet("padding: 0")
            b.clicked.connect(lambda _=0, key=key: told(key))
            self.group.addButton(b)
            self.buttons[key] = b
            grid.addWidget(b, *divmod(n, columns or len(items)))
        for c in range(columns or len(items)):
            grid.setColumnStretch(c, 1)

    def show_value(self, key):
        self.group.setExclusive(False)
        for k, b in self.buttons.items():
            b.setChecked(k == key)
        self.group.setExclusive(True)
        stop_at_chosen(list(self.buttons.values()))


class Check(QCheckBox):
    """Drawn large and with enough contrast."""

    def sizeHint(self):
        return QSize(30 + self.fontMetrics().horizontalAdvance(self.text()) + 6, 32)

    minimumSizeHint = sizeHint

    def hitButton(self, p):
        return self.rect().contains(p)

    def paintEvent(self, e):
        q, on, live = QPainter(self), self.isChecked(), self.isEnabled()
        q.setRenderHint(QPainter.Antialiasing)
        box = QRectF(2, self.height() / 2 - 9, 18, 18)
        q.setPen(QPen(QColor(INK if self.hasFocus() else DEEP if on and live else LINE), 2 if self.hasFocus() else 1.4))
        q.setBrush(QColor("white" if not on else AMBER if live else RULE))
        q.drawRoundedRect(box, 4, 4)
        if on:
            q.setPen(QPen(QColor(INK), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            x, y = box.left(), box.top()
            q.drawPolyline([QPointF(x + 4.5, y + 9.5), QPointF(x + 7.8, y + 12.8), QPointF(x + 13.8, y + 5.6)])
        q.setPen(QColor(INK if live else "#66707c"))
        q.drawText(self.rect().adjusted(30, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, self.text())


class Scale(QWidget):
    """The colours of the pull between layers with the value of the last one."""

    def __init__(self, stops):
        super().__init__()
        self.stops, self.most = stops, ""
        self.setFixedHeight(34)

    def paintEvent(self, e):
        from PySide6.QtGui import QLinearGradient
        q, w = QPainter(self), self.width()
        g = QLinearGradient(30, 0, w, 0)
        for at, c in self.stops:
            g.setColorAt(at, QColor.fromRgbF(*c))
        q.fillRect(30, 2, w - 30, 10, g)
        q.setPen(QColor(INK))
        q.drawText(30, 14, w - 30, 20, Qt.AlignLeft, "0")
        q.drawText(30, 14, w - 30, 20, Qt.AlignRight, self.most)


class Way(QAbstractButton):
    """A way to lay the part down: its name, how strong the layers are in it and what supports it takes, each as a number over a bar."""
    LEFT, WIDE = (126, 224), (82, 78)                                # where the two columns begin and how wide they are

    def __init__(self, name):
        super().__init__(checkable=True, text=name)
        self.strength, self.support, self.most, self.say = None, 0.0, 1.0, ""
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self):
        return QSize(300, 46)

    def show_value(self, strength, support, most, say=""):
        """strength: that of the layers, 1 in the strongest way; None: not known, say stands there instead."""
        self.strength, self.support, self.most, self.say = strength, support, max(most, 1e-9), say
        self.setAccessibleName(f"{self.text()}: {say or ', '.join((f'layers {self.percent()}', f'supports {self.amount()}'))}")
        self.update()

    def percent(self):
        return f"{100 * self.strength:.0f} %"

    def amount(self):
        return "none" if self.support < 0.05 else f"{amount(self.support)} cm³"

    def paintEvent(self, e):
        q, h = QPainter(self), self.height()
        q.setRenderHint(QPainter.Antialiasing)
        if self.isChecked() or self.hasFocus() or self.underMouse():
            q.setPen(QPen(QColor(INK if self.hasFocus() else DEEP), 2) if self.isChecked() or self.hasFocus() else Qt.NoPen)
            q.setBrush(QColor(TINT if self.isChecked() else PALE))
            q.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 6, 6)
        q.setPen(QColor(INK))
        q.drawText(QRectF(10, 0, self.LEFT[0] - 10, h), Qt.AlignVCenter | Qt.AlignLeft, self.text())
        if self.strength is None:
            q.setPen(QColor(SOFT))
            q.drawText(QRectF(self.LEFT[0], 0, self.width() - self.LEFT[0] - 8, h), Qt.AlignVCenter | Qt.AlignLeft, self.say)
            return
        for x, wide, text, share, colour in zip(self.LEFT, self.WIDE, (self.percent(), self.amount()), (self.strength, self.support / self.most), (SOFT, PROP)):
            q.setPen(QColor(INK))
            q.drawText(QRectF(x, 5, wide, 20), Qt.AlignVCenter | Qt.AlignLeft, text)
            q.setPen(Qt.NoPen)
            for part, c in ((1, RULE), (min(share, 1), colour)):
                q.setBrush(QColor(c))
                q.drawRoundedRect(QRectF(x, h - 15, max(wide * part, 3), 6), 3, 3) if part > 0.005 else None


class Ways(QWidget):
    """The ways to lay the part down, one under the other, of which one is taken. names: by their keys."""

    def __init__(self, names, told):
        super().__init__()
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(3)
        head = QWidget()
        head.setFixedHeight(20)
        for x, text in zip(Way.LEFT, ("Layers hold", "Supports")):
            label = QLabel(text, head)
            label.move(x, 0)
            label.setStyleSheet(f"color: {SOFT}")
        col.addWidget(head)
        self.names, self.group, self.rows = names, QButtonGroup(self), {}
        for key, name in names.items():
            b = self.rows[key] = Way(name)
            b.clicked.connect(lambda _=0, key=key: told(key))
            self.group.addButton(b)
            col.addWidget(b)

    def show_value(self, key):
        self.group.setExclusive(False)
        for k, b in self.rows.items():
            b.setChecked(k == key)
        self.group.setExclusive(True)
        stop_at_chosen([b for b in self.rows.values() if not b.isHidden()])


def row(*widgets, stretch=None):
    """Widgets side by side, as one."""
    out = QWidget()
    h = QHBoxLayout(out)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(8)
    for k, w in enumerate(widgets):
        h.addWidget(w, 1 if stretch is None or k == stretch else 0)
    return out


def titled(name, widget):
    """A widget under its name."""
    out = QWidget()
    v = QVBoxLayout(out)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(4)
    v.addWidget(QLabel(name))
    v.addWidget(widget)
    return out


def _canvas(size, k=3):
    p = QPixmap(size * k, size * k)
    p.fill(Qt.transparent)
    q = QPainter(p)
    q.setRenderHint(QPainter.Antialiasing)
    q.scale(k, k)
    return p, q


def style_icon(style, round_, size=54):
    """The profile's own cross-section with the beam in it."""
    b = Beam(round_, 25, grip=Grip(style=style, bolt="M4" if style in ("set", "halves") else "M5"))
    pix, q = _canvas(size)
    top = b.reach
    low = -b.reach if style == "halves" else -b.outer
    s = size * 0.9 / max(top - low, 2 * max(b.outer, b.jaw, b.base if style == "halves" else 0))
    q.translate(size / 2, size / 2 + (top + low) / 2 * s)
    q.scale(s, -s)
    q.setPen(Qt.NoPen)
    path = QPainterPath()
    path.setFillRule(Qt.OddEvenFill)
    for poly in solids.profile(b).to_polygons():
        path.addPolygon([QPointF(x, y) for x, y in poly])
        path.closeSubpath()
    q.setBrush(QColor("#5f6b77"))
    q.drawPath(path)
    q.setBrush(QColor("#c3cad1"))
    r = b.size / 2
    (q.drawEllipse if round_ else q.drawRect)(-r, -r, 2 * r, 2 * r)
    q.setPen(QPen(QColor(AMBER), 1.6))                               # where its screws go
    if style == "clamp":
        q.drawLine(QPointF(-b.jaw - 3, b.screw), QPointF(b.jaw + 3, b.screw))
    elif style == "halves":
        for y in (b.screw, -b.screw):
            q.drawLine(QPointF(-b.base + 2, y), QPointF(b.jaw + 3, y))
    elif style == "set":
        q.drawLine(QPointF(0, r), QPointF(0, b.reach + 2))
    q.end()
    return QIcon(pix)


def layout_icon(layout, size=54):
    pix, q = _canvas(size)
    q.scale(size / 100, size / 100)
    lines = {"cross": ((50, 6, 50, 94), (6, 50, 94, 50)), "tee": ((6, 26, 94, 26), (50, 42, 50, 94)), "corner": ((36, 22, 94, 22), (22, 14, 22, 94)),
             "parallel": ((6, 38, 94, 38), (6, 62, 94, 62)), "inline": ((4, 50, 44, 50), (56, 50, 96, 50))}[layout]
    joint = {"cross": (50, 50), "tee": (50, 34), "corner": (26, 22), "parallel": (50, 50), "inline": (50, 50)}[layout]
    q.setPen(Qt.NoPen)
    q.setBrush(QColor(AMBER))
    q.drawEllipse(QPointF(*joint), 19, 19)
    for line, colour in zip(lines, ("#5f6b77", "#9aa5b0")):
        q.setPen(QPen(QColor(colour), 13, Qt.SolidLine, Qt.FlatCap))
        q.drawLine(*line)
    q.end()
    return QIcon(pix)


def force_icon(kind, size=54):
    """Straight: an arrow. Cone: the directions round it. Two cones: also those opposite. Any way: half a ball of them."""
    pix, q = _canvas(size)
    q.scale(size / 100, size / 100)
    q.translate(50, {"any": 78, "two": 50}.get(kind, 86))

    def arrow(deg, long, wide):
        q.save()
        q.rotate(deg)
        q.setPen(QPen(QColor(PULL), wide, Qt.SolidLine, Qt.FlatCap))
        q.drawLine(QPointF(0, 0), QPointF(0, -long + 16))
        q.setPen(Qt.NoPen)
        q.setBrush(QColor(PULL))
        q.drawPolygon([QPointF(-10, -long + 18), QPointF(10, -long + 18), QPointF(0, -long)])
        q.restore()
    pale = QColor(PULL)
    pale.setAlphaF(0.2)
    if kind != "one":
        half, r = {"cone": (28, 74), "two": (28, 46), "any": (90, 46)}[kind]
        q.setPen(QPen(QColor(PULL), 1.5))
        q.setBrush(pale)
        for middle in (90, 270) if kind == "two" else (90,):
            q.drawPie(QRectF(-r, -r, 2 * r, 2 * r), int((middle - half) * 16), int(2 * half * 16))
    for deg in {"one": (0,), "cone": (-19, 19), "two": (0, 180), "any": (-60, 60)}[kind]:
        arrow(deg, {"any": 58, "two": 46}.get(kind, 74), 5 if kind == "cone" else 7)
    if kind == "any":
        arrow(0, 62, 7)
    q.end()
    return QIcon(pix)
