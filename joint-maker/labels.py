"""Text in the 3D view: the large numbers in the corner, the name tags on the things and what is said beside the mouse.

Qt draws them into pictures and VTK shows these, because a Qt widget over the native VTK window has to be a window of its own.
"""
import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D, vtkTexture, vtkTexturedActor2D
from look import DEEP, GRIPS, GROWN, INK, LINE, SOFT

FACE = "Segoe UI"


def font(px, weight=QFont.Normal):
    f = QFont(FACE, weight=weight)
    f.setPixelSize(px)
    return f


class Picture:
    """An image at a place of the window, pixel by pixel."""

    def __init__(self, renderer):
        self.actor, self.texture, self.quad, self.size = vtkTexturedActor2D(), vtkTexture(), vtkPolyData(), (0, 0)
        self.texture.SetColorModeToDirectScalars()
        self.texture.InterpolateOff()
        self.texture.RepeatOff()
        cells = vtkCellArray()
        cells.InsertNextCell(4, [0, 1, 2, 3])
        self.quad.SetPolys(cells)
        self.quad.GetPointData().SetTCoords(numpy_to_vtk(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), deep=True))
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(self.quad)
        self.actor.SetMapper(mapper)
        self.actor.SetTexture(self.texture)
        self.actor.GetPositionCoordinate().SetCoordinateSystemToDisplay()
        self.actor.VisibilityOff()
        self.renderer = renderer
        renderer.AddViewProp(self.actor)

    def lift(self):
        """Over the pictures that came later."""
        self.renderer.RemoveViewProp(self.actor)
        self.renderer.AddViewProp(self.actor)

    def draw(self, width, height, k, paint):
        """width, height in points, k pixels each; paint(painter) draws in points."""
        w, h = int(np.ceil(width * k)), int(np.ceil(height * k))
        im = QImage(w, h, QImage.Format_RGBA8888)
        im.setDevicePixelRatio(k)
        im.fill(Qt.transparent)
        q = QPainter(im)
        q.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        paint(q)
        q.end()
        rows = np.frombuffer(im.constBits(), np.uint8).reshape(h, im.bytesPerLine())[::-1, :4 * w].reshape(-1, 4)
        data = vtkImageData()
        data.SetDimensions(w, h, 1)
        data.GetPointData().SetScalars(numpy_to_vtk(rows.copy(), deep=True))
        self.texture.SetInputData(data)
        if (w, h) != self.size:
            self.size, p = (w, h), vtkPoints()
            p.SetData(numpy_to_vtk(np.float32([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]]), deep=True))
            self.quad.SetPoints(p)
        self.actor.VisibilityOn()

    def place(self, x, y):
        """Its lower left corner, pixels from the lower left corner of the window."""
        self.actor.SetPosition(round(x), round(y))


class Numbers(Picture):
    """How much plastic there is, in the upper left corner: the whole part, and what of it is grips and what grew between them."""

    def __init__(self, renderer):
        super().__init__(renderer)
        self.parts, self.say, self.drawn, self.flat, self.rect = None, "", None, False, (0, 0, 0, 0)

    def lay(self, width, height, k):
        """width, height: of what a card leaves of the window, pixels; k: pixels per point. parts: (value, caption, share of the bar) of the
        whole, the grips and the rest, or None; say: an instruction under them. Where the view is narrow the values stand in a row."""
        self.flat = width < 560 * k
        if (self.parts, self.say, self.flat, k) != self.drawn:
            self.drawn, flat = (self.parts, self.say, self.flat, k), self.flat
            lines, x, y, wide, low, bar = [], 13.0, 8.0, 0.0, 0.0, None

            def put(text, f, colour, mark=None):
                nonlocal y, wide, low
                m, at = QFontMetricsF(f), x if mark is None else x + 17
                lines.append((text, f, colour, at, y + m.ascent(), mark))
                y, wide = y + (m.ascent() + m.descent()) * (0.96 if f.pixelSize() > 18 else 1.0), max(wide, at + m.horizontalAdvance(text))
                low = max(low, y)
            for n, (value, caption, _) in enumerate(self.parts or ()):
                if flat and n:
                    x, y = wide + 18, 8.0
                put(value, font(20 if flat else 24 if n else 34), INK)
                put(caption, font(12 if flat else 13), SOFT, (None, GRIPS, GROWN)[n])
                y += 8
                if not flat and n == 0:
                    bar, y = y, y + 17
            if flat and lines:
                bar, low = low + 5, low + 14
            x, y = 13.0, low + 8
            for text in filter(None, self.say.split("\n")):
                put(text, font(15, QFont.DemiBold), INK)
            if lines:
                w, h = wide + 13, low + 11

                def paint(q):
                    q.setPen(Qt.NoPen)
                    q.setBrush(QColor(244, 246, 248, 205))
                    q.drawRoundedRect(QRectF(0, 0, w, h), 8, 8)
                    if bar:
                        _, a, b = (share for *_, share in self.parts)
                        cut = max(3, min((w - 28) * a / max(a + b, 1e-9), w - 31))
                        for at, long, colour in ((13, cut, GRIPS), (15 + cut, w - 28 - cut, GROWN)):
                            q.setBrush(QColor(colour))
                            q.drawRoundedRect(QRectF(at, bar, long, 6 if flat else 9), 2, 2)
                    for text, f, colour, at, base, mark in lines:
                        if mark:
                            q.setPen(Qt.NoPen)
                            q.setBrush(QColor(mark))
                            q.drawRoundedRect(QRectF(at - 17, round(base) - 10, 11, 11), 2, 2)
                        q.setFont(f)
                        q.setPen(QColor(colour))
                        q.drawText(round(at), round(base), text)
                self.draw(w, h, k, paint)
            self.actor.SetVisibility(bool(lines))
        w, h = self.size if self.actor.GetVisibility() else (0, 0)
        x, y = 12 * k, height - 12 * k - h
        self.place(x, y)
        self.rect = x, y, x + w, y + h


class Letter(Picture):
    """The letter of an arrow along an axis, with a light rim: it stands on dark things and on bright ones."""

    def __init__(self, renderer, text, colour):
        super().__init__(renderer)
        self.text, self.colour, self.drawn, self.rect = text, QColor.fromRgbF(*colour), None, (0, 0, 0, 0)

    def lay(self, middle, k):
        if k != self.drawn:
            self.drawn, px, f = k, 17, font(17, QFont.Bold)
            m = QFontMetricsF(f)
            path = QPainterPath()
            path.addText(px * 0.75 - m.horizontalAdvance(self.text) / 2, px * 0.75 + m.capHeight() / 2, f, self.text)

            def paint(q):
                q.setPen(QPen(QColor(255, 255, 255, 235), 3.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                q.drawPath(path)
                q.fillPath(path, self.colour)
            self.draw(1.5 * px, 1.5 * px, k, paint)
        (w, h), (x, y) = self.size, middle
        self.place(x - w / 2, y - h / 2)
        self.rect = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        self.show(True)

    def show(self, on):
        self.actor.SetVisibility(on)
        if not on:
            self.rect = (0, 0, 0, 0)


class Tip(Picture):
    """What is said beside the mouse: the name of a handle, or what a drag has come to."""

    def __init__(self, renderer):
        super().__init__(renderer)
        self.drawn = None

    def say(self, text, at, right, top, k):
        """at: the mouse; right, top: where the free part of the view ends."""
        self.actor.SetVisibility(bool(text))
        if not text:
            return
        if (text, k) != self.drawn:
            self.drawn, f = (text, k), font(14, QFont.DemiBold)
            w = np.ceil(QFontMetricsF(f).horizontalAdvance(text)) + 18

            def paint(q):
                q.setPen(Qt.NoPen)
                q.setBrush(QColor(INK))
                q.drawRoundedRect(QRectF(0, 0, w, 26), 5, 5)
                q.setFont(f)
                q.setPen(QColor("white"))
                q.drawText(QRectF(0, 0, w, 26), Qt.AlignCenter, text)
            self.draw(w, 26, k, paint)
        (x, y), (w, h) = at, self.size
        self.place(x - 14 * k - w if x + 18 * k + w > right - 8 * k else x + 18 * k, min(max(y - 18 * k - h, 8 * k), top - h - 8 * k))


class Tag(Picture):
    """The name of a thing beside it: a button that opens its card."""

    def __init__(self, renderer):
        super().__init__(renderer)
        self.thing = self.drawn = self.slot = None
        self.rect = (0, 0, 0, 0)
        self.line = vtkActor2D()                                     # from the tag to its thing, where they are apart
        self.path = vtkPolyData()
        ends, dot = vtkCellArray(), vtkCellArray()
        ends.InsertNextCell(2, [0, 1])
        dot.InsertNextCell(12, range(2, 14))
        self.path.SetLines(ends)
        self.path.SetPolys(dot)
        self.line.SetMapper(vtkPolyDataMapper2D())
        self.line.GetMapper().SetInputData(self.path)
        self.line.GetProperty().SetColor(0.10, 0.12, 0.15)
        self.line.VisibilityOff()
        renderer.AddViewProp(self.line)

    def write(self, thing, text, state, k):
        """state: "" · "hot" under the mouse · "open" its card is open · "focus" the keyboard is on it."""
        self.thing = thing
        if (text, state, k) == self.drawn:
            return
        self.drawn, f = (text, state, k), font(13, QFont.DemiBold)
        w = np.ceil(QFontMetricsF(f).horizontalAdvance(text)) + 22

        def paint(q):
            dark = state == "open"
            q.setPen(QPen(QColor(INK if state == "focus" else DEEP if state else LINE), 2.4 if state == "focus" else 1.6 if state else 1))
            q.setBrush(QColor(INK) if dark else QColor("#fff0d9") if state else QColor(255, 255, 255, 240))
            q.drawRoundedRect(QRectF(1.5, 1.5, w - 3, 25), 7, 7)
            q.setFont(f)
            q.setPen(QColor("white" if dark else INK))
            q.drawText(QRectF(0, 0, w, 28), Qt.AlignCenter, text)
        self.draw(w, 28, k, paint)
        self.line.GetProperty().SetLineWidth(1.6 * k if state else k)
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        self.dot = 3 * k * np.stack([np.cos(a), np.sin(a)], 1)

    def lay(self, middles, fit, taken, anchor=None):
        """Take the best of the possible middles (n, 2), pixels. fit: a price for each, inf where it must not be; taken: rectangles of
        others. anchor: end of the line."""
        w, h = self.size
        lo = middles - (w / 2, h / 2)
        fit = fit.copy()
        for x0, y0, x1, y1 in taken:
            fit[(lo[:, 0] < x1 + 4) & (lo[:, 0] + w > x0 - 4) & (lo[:, 1] < y1 + 4) & (lo[:, 1] + h > y0 - 4)] = np.inf
        if self.slot is not None and self.slot < len(fit):
            fit[self.slot] -= 2.5                                    # it stays where it is unless that got clearly worse
        n = int(np.argmin(fit))
        on = np.isfinite(fit[n])
        self.slot = n if on else None
        self.show(on)
        if on:
            x, y = lo[n]
            self.place(x, y)
            self.rect = x, y, x + w, y + h
            self.line.SetVisibility(anchor is not None)
            if anchor is not None:
                near, p = np.clip(anchor, (x + 6, y + 2), (x + w - 6, y + h - 2)), vtkPoints()
                p.SetData(numpy_to_vtk(np.float32(np.c_[np.concatenate([[near, anchor], anchor + self.dot]), np.zeros(14)]), deep=True))
                self.path.SetPoints(p)

    def show(self, on):
        self.actor.SetVisibility(on)
        if not on:
            self.line.VisibilityOff()
            self.rect = (0, 0, 0, 0)

    def over(self, x, y):
        x0, y0, x1, y1 = self.rect
        return x0 <= x < x1 and y0 <= y < y1
