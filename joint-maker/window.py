"""The window: the top bar, the 3D view with its card, the bar for the material, the voxels and the rounding, undo, files, and the link to
the solver process."""
import copy
import ctypes
import json
import multiprocessing as mp
import os
import sys
import threading
from itertools import pairwise
import numpy as np
from PySide6.QtCore import QLockFile, QObject, QStandardPaths, QTimer, Qt, Signal
from PySide6.QtGui import QAccessible, QAccessibleAnnouncementEvent, QAction, QColor, QFont, QKeySequence, QPalette
from PySide6.QtWidgets import (QAbstractButton, QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox, QPushButton, QToolButton,
                               QVBoxLayout, QWidget)
import worker
from cards import BeamCard, ForceCard, GripCard, HelpCard, NewCard, PrintCard, ways_named
from look import BAD, INK, SHEET, SOFT, Box, Number, Slider, amount
from parts import holds_of
from plate import axes_of, rests
from scene import Scene, finest, orbiter, tidy, within
from twist import add_load
from view import View

PLA = 1.24                         # g/cm3
MORE = 1.06                        # a step of the wheel, times the material
WINDOWS = 9                        # as many open at once find their joints again
PART = "part", 0                   # what the keyboard is on in the view while the part stands there alone


def alike(a, b):
    """Whether two texts are of the same joint: 78 and 78.0 are."""
    return a == b or json.loads(a) == json.loads(b)


def tenth(v):
    """Never below v: there may be no finer voxels."""
    return float(np.ceil(10 * v - 1e-6)) / 10


def _waiting(scene, path):
    return json.dumps({"path": path, "joint": scene.to_json()})


class Solver(QObject):
    """The solver process. Sending never waits: a thread hands over the newest task, another one brings the answers."""
    came = Signal(dict)

    def __init__(self):
        super().__init__()
        self.pipe, far = mp.Pipe()
        self.process = mp.Process(target=worker.run, args=(far,), daemon=True)
        self.process.start()
        far.close()
        self.box, self.news, self.over = {}, threading.Condition(), False
        for f in (self._write, self._read):
            threading.Thread(target=f, daemon=True).start()

    def send(self, **task):
        with self.news:
            self.box.update(task)
            self.news.notify()

    def _write(self):
        while True:
            with self.news:
                self.news.wait_for(lambda: self.box or self.over)
                task, self.box = (None if self.over else self.box), {}
            try:
                self.pipe.send(task)
            except OSError:
                return
            if task is None:
                return

    def _read(self):
        try:
            while True:
                self.came.emit(self.pipe.recv())
        except (EOFError, OSError, RuntimeError):
            if not self.over:
                self.came.emit({"error": "", "fatal": True})

    def close(self):
        with self.news:
            self.over = True
            self.news.notify()
        self.process.join(3)
        if self.process.is_alive():
            self.process.terminate()


class Name(QPushButton):
    """The keyboard's and the screen reader's way to a name in the view. It lies under the view, which draws the name."""

    def __init__(self, stage):
        super().__init__(stage)
        self.stage, self.thing = stage, None
        self.clicked.connect(lambda: stage.view.click(self.thing))

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.stage.point(self.thing)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.stage.point(None)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down, Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus):
            self.stage.view.keyPressEvent(e)
        else:
            super().keyPressEvent(e)


class Stage(QWidget):
    """The view over the whole place, a card on its right edge, and the names for the keyboard under it."""

    def __init__(self, parent):
        super().__init__(parent, objectName="stage")
        self.setAttribute(Qt.WA_StyledBackground)
        self.view, self.card, self.names = View(self), None, []
        self.view.settled.connect(self.follow)
        self.setMinimumSize(560, 320)
        self.soon = QTimer(self, singleShot=True, interval=0)        # what a card needs is known once Qt has laid out its new rows
        self.soon.timeout.connect(self.lay)

    def resizeEvent(self, e):
        self._fit()
        self.lay()

    def _fit(self):
        """The view fills the stage. A rim is left around it while the keyboard is on the part."""
        rim = 3 if self.view.focus == PART else 0
        self.view.setGeometry(self.rect().adjusted(rim, rim, -rim, -rim))

    def lay(self):
        """Put the card in its place, as high as it needs, and tell the view what it covers."""
        c = self.card
        if c is None or not c.isVisible():
            return
        high = min(c.tall(), self.height() - 24)
        box = self.width() - c.width() - 12, 12, c.width(), high
        if (c.x(), c.y(), c.width(), c.height()) != box or self.view.card is None:
            c.setGeometry(*box)
            k = self.devicePixelRatioF()
            self.view.make_room(((box[0] - 12) * k, (self.height() - 24 - high) * k, self.width() * k, self.height() * k))

    def show_card(self, card):
        self.card = card
        self.view.open(card and card.thing)
        self.view.card = None
        if card:
            card.show()
            card.raise_()
            self.lay()
            self.soon.start()
        else:
            self.view.make_room(None)
        self.view.dress()
        self.view.hint.emit(self.view.quiet)

    def name(self):
        """A button for everything that has a name, or for the part alone."""
        view = self.view
        things = [PART] if view.alone else view.things()
        while len(self.names) < len(things):
            h = Name(self)
            h.lower()
            h.show()
            if self.names:
                self.setTabOrder(self.names[-1], h)
            self.names.append(h)
        for k, h in enumerate(self.names):
            h.setVisible(k < len(things))
            if k < len(things):
                h.thing = kind, i = things[k]
                h.setAccessibleName(f"Grip on the {view.title(('beam', i)).lower()}" if kind == "grip" else view.title(things[k]))
        if view.alone:
            self.names[0].setGeometry(self.rect())

    def follow(self):
        for h, t in zip(self.names, self.view.tags):
            k = self.devicePixelRatioF()
            x0, y0, x1, y1 = (v / k for v in t.rect)
            h.setGeometry(round(x0), round(self.height() - y1), max(round(x1 - x0), 1), max(round(y1 - y0), 1))

    def point(self, thing):
        self.view.focus = thing
        self._fit()
        self.view.dress()
        self.view.hint.emit("Arrows turn the part, plus and minus zoom." if thing == PART else
                            f"Press Enter to change: {self.view.title(thing)}. Arrows turn the view." if thing else self.view.quiet)


class Window(QMainWindow):
    """kept: the file in which the present joint waits for the next start; a second window takes the next free name beside it. None: it does not wait."""

    def __init__(self, kept=None):
        super().__init__()
        self.setMinimumSize(760, 560)
        self.resize(1280, 840)
        self.kept, self.wrote, self.lock = kept, None, None
        self.scene, path = self._found()
        self.active, self.file = 0, [path]                           # its name on the disk, shared by all steps of undo of one joint
        self.frame, self.checked = None, False
        self.trouble = self.rough = ""                               # why nothing grows, from the solver; why the surface could not be smoothed
        self.part = self.printed = self.before = None                # the part for the plate, False if there is none; how it lies there; the camera before that
        self.form, self.how, self.lay = None, None, None             # what the solver was last asked for: the shape, its surface, the way to lay it
        self.rev = self.since = self.born = 0                        # which time; since which one the shape or its surface, since which the shape is as it is
        self.holds = {}                                              # where the grips were, by the time: a shape is of an older one
        self.past, self.at, self.back = [], -1, None
        self.stage = Stage(self)
        self.view = self.stage.view
        whole = QFrame(objectName="window")
        col = QVBoxLayout(whole)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self._top())
        col.addWidget(self.stage, 1)
        col.addWidget(self._foot())
        self.setCentralWidget(whole)
        self.view.scene = self.scene
        self.stage.name()
        for a, b in pairwise([self.stl, *self.stage.names, self.material.bar, self.material.box, self.voxel.bar, self.voxel.box, self.cubes, self.rounding.bar, self.rounding.box]):
            self.setTabOrder(a, b)
        self.view.hint.connect(self._hint)
        self.view.began.connect(self.remember)                       # what was changed before it is a step of its own
        self.view.changed.connect(self._dragged)
        self.view.finished.connect(self.remember)
        self.view.clicked.connect(self.open_card)
        self.view.material.connect(self._more)
        self.later = QTimer(self, singleShot=True, interval=600)     # a value that is being turned is one step of undo
        self.later.timeout.connect(self._rest)
        self.held = QTimer(self, singleShot=True, interval=5000)     # how long a message stays in place of the hint
        self.draw = QTimer(self, singleShot=True, interval=0)
        self.draw.timeout.connect(self._draw)
        self.solver = Solver()
        self.solver.came.connect(self._came)
        self.view.Initialize()
        self.start(self.scene, path)
        self.view.setFocus()
        self._hint(self.view.quiet)

    path = property(lambda s: s.file[0])

    @property
    def stuck(self):
        """Why nothing can grow, or nothing."""
        return self.trouble or ("The loads cancel each other out, so there is nothing to carry. Change one of them." if self.scene.acting() and not self.scene.carrying() else "")

    # ------------------------------------------------------------------------------------------------ what is around the view
    def _act(self, text, do, key=None):
        a = QAction(text, self)
        if key:
            a.setShortcut(QKeySequence(key))
        a.setToolTip(text.rstrip("…") + (f" ({key})" if key else ""))
        a.triggered.connect(lambda *_: do())
        self.addAction(a)
        return a

    def _top(self):
        bar = QFrame(objectName="top")
        line = QHBoxLayout(bar)
        line.setContentsMargins(8, 8, 12, 8)
        line.setSpacing(4)
        act = self._act
        self.undo_, self.redo_ = act("Undo", lambda: self.travel(-1), "Ctrl+Z"), act("Redo", lambda: self.travel(1), "Ctrl+Y")
        for a in (act("New", lambda: self.show_card(NewCard), "Ctrl+N"), self.undo_, self.redo_):
            b = QToolButton()
            b.setDefaultAction(a)
            b.setFocusPolicy(Qt.StrongFocus)
            line.addWidget(b)
        menu = QMenu(self)
        menu.addActions([act("Open…", self.open, "Ctrl+O"), act("Save", self.save, "Ctrl+S"), act("Save as…", lambda: self.save(ask=True), "Ctrl+Shift+S")])
        menu.addSeparator()
        menu.addAction(act("Start growth again", self.regrow))
        view = menu.addMenu("View")
        for name, d, up in (("Angle", (-0.62, 0.42, 0.66), (0, 1, 0)), ("Front", (0, 0, 1), (0, 1, 0)), ("Right", (1, 0, 0), (0, 1, 0)), ("Top", (0, 1, 0), (0, 0, -1))):
            view.addAction(act(name, lambda d=d, up=up: self._look(d, up)))
        menu.addSeparator()
        menu.addActions([act("Example joint", lambda: self.start(orbiter())), act("Help", lambda: self.show_card(HelpCard))])
        act("Close the card", self._escape, "Esc")
        more = QToolButton(text="More ▾", popupMode=QToolButton.InstantPopup, accessibleName="More", toolTip="Open, save, view, help", focusPolicy=Qt.StrongFocus)
        more.setMenu(menu)
        more.setStyleSheet("QToolButton::menu-indicator { image: none }")
        line.addWidget(more)
        line.addStretch(1)
        stl = act("Get STL", lambda: self.show_card(PrintCard), "Ctrl+E")
        self.stl = QPushButton("Get STL", objectName="main", toolTip=stl.toolTip(), clicked=stl.trigger)
        line.addWidget(self.stl)
        return bar

    def _foot(self):
        foot = QFrame(objectName="foot")
        col = QVBoxLayout(foot)
        col.setContentsMargins(16, 8, 16, 8)
        col.setSpacing(2)

        def told(put):
            def do(v):
                put(v)
                self.touch()
            return do

        def round_(v):
            self.cubes.setChecked(False)                             # on them it would not be seen
            s = self.scene
            s.fair, s.fillet = v > 0, v / s.wall if v > 0 else s.fillet        # kept in walls, shown in mm
        self.material = Number("Material", 1, 300, "cm³", told(lambda v: setattr(self.scene, "material", v)), log=True, wide=150)
        self.material.setObjectName("material")
        self.material.setToolTip("How much material may grow between the grips. More makes the joint stiffer and heavier")
        self.voxel = Number("Voxel", 0.1, 60, "mm", told(lambda v: setattr(self.scene, "voxel", v)), step=0.1, decimals=1, log=True, wide=92)
        self.voxel.setToolTip("The size of the little blocks the shape grows from. Small ones give finer members and take longer")
        self.rounding = Number("Rounding", 0, 14, "mm", told(round_), step=0.1, decimals=1, wide=92)
        for n in (self.material, self.voxel, self.rounding):
            n.bar.sliderReleased.connect(self.remember)
        self.rounding.setToolTip("The radius where the material meets the grips. At 0 you see the shape as it grew")
        self.cubes = QToolButton(text="Cubes", checkable=True, focusPolicy=Qt.StrongFocus, toolTip="Show the cubes the shape is worked out on, instead of its smooth surface")
        self.cubes.toggled.connect(self._cubes)
        bars, two, line = QWidget(), QHBoxLayout(), QHBoxLayout()
        bars.setMaximumWidth(720)
        both = QVBoxLayout(bars)
        both.setContentsMargins(0, 0, 0, 0)
        both.setSpacing(2)
        both.addWidget(self.material)
        both.addLayout(two)
        two.setSpacing(10)
        two.addWidget(self.voxel, 1)
        two.addWidget(self.cubes)
        two.addSpacing(22)
        two.addWidget(self.rounding, 1)
        line.addStretch(1)
        line.addWidget(bars, 6)
        line.addStretch(1)
        self.state, self.hint = QLabel(alignment=Qt.AlignCenter), QLabel(alignment=Qt.AlignCenter)
        self.hint.setStyleSheet(f"font-size: 14px; color: {SOFT}")
        self.hint.setMinimumWidth(1)
        self.state.setMinimumWidth(1)
        col.addLayout(line)
        col.addWidget(self.state)
        col.addWidget(self.hint)
        return foot

    def _cubes(self, on):
        self.view.cubes = on
        self.view.wear()

    def _look(self, d, up):
        """One of the usual views: of the beams, or of the part as it stands on the plate."""
        M = self.view.bed[0] if self.view.alone and self.view.bed else np.eye(3)
        self.view.look(M @ d, M @ up)

    def way(self):
        """How the part lies: the key of the way, and its build direction. One that this shape has none of is the strongest."""
        s = self.scene
        if s.lay == "hand":
            return "hand", np.array(s.hand) / np.linalg.norm(s.hand)
        way = next((w for w in self.part["ways"] if w["key"] == s.lay), self.part["ways"][0])
        return way["key"], np.array(way["up"])

    def _lie(self):
        """Lays the part on the plate as the scene asks for."""
        if self.view.alone and self.part:
            up = self.way()[1]
            if self.view.bed:
                self.view.lay(up)
            else:
                self.view.put(axes_of(up))
                self.view.dress()
                self._look((-1, 0.45, 0.6), (0, 1, 0))

    def _hint(self, text):
        if not self.held.isActive():
            self.hint.setText(text)

    def tell(self, text):
        """A message in place of the hint."""
        self.hint.setText(text)
        self.held.start()
        self._announce(text)

    def _announce(self, text):
        QAccessible.updateAccessibility(QAccessibleAnnouncementEvent(self.state, text))

    def keyPressEvent(self, e):
        """Enter presses the button that the keyboard is on, as Space does."""
        w = self.focusWidget()
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and isinstance(w, QAbstractButton):
            w.click()
        else:
            super().keyPressEvent(e)

    # ------------------------------------------------------------------------------------------------ cards
    def open_card(self, thing):
        """The card of a thing in the view; None closes the one that is open."""
        if thing is None:
            self.close_card()
        elif thing != PART and (self.stage.card is None or self.stage.card.thing != thing):
            self.show_card({"beam": BeamCard, "grip": GripCard, "force": ForceCard}[thing[0]], thing)

    def show_card(self, kind, *args):
        """One card at a time. The keyboard goes into it."""
        if kind in (PrintCard, HelpCard) and isinstance(self.stage.card, kind):
            return
        self._take()
        back = self.focusWidget() if self.stage.card is None else self.back
        self.close_card()
        self.remember()
        self.back = back
        if kind is PrintCard:
            self._enter_print()
        card = kind(self, *args)
        if kind is NewCard:
            self.touch()
            self.view.look(fly=False)
        self.stage.show_card(card)
        self.stage.name()
        self._can()
        if kind is PrintCard:
            self.view.look()
        inside = [w for w in card.body.findChildren(QWidget) if w.focusPolicy() & Qt.TabFocus and w.isEnabled() and w.isVisible()]
        (inside[0] if inside else card.shut).setFocus()

    def close_card(self):
        card = self.stage.card
        if card is None:
            return
        self.setFocus()                                              # a value being typed counts
        self.stage.card = None
        self.remember()
        card.left()
        card.hide()
        card.deleteLater()
        self.stage.show_card(None)
        self.stage.name()
        if self.back is not None and self.back.isVisible():
            self.back.setFocus()

    def _enter_print(self):
        self.before = self.view.aim()
        self.view.alone, self.part = True, None
        self.view.wear()
        self.view.show_scene(self.scene, self.active)
        self.solver.send(lay=True)
        self._report()
        self._hint(self.view.quiet)

    def leave_print(self):
        self.solver.send(lay=False)
        self.part = self.printed = None
        self.view.alone = False
        self.view.wear()
        self.view.show_part(None)
        self.view.show_scene(self.scene, self.active)
        R, focal, far, _ = self.before
        self.view.go(R, focal, far, np.zeros(2))
        self._report()
        self._hint(self.view.quiet)

    # ------------------------------------------------------------------------------------------------ changes
    def choose(self, k):
        self.active = k
        self.view.show_scene(self.scene, k)

    def _mine(self):
        return [k for k, f in enumerate(self.scene.forces) if f.beam == self.scene.free]

    def add_load(self, twist):
        """A force or a torque more on the loaded beam, with its card."""
        self.active = add_load(self.scene, twist)
        QTimer.singleShot(0, lambda k=self.active: self.open_card(("force", k)))

    def _more(self, steps):
        lo, hi = self._span()[:2]
        self.scene.material = within(tidy(self.scene.material * MORE ** steps, 3), lo, hi)
        self.touch()

    def _span(self):
        """The least and the most material for beams of this size, the step and its decimals."""
        u = self.scene.unit ** 3
        return round(2 * u, 2) or 0.01, max(300 * u, 1), *((1, 0) if u > 0.5 else (0.1, 1) if u > 0.05 else (0.01, 2))

    def _dragged(self):
        """The hand in the view has changed the joint, or put another one in its place."""
        self.scene, self.active = self.view.scene, self.view.active
        self.touch()

    def _escape(self):
        """Gives up what is being dragged, or else closes the card."""
        if not self.view.going:
            return self.close_card()
        self.view.drop()
        self.scene = self.view.before
        self.touch()

    def _outdated(self, shape=True, grown=True):
        """What was found out belongs to an older task from now on. shape: not only how it is laid down; grown: nor only how it is smoothed."""
        self.rev += 1
        self.holds[self.rev] = holds_of(self.scene)
        if shape:
            self.part = self.printed = None
            self.since, self.rough, self.view.stale = self.rev, "", True
            self.checked = False
        if grown:
            self.born = self.rev

    def regrow(self):
        self._outdated()
        self.solver.send(grow=True, rev=self.rev)
        if self.stage.card:
            self.stage.card.refresh()
        self._report()

    def touch(self):
        """The scene changed: show it and pass it to the solver."""
        s, mine = self.scene, self._mine()
        if self.active not in mine:
            self.active = (mine or [-1])[-1]
        form, how = s.form(), (s.fair, s.smooth, s.fillet)
        lay = s.lay, s.hand
        if (form, how, lay) != (self.form, self.how, self.lay):
            self._outdated((form, how) != (self.form, self.how), form != self.form)
        self.form, self.how, self.lay = form, how, lay
        self.solver.send(scene=copy.deepcopy(s), rev=self.rev)
        card = self.stage.card
        if card and not card.fits():
            thing = card.thing if card.thing[0] != "force" else None  # made anew for what the thing is now, or closed
            QTimer.singleShot(0, lambda: (self.close_card(), self.open_card(thing)))
        elif card:
            card.refresh()
        self.material.span(*self._span())
        self.material.show_value(s.material)
        least, wall = finest(s), s.wall
        self.voxel.span(tenth(least), max(tenth(6 * s.unit), tenth(least)))
        self.voxel.show_value(max(s.voxel, least))
        self.rounding.span(0, tenth(4 * wall))
        self.rounding.show_value(s.fillet * wall if s.fair else 0)
        self.view.show_scene(s, self.active)
        self._lie()
        self.stage.name()
        self._report()
        self.later.start()
        self._can()

    # ------------------------------------------------------------------------------------------------ undo and files
    def start(self, scene, path=None):
        """Another joint. Undo brings the last one back."""
        self._take()
        self.close_card()
        if self.at >= 0:
            self.remember()
        if self.at < 0 or path != self.path or not alike(scene.to_json(), self.scene.to_json()):
            self.file = [path]
        self.scene = scene
        scene.material = within(scene.material, *self._span()[:2])
        self.touch()
        self.remember()
        self.view.look(fly=False)

    def _rest(self):
        """A value has stopped changing: a step of undo, unless it is still in the hand."""
        if self.view.drag or any(b.isSliderDown() for b in self.findChildren(Slider)):
            self.later.start()
        else:
            self.remember()

    def _take(self):
        """A value that is still being typed counts."""
        if isinstance(self.focusWidget(), Box):
            self.focusWidget().interpretText()

    def remember(self):
        self.later.stop()
        self._keep()
        if self.stage.card and self.stage.card.single:
            return                                                   # it is one step, which ends when the card closes
        text = self.scene.to_json()
        # two joints may be alike and still have files of their own
        if self.at < 0 or not alike(self.past[self.at][0], text) or self.past[self.at][1] is not self.file:
            self.past = self.past[:self.at + 1][-199:] + [(text, self.file)]
            self.at = len(self.past) - 1
        self._can()

    def _keep(self):
        """Write the joint down for the next start. A disk that refuses must not stop the work."""
        text = _waiting(self.scene, self.path)
        if self.kept and text != self.wrote:
            try:
                os.makedirs(os.path.dirname(self.kept), exist_ok=True)
                with open(self.kept + ".new", "w", encoding="utf-8") as f:
                    f.write(text)
                os.replace(self.kept + ".new", self.kept)            # never half a file
                self.wrote = text
            except (OSError, ValueError):
                pass

    def _found(self):
        """The joint that was changed last and its name on the disk, or the example. The file belongs to this window alone until it closes."""
        kept, self.kept = self.kept, None
        base, ext = os.path.splitext(kept or "")
        names = [kept, *(f"{base}-{n}{ext}" for n in range(2, WINDOWS + 1))] if kept else []
        for path in sorted(names, key=lambda p: -os.path.getmtime(p) if os.path.exists(p) else 0):
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
            except OSError:
                break
            lock = QLockFile(path + ".lock")
            lock.setStaleLockTime(0)                                 # it is given up only when the program that holds it is gone
            if not lock.tryLock(0):
                continue
            try:
                with open(path, "rb") as f:
                    d = json.load(f)
                found = Scene.from_json(d["joint"]), d["path"] if isinstance(d["path"], str) else None
            except FileNotFoundError:
                found = None
            except OSError:                                          # there is one, it only cannot be read now: it must not be written over
                continue
            except Exception:                                        # whatever it holds, the program starts
                found = None
            found = found or (orbiter(), None)
            self.kept, self.lock, self.wrote = path, lock, _waiting(*found)      # a window that nothing is done in writes nothing
            return found
        return orbiter(), None

    def travel(self, d):
        self._take()
        self.view.drop()
        if self.stage.card and self.stage.card.single:
            self.close_card()
        self.remember()
        self.at = min(max(self.at + d, 0), len(self.past) - 1)
        text, self.file = self.past[self.at]
        self.scene = Scene.from_json(text)
        self.past[self.at] = self.scene.to_json(), self.file         # as it is read, or it would be taken for something new
        self.touch()
        self.later.stop()
        self._keep()
        self._can()

    def _can(self):
        self.undo_.setEnabled(self.at > 0 or self.later.isActive() or bool(self.stage.card and self.stage.card.single))
        self.redo_.setEnabled(self.at < len(self.past) - 1)
        self.setWindowTitle(f"{os.path.splitext(os.path.basename(self.path))[0]} - Joint Maker" if self.path else "Joint Maker")

    def open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open a joint", self.path or "", "Joint (*.json)")
        if not path:
            return
        try:
            with open(path, "rb") as f:
                scene = Scene.from_json(f.read())
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Could not open the file", f"{os.path.basename(path)} is not a joint: {e}")
            return
        self.start(scene, path)

    def save(self, ask=False):
        self._take()
        path = self.path
        if ask or not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save the joint", path or "joint.json", "Joint (*.json)")
            if not path:
                return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.scene.to_json())
        except OSError as e:
            QMessageBox.warning(self, "Could not save the joint", str(e))
            return None if ask else self.save(ask=True)              # its folder may be gone: another place
        self.file[0] = path
        self.remember()
        self._can()
        self.tell(f"Saved {os.path.basename(path)}")

    # ------------------------------------------------------------------------------------------------ results
    def _came(self, m):
        card = self.stage.card
        if "points" in m:
            was, self.trouble = self.trouble, ""
            self.frame, self.checked = m, False                      # the check comes after the shape
            if not self.draw.isActive():
                self.draw.start()
            if was and isinstance(card, PrintCard):
                card.refresh()
            return
        if m.get("rev", self.rev) < self.since:
            return                                                   # an answer to an older task
        if "sure" in m:
            self.checked = True
        elif "apart" in m:
            self.checked, self.trouble = True, "The material is too thin to join the grips. Add some."
        elif "blocked" in m:
            self.frame, self.trouble = None, m["blocked"]
            self.view.show_grown(None)
        elif "part" in m and self.view.alone:
            self.part = m["part"] or False
            self.view.show_part(m["part"], rests(self.scene, [(w["up"], name) for w, name in zip(self.part["ways"], ways_named(self.part).values())]) if self.part else ())
            self._lie()
        elif "print" in m and self.part:
            self.printed = m["print"]
            self.view.show_print(self.printed)
        elif "exported" in m:
            text = "Saved " + ", ".join(os.path.basename(p) for p in m["exported"])
            card.tell(text) if isinstance(card, PrintCard) else None
            self.tell(text)
        elif "failed" in m:
            if m.get("raw"):
                self.rough = m["failed"]
            else:
                card.tell(m["failed"]) if isinstance(card, PrintCard) else None
                self.tell(m["failed"])
        elif "error" in m:
            self.trouble = "The solver has stopped. Save the joint and start the program again." if m.get("fatal") else \
                "This could not be worked out. Undo the last change, or change something else."
            print(m["error"], file=sys.stderr) if sys.stderr else None
        if isinstance(card, PrintCard) and ("part" in m or "print" in m or self.stuck):
            card.refresh()
        self._report()

    def _draw(self):
        if self.frame is not None:
            rev = self.frame["rev"]
            self.holds = {k: v for k, v in self.holds.items() if k >= rev}
            self.view.show_grown(self.frame, self.holds.get(rev))
            self._report()

    def _state(self):
        """What the solver is at, and whether that needs the user."""
        m = self.frame
        if self.stuck:
            return self.stuck, True
        if m is None:
            return "Starting…" if self.rev < 2 else "Growing…", False
        if m["rev"] < self.born or not m["resting"]:
            return "Growing…", False
        limit = ""
        if self.scene.acting():
            limit = f"At least {amount(m['grown'])} cm³ is needed here" if m["starved"] else \
                f"Only {amount(max(m['cm3'] - m['kept'], 0))} cm³ fits here" if m["grown"] < 0.97 * self.scene.material else ""       # as the corner says
        if self.scene.fair and not self.rough and (not m["smooth"] or m["rev"] < self.since):
            return f"Smoothing… {limit}".strip(), False
        if self.scene.acting() and not self.checked:
            return f"Checking… {limit}".strip(), False
        return ". ".join(["Ready"] + [t for t in (limit or self.rough,) if t]), False

    def _report(self):
        """The large numbers in the corner of the view, and the state under it."""
        m, shown = self.frame, self.view.numbers
        shown.parts, shown.say = None, "" if self.scene.acting() or self.view.alone else "Drag the loaded beam\nto add a force"
        if m is not None:
            whole, grips = m["cm3"], m["kept"]
            shown.parts = [(f"{amount(v)} cm³", text, v) for v, text in ((whole, f"whole part, {amount(whole * PLA)} g of PLA"), (grips, "grips"),
                                                                         (max(whole - grips, 0), "material between them"))]
        self.view.setAccessibleDescription(". ".join([f"{value} {text}" for value, text, _ in shown.parts or ()] + ([shown.say] if shown.say else [])).replace("\n", " "))
        text, bad = self._state()
        if text != self.state.text():
            self.state.setText(text)
            self.state.setStyleSheet(f"font-size: 15px; font-weight: 600; color: {BAD if bad else INK}")
            self._announce(text)
        self.view.Render()

    def closeEvent(self, e):
        self._take()
        self.remember()
        if self.lock:
            self.lock.unlock()
        self.kept = None
        self.solver.close()
        self.view.Finalize()
        super().closeEvent(e)


def dress(app):
    """The same light look on every machine."""
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    p = QPalette(QColor("white"))
    for role, colour in ((QPalette.Window, "white"), (QPalette.Base, "white"), (QPalette.Button, "white"), (QPalette.WindowText, INK), (QPalette.Text, INK),
                         (QPalette.ButtonText, INK), (QPalette.Highlight, "#ffd590"), (QPalette.HighlightedText, INK), (QPalette.PlaceholderText, SOFT)):
        p.setColor(role, QColor(colour))
    app.setPalette(p)
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(SHEET)


def main(kept=None):
    """kept: where the joint waits for the next start, if not in the usual place."""
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("rwm.jointmaker")
    app = QApplication(sys.argv)
    app.setApplicationName("Joint Maker")
    dress(app)
    w = Window(kept or os.path.join(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation), "joint.json"))
    w.show()
    w.view.look(fly=False)
    sys.exit(app.exec())
