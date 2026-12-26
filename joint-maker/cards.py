"""The cards: small panels at the right edge of the view, each belongs to one thing. What is changed acts at once, closing keeps it."""
import os
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QFileDialog, QFrame, QLabel, QPushButton, QScrollArea, QToolButton, QVBoxLayout, QWidget
from drag import set_end, set_way, way_of
from look import Box, Check, Choice, Number, Scale, Ways, force_icon, layout_icon, row, style_icon, titled
from scene import LAYOUTS, LAYS, SCREWS, STYLES, Scene, arrange, orbiter, restyle, rotation, suggest, within
from view import HEAT

WIDTH = 348
GAP = 3.0                                                            # between the grips of a new joint, or its beams, mm
XYZ = {"X": "#bd2b27", "Y": "#2a7a27", "Z": "#2462c4"}               # as the arrows


def mpa(v):
    return f"{v:.2g} MPa" if v < 10 else f"{v:.0f} MPa"


class Card(QFrame):
    """thing: what it belongs to, as the view names it. single: all its changes are one step of undo."""
    thing, single = None, False

    def __init__(self, window, title):
        super().__init__(window.stage, objectName="card")
        self.win, self.pulls = window, []
        self.setAccessibleName(title)
        self.setFixedWidth(WIDTH)
        col = QVBoxLayout(self)
        col.setContentsMargins(1, 8, 1, 1)
        col.setSpacing(4)
        self.head = QLabel(title)
        self.head.setStyleSheet("font-size: 17px; font-weight: 600")
        self.shut = QToolButton(text="×", toolTip="Close (Esc)", accessibleName="Close", objectName="plain")
        self.shut.setStyleSheet("font-size: 26px; padding: 0 0 4px 0; min-width: 32px; min-height: 28px")
        self.shut.clicked.connect(window.close_card)
        head = row(self.head, self.shut, stretch=0)
        head.layout().setContentsMargins(17, 0, 8, 0)
        head.setFixedHeight(44)
        col.addWidget(head)
        self.area, self.body = QScrollArea(widgetResizable=True, frameShape=QFrame.NoFrame, focusPolicy=Qt.NoFocus), QWidget(objectName="body")
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.area.setWidget(self.body)
        self.body.installEventFilter(self)
        col.addWidget(self.area)
        self.rows = self._column(self.body, (17, 6, 17, 16))
        self.fill()
        self.refresh()

    scene = property(lambda s: s.win.scene)

    @staticmethod
    def _column(widget, margins=(0, 0, 0, 0)):
        v = QVBoxLayout(widget)
        v.setContentsMargins(*margins)
        v.setSpacing(9)
        return v

    def tall(self):
        """The height that shows everything."""
        inside = self.body.layout()
        self.body.setMinimumHeight(max(inside.totalHeightForWidth(WIDTH - 2), inside.totalSizeHint().height()))
        return self.area.y() + 2 + self.body.minimumHeight()

    def eventFilter(self, who, e):
        if e.type() == QEvent.LayoutRequest:                         # rows have appeared or gone
            self.win.stage.soon.start()
        return super().eventFilter(who, e)

    def fill(self):
        """Puts the rows in."""

    def fits(self):
        """Whether the thing is still what the card was made for."""
        return True

    def refresh(self):
        for pull in self.pulls:
            pull()

    def left(self):
        """The card is closing."""

    def add(self, widget):
        self.rows.addWidget(widget)
        return widget

    def put(self, do):
        """A change of the scene by a control of this card."""
        def told(*v):
            do(*v)
            self.win.touch()
        return told

    def number(self, name, lo, hi, unit, get, put, tip="", **how):
        w = self.add(Number(name, lo, hi, unit, self.put(put), **how))
        w.bar.sliderReleased.connect(self.win.remember)              # one move of it, one step of undo
        w.setToolTip(tip)
        self.pulls.append(lambda: w.show_value(get()))
        return w

    def choice(self, name, items, get, put, **how):
        w = Choice(name, items, self.put(put), **how)
        self.pulls.append(lambda: w.show_value(get()))
        self.add(titled(name, w))
        return w

    def typed(self, name, parts, unit, get, put, step=1.0, decimals=1, width=None):
        """Typed values after their name: get() gives them all, put(k, value) sets one. parts: a short word before each, with its colour."""
        made = [Box(f"{name} {part}".strip(), "", step=step, decimals=decimals) for part in parts]
        line = [QLabel(name)]
        line[0].setMinimumWidth(56)
        for (part, colour), b, k in zip(parts.items(), made, range(len(made))):
            b.valueChanged.connect(self.put(lambda v, k=k: put(k, v)))
            b.setAccessibleDescription({"mm": "millimetres", "°": "degrees"}.get(unit, ""))
            b.setStyleSheet("padding: 0 5px")
            b.setMinimumWidth(1)
            if width:
                b.setFixedWidth(width)
            line += [QLabel(f"<span style='color: {colour}; font-weight: 600'>{part}</span>")] if part else []
            line.append(b)
        line.append(QLabel(unit))
        line[-1].setFixedWidth(24)
        whole = self.add(row(*line))
        whole.layout().setSpacing(5)
        for n, w in enumerate(line):
            whole.layout().setStretch(n, int(isinstance(w, Box) and not width or n == 0 and bool(width)))

        def pull():
            for b, v in zip(made, get()):
                if abs(b.value() - v) > 0.4 * 10 ** -decimals:
                    b.blockSignals(True)
                    b.setValue(v)
                    b.blockSignals(False)
        self.pulls.append(pull)
        return whole

    def button(self, text, do, tip=""):
        return QPushButton(text, clicked=lambda: self.put(do)(), autoDefault=False, toolTip=tip)

    def note(self, text=""):
        w = self.add(QLabel(text, wordWrap=True))
        w.setStyleSheet("color: #4b5563")
        return w


def beam_rows(card, i, resize, name=""):
    """Shape and size; name: of the beam, where the card shows both."""
    beam = lambda: card.scene.beams[i]
    shape = Choice(f"{name or 'Beam'} shape", {True: "Round", False: "Square"}, card.put(lambda v: setattr(beam(), "round", v)))
    card.pulls.append(lambda: shape.show_value(beam().round))
    text = QLabel(name or "Shape")
    if name:
        text.setStyleSheet("font-weight: 600")
    card.add(row(text, shape))
    card.number("Size", 4, 120, "mm", lambda: beam().size, resize, step=0.5, decimals=1, log=True, spoken=f"Size of the {name.lower()}" if name else None)


class BeamCard(Card):
    def __init__(self, window, thing):
        self.thing, self.i, self.free, self.sized = thing, thing[1], window.scene.free, None
        super().__init__(window, window.view.title(thing))

    def fits(self):
        return self.free == self.scene.free

    def resize(self, v):
        """Always from the joint as it was before this change began, so that a slider moved to 60 and back to 30 ends where 30 typed would."""
        w = self.win
        if w.scene.to_json() != self.sized:                          # something else has changed since
            w.remember()
        w.scene = Scene.from_json(w.past[w.at][0]).resized(self.i, v)
        self.sized = w.scene.to_json()

    def fill(self):
        beam, i = lambda: self.scene.beams[self.i], self.i
        beam_rows(self, i, self.resize)
        if i == self.free:
            self.add(row(*(self.button(text, lambda t=t: self.win.add_load(t)) for text, t in (("Add a force", False), ("Add a torque", True)))))

            def place(k, v):
                s, p = self.scene, self.scene.place()                # the other five as they are, not as the boxes round them
                p[k] = v
                T = s.beams[s.fixed].pose
                s.put(T[:3, :3] @ p[:3] + T[:3, 3], T[:3, :3] @ rotation(*p[3:]))
            self.typed("Position", XYZ, "mm", lambda: self.scene.place()[:3], place)
            self.typed("Turn", XYZ, "°", lambda: self.scene.place()[3:], lambda k, v: place(k + 3, v), step=5)
        self.typed("Ends", {"from": "#4b5563", "to": "#4b5563"}, "mm", lambda: (beam().lo, beam().hi), lambda k, v: set_end(self.scene, i, (-1, 1)[k], v))
        self.add(self.button("Swap fixed and loaded", lambda: self.scene.swap(), "Hold this beam and load the other one" if i == self.free else "Load this beam and hold the other one"))


class GripCard(Card):
    def __init__(self, window, thing):
        self.thing, self.i = thing, thing[1]
        super().__init__(window, f"Grip on the {window.view.title(('beam', thing[1])).lower()}")

    def fill(self):
        beam = lambda: self.scene.beams[self.i]
        grip = lambda: beam().grip
        self.shape = beam().round

        def put(name):
            def set_(v):
                setattr(grip(), name, v)
                beam().hold()
            return set_

        def style(v):
            restyle(grip(), v)
            beam().hold()

        self.choice("Kind", STYLES, lambda: grip().style, style, icons={k: style_icon(k, beam().round) for k in STYLES})
        self.screws = self.choice("Screws", {k: k for k in SCREWS}, lambda: grip().bolt, put("bolt")).parentWidget()
        self.number("Wall", 1, 20, "mm", lambda: grip().wall, put("wall"), step=0.5, decimals=1, log=True)
        self.number("Length", 5, 400, "mm", lambda: grip().length, put("length"), step=0.5, decimals=1, log=True)
        self.typed("Place along the beam", {"": ""}, "mm", lambda: [grip().at], lambda _, v: put("at")(v), width=76)
        self.typed("Turn", {"": ""}, "°", lambda: [grip().turn], lambda _, v: put("turn")(v if abs(v) <= 180 else (v + 180) % 360 - 180), step=5, width=76)

    def fits(self):
        return self.shape == self.scene.beams[self.i].round          # the pictures show the beam

    def refresh(self):
        super().refresh()
        self.screws.setVisible(self.scene.beams[self.i].grip.style != "glue")


class ForceCard(Card):
    WAYS = {"one": "Straight", "cone": "Cone", "two": "Two cones", "any": "Any way"}

    def __init__(self, window, thing):
        self.thing, self.k, self.twist = thing, thing[1], window.scene.forces[thing[1]].twist
        window.choose(self.k)
        super().__init__(window, "Torque" if self.twist else "Force")

    force = property(lambda s: s.scene.forces[s.k])

    def fits(self):
        return self.k < len(self.scene.forces) and self.force.beam == self.scene.free and self.force.twist == self.twist

    def way(self):
        f = self.force
        return "any" if f.kind != "vector" and f.angle > 89.5 else "two" if f.kind == "both" else "cone" if f.spread else "one"

    def direct(self, way):
        f = self.force
        f.kind, f.angle = {"one": "vector", "two": "both"}.get(way, "cone"), 90.0 if way == "any" else f.angle if 1 <= f.angle < 89.5 else 30.0

    def fill(self):
        def remove():
            self.scene.forces.pop(self.k)
            self.win.close_card()

        def along(_, v):
            b = self.scene.beams[self.force.beam]
            self.force.at = [0, 0, within(v, b.lo, b.hi)]
        lo, hi, unit, digits = (0.01, 1000, "N·m", 2) if self.twist else (0.1, 5000, "N", 1)
        self.strength = self.number("Strength", lo, hi, unit, lambda: self.force.newtons, lambda v: setattr(self.force, "newtons", v), decimals=digits, log=True)
        if self.twist:
            self.add(row(self.button("Turn the other way", lambda: setattr(self.force, "dir", [0, 0, -self.force.dir[2]])), self.button("Remove", remove)))
            return
        self.choice("Directions", self.WAYS, self.way, self.direct, icons={k: force_icon(k) for k in self.WAYS})
        self.spread = self.number("Spread ±", 1, 89, "°", lambda: max(self.force.angle, 1), lambda v: setattr(self.force, "angle", v))
        self.typed("Direction", XYZ, "", lambda: way_of(self.scene, self.force), lambda k, v: set_way(self.scene, self.force, k, v), step=0.01, decimals=2)
        self.typed("Place along the beam", {"": ""}, "mm", lambda: [self.force.at[2]], along, width=76)
        self.add(self.button("Remove", remove))

    def refresh(self):
        if self.fits():
            s = self.scene
            self.strength.box.setSingleStep(1 if self.force.newtons >= 10 else 0.1 if self.force.newtons >= 1 or not self.twist else 0.01)
            super().refresh()
            if not self.twist:
                self.spread.setVisible(self.way() in ("cone", "two"))
            self.head.setText(s.named(self.k) if len(s.alike(self.k)) > 1 else "Torque" if self.twist else "Force")
            self.setAccessibleName(self.head.text())


class NewCard(Card):
    """A joint from nothing, live in the view. The beams keep their layout whatever changes; grips, force, material and voxels are the usual
    ones until they are changed in the view."""
    single = True

    def __init__(self, window):
        self.layout_ = "cross"
        scene = orbiter()
        for b in scene.beams:
            for k, v in suggest(b).items():
                setattr(b.grip, k, v)
        self._arrange(scene)
        window.scene, window.file = scene, [None]                    # Ctrl+S must not write over the old file
        super().__init__(window, "New joint")

    @staticmethod
    def _load(scene):
        """What can be changed in the view while this card is open."""
        f = scene.acting()[0]
        return scene.material, scene.voxel, f.newtons, f.dir, f.at

    def _arrange(self, scene):
        arrange(scene, self.layout_, GAP)
        scene.usual()
        self.laid = self._load(scene)

    def put(self, do):
        def told(*v):
            s = self.scene
            own = [a != b for a, b in zip(self._load(s), self.laid)]
            do(*v)
            material, voxel, newtons, way, (x, y, z) = self._load(s)
            self._arrange(s)
            f, b = s.acting()[0], s.beams[s.free]
            if own[0]:
                s.material = material
            if own[1]:
                s.voxel = voxel
            if own[2]:
                f.newtons = newtons
            if own[3]:
                f.dir = way
            if own[4]:                                               # a beam that now begins at the joint has the place on its other side
                f.at = [x, y, within(z if b.lo <= z <= b.hi else -z, b.lo, b.hi)]
            self.win.touch()
            self.win.view.look(fly=False)
        return told

    def fill(self):
        self.choice("Layout", LAYOUTS, lambda: self.layout_, lambda v: setattr(self, "layout_", v), icons={k: layout_icon(k, 46) for k in LAYOUTS}, columns=3, size=46)
        for i, name in ((self.scene.fixed, "Fixed beam"), (self.scene.free, "Loaded beam")):
            beam_rows(self, i, lambda v, i=i: self.scene.resize(i, v), name)


def ways_named(part):
    """The offered ways by their keys, as they are called."""
    return {w["key"]: LAYS[w["key"]] if len(part["ways"]) > 1 else "Best in both" for w in part["ways"]}


class PrintCard(Card):
    """The part alone on the printer's plate: how it lies there, and the file."""

    def __init__(self, window):
        super().__init__(window, "Get STL")

    def fill(self):
        self.ways = self.add(Ways(LAYS, self.put(self._lay)))
        self.warn = self.note()
        self.shows = []
        for text, name in (("Show where layers are pulled apart", "paint"), ("Show the supports", "prop")):
            w = self.add(Check(text))
            w.setChecked(getattr(self.win.view, name))
            w.toggled.connect(lambda on, name=name: self._show(name, on))
            self.shows.append(w)
        self.scale = Scale(HEAT)
        self.rows.insertWidget(self.rows.indexOf(self.shows[1]), self.scale)
        self.told = self.note()
        self.save = self.add(QPushButton(objectName="main", clicked=self._save))
        self.save.setStyleSheet("min-height: 42px; font-size: 15px")

    def _lay(self, key):
        """Another way. By hand it lies as it was turned last, at first as it does now."""
        if key == "hand" and not self.scene.hand:
            self.scene.hand = [float(v) for v in self.win.way()[1]]
        self.scene.lay = key

    def _show(self, name, on):
        setattr(self.win.view, name, on)
        self.win.view.dress()
        self.refresh()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self.win, "Save STL", f"{os.path.splitext(self.win.path or 'joint')[0]}.stl", "STL (*.stl)")
        if path:
            self.tell("Saving…")
            self.win.solver.send(export=path)

    def tell(self, text):
        self.told.setText(text)
        self.told.setVisible(bool(text))

    def refresh(self):
        super().refresh()
        stuck = self.win.stuck or ("" if self.scene.acting() else "Add a force first: the material grows to carry it.")
        part, lies = self.win.part, self.win.printed
        ready, laid = part is not None and not stuck, bool(part)
        on = self.win.focusWidget()
        if on and self.body.isAncestorOf(on) and (stuck or on is self.save and not ready):
            self.shut.setFocus()                                     # what the keyboard is on goes away: it must not land on New
        for w in (*self.shows, self.save):
            w.setVisible(not stuck)
        self.ways.setVisible(not stuck and part is not False)
        ways = {w["key"]: w for w in part["ways"]} if laid else {}
        for key, w in self.ways.rows.items():
            w.setVisible(key in ways or key == "hand" or not laid)
        self.ways.rows["strong"].setText(ways_named(part)["strong"] if laid else LAYS["strong"])
        ways["hand"] = lies["hand"] if lies and self.scene.hand else None
        for key, w in self.ways.rows.items():
            if d := ways.get(key):
                w.show_value(1 / d["worse"], d["support"], part["most"])
            else:
                w.show_value(None, 0, 1, "Turn its rings" if key == "hand" and not self.scene.hand else "…")
        key = self.win.way()[0] if laid else None
        self.ways.show_value(key)
        for w in self.ways.rows.values():
            w.setEnabled(laid)
        edge = bool(ways.get(key)) and not ways[key]["flat"]
        self.warn.setText("It stands on an edge this way. Give it a brim." if edge else "")
        self.warn.setVisible(edge and not stuck)
        self.save.setText("Save STL…" if ready else "Getting ready…")
        self.save.setEnabled(ready)
        self.scale.setVisible(self.shows[0].isChecked() and laid and not stuck)
        self.scale.most = mpa(part["warm"]) if laid else ""
        self.scale.update()
        if stuck:
            self.tell(stuck)
        elif part is False:
            self.tell("The best way to lay it could not be found. The file will lie as it is.")
        elif not ready or not self.told.text():
            self.tell("The loose caps are saved as files of their own." if any(b.grip.style == "halves" for b in self.scene.beams) else "")

    def left(self):
        self.win.leave_print()


class HelpCard(Card):
    TEXT = (("In the view", (("Drag the loaded beam", "pulls a force out of it"), ("Drag a force", "aims it"), ("Drag a grip", "slides it"),
                             ("Drag the end of a grip", "changes its length"), ("Click anything", "opens its card"), ("Add a torque", "on the loaded beam's card"), ("Several loads", "act together"),
                             ("Drag the background", "turns the view"), ("Middle button", "moves the view"), ("Wheel", "zooms"), ("Shift + wheel", "more or less material"))),
            ("On a beam or a grip, once it is clicked", (("Arrows, rings", "move it, turn it"), ("Ball", "moves it freely"), ("Cubes", "change a size"))),
            ("On a force, once it is clicked", (("Arrow", "moves it along the beam"), ("Rings", "turn it"))),
            ("On the part in Get STL", (("Rings", "turn it on the plate"),)),
            ("While dragging", (("Alt", "a force does not snap to the axes"), ("Ctrl", "goes by steps, turns by 15°"))),
            ("Under the view", (("Voxel", "size of the cubes it grows from"), ("Cubes", "shows them"), ("Rounding", "radius at the grips, 0: as it grew"))),
            ("Keys", (("Tab, Enter", "next name, open it"), ("Arrows, + −", "turn the view, zoom"), ("Esc", "gives up a drag, closes the card"), ("Ctrl + Shift + S", "saves under a new name"))))

    def __init__(self, window):
        super().__init__(window, "Help")

    def fill(self):
        for title, lines in self.TEXT:
            text = "".join(f"<tr><td style='padding: 0 14px 2px 0'><b>{a}</b></td><td>{b}</td></tr>" for a, b in lines)
            self.add(titled(title, QLabel(f"<table cellspacing=0>{text}</table>")))
