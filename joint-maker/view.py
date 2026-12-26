"""The 3D view: draws the scene with its numbers and names, and turns the mouse into changes of it.

A gesture means one thing wherever it is made. Dragging the loaded beam pulls a force out of it, dragging a grip slides it, near its end
sets its length, dragging a force aims it; anywhere else it turns the camera. A click opens the card of the thing, and handles come up on a
beam and on a grip. Middle button moves the camera, the wheel zooms, with Shift it changes the amount of material.
"""
from copy import deepcopy
from dataclasses import replace
import numpy as np
from PySide6.QtCore import QTimer, QVariantAnimation, Qt, Signal
import vtkmodules.vtkInteractionStyle                                # noqa: F401  registers the styles
import vtkmodules.vtkRenderingOpenGL2                                # noqa: F401  registers the renderer
from scipy.spatial.transform import Rotation, Slerp
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkLookupTable
from vtkmodules.vtkCommonDataModel import vtkCellArray
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkLightKit, vtkRenderer
import drag
import plate
import solids
from glyphs import Glyph
from handles import Sight, box, handles_of, under
from labels import Letter, Numbers, Tag, Tip
from parts import EDGE, Skin, Solid, actor, along, arrow, bent, cap, cubes, holds_of, matrix, polydata, sharp
from scene import pose, within
from twist import along_bend, bend_of, wind

FREE, HELD, GRIP, SCREW, GROWN = (0.78, 0.81, 0.84), (0.47, 0.51, 0.56), (0.70, 0.74, 0.78), (0.27, 0.29, 0.32), (0.96, 0.58, 0.0)
AXES, FORCE, PLATE, PROP = ((0.84, 0.22, 0.20), (0.22, 0.58, 0.20), (0.16, 0.42, 0.82)), (0.78, 0.08, 0.14), (0.52, 0.57, 0.63), (0.35, 0.62, 0.84)
HAND, HOT = (1.0, 0.86, 0.29), (1.0, 1.0, 1.0)                       # of a handle that is on no axis, and of the one under the mouse
HEAT = [(0, (0.80, 0.83, 0.86)), (0.35, (0.98, 0.86, 0.45)), (0.7, (0.95, 0.45, 0.12)), (1, (0.70, 0.04, 0.10))]
LOOKS = "move", "turn", "size", "free"                              # of the handles
STILL, PULL = 4, 8                 # pixels the mouse may move between press and release for a click; a force starts from one, so there more
REACH = 7                          # how far beside a handle the mouse still takes it, pixels
ANGLE = 28                         # of the camera


class View(QVTKRenderWindowInteractor):
    began = Signal()                                                 # a drag is about to change something
    changed = Signal()                                               # scene and active have something new, the drag goes on
    finished = Signal()                                              # the drag is over
    clicked = Signal(object)                                         # a thing: ("beam" | "grip" | "force", index), or None
    material = Signal(int)                                           # Shift and the wheel: so many steps more
    hint = Signal(str)
    settled = Signal()                                               # the names have new places

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene, self.active = None, 0
        self.drag = self.before = self.last = None                   # what a move of the mouse does, the joint before it, the hand as it was last
        self.down = self.held = None                                 # what a click opens where the button went down; the handle there
        self.pressed = self.moved = self.going = False               # a button is down; the mouse has moved since; and drags something
        self.along, self.later = False, None                         # what grew goes along with the hand; what waits until the button comes up
        self.hot = self.focus = self.selected = None                 # the thing under the mouse, under the keyboard, with an open card
        self.hand = None                                             # the handle under the mouse
        self.handles, self.glyphs = [], {}
        self.stood = None                                            # of what and from where that was
        self.card = None                                             # what a card covers: rectangle in pixels, from the lower left corner
        self.setFocusPolicy(Qt.ClickFocus)
        self.setAccessibleName("3D view of the joint")
        win = self.GetRenderWindow()
        win.SetNumberOfLayers(3)
        win.SetMultiSamples(8)
        self.ren, self.top, self.over = (vtkRenderer() for _ in range(3))      # forces and numbers are drawn over the solids, handles and names over all
        self.ren.SetBackground(0.80, 0.83, 0.86)
        self.ren.SetBackground2(0.95, 0.96, 0.97)
        self.ren.GradientBackgroundOn()
        win.AddRenderer(self.ren)
        for n, r in ((1, self.top), (2, self.over)):
            r.SetLayer(n)
            r.InteractiveOff()
            r.SetActiveCamera(self.ren.GetActiveCamera())
            win.AddRenderer(r)
        self.lights = vtkLightKit()
        self.lights.SetKeyLightIntensity(0.8)
        self.lights.SetKeyToFillRatio(2.0)
        self.lights.SetKeyToHeadRatio(2.2)
        for r in (self.ren, self.over):
            self.lights.AddLightsToRenderer(r)
        self.beams = [Solid(self.ren, FREE) for _ in (0, 1)]
        self.grips = [Solid(self.ren, GRIP) for _ in (0, 1)]
        self.screws = [Solid(self.ren, SCREW, lines=False) for _ in (0, 1)]
        self.skin, self.painted = Skin(self.ren, GROWN), actor(self.ren, (1, 1, 1))
        self.grown = self.skin.actor
        self.plate, self.lattice = actor(self.ren, PLATE, 0.45), actor(self.ren, (0.36, 0.41, 0.47), 0.7, flat=True)
        self.lattice.GetProperty().SetRepresentationToWireframe()
        self.props = actor(self.ren, PROP)                           # the supports
        self.props.GetProperty().SetAmbient(0.35)
        for a in (self.painted, self.plate, self.lattice, self.props):
            a.VisibilityOff()
        self._make_plate()
        self.heat = vtkLookupTable()
        self.heat.SetNumberOfTableValues(256)
        for k in range(256):
            self.heat.SetTableValue(k, *(np.interp(k / 255, [at for at, _ in HEAT], [c[i] for _, c in HEAT]) for i in range(3)), 1)
        self.heat.Build()
        self.shape, self.cubes = (None, None), False                 # the last one, and where the grips were then; shown as cubes
        self.part = self.bed = None                                  # the part for the plate; where that is: its axes, its origin, the size of the part on it
        self.alone, self.paint, self.prop = False, True, True        # the part without beams and forces; in the colours of the pull; with its supports
        self.stale = True                                            # the colours and the supports are of an older shape
        self.rests, self.rings = [], []                              # the ways the hand finds a rest in; its rings, in the frame of the plate
        self.forces = []
        self.numbers, self.tags, self.letters, self.tip = Numbers(self.top), [], [Letter(self.over, a, c) for a, c in zip("XYZ", AXES)], Tip(self.over)
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.004)
        self.picker.PickFromListOn()
        self.picker.AddLocator(self.skin.locator)
        style = vtkInteractorStyleTrackballCamera()
        self.SetInteractorStyle(style)
        style.AddObserver("LeftButtonPressEvent", self._press)
        style.AddObserver("LeftButtonReleaseEvent", self._release)
        style.AddObserver("MouseMoveEvent", self._move)
        style.AddObserver("RightButtonPressEvent", self._right)
        style.AddObserver("RightButtonReleaseEvent", self._right_up)
        self.style_ = style
        self.ren.AddObserver("StartEvent", self._prepare)
        self.flight = QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=220)
        self.flight.valueChanged.connect(self._fly)
        self.tip_over = QVariantAnimation(self, startValue=0.0, endValue=1.0, duration=380)
        self.tip_over.valueChanged.connect(lambda t: self.put(self.over_(t * t * (3 - 2 * t)).as_matrix()))
        self.tip_over.finished.connect(self._in_sight)
        self.rest = QTimer(self, singleShot=True, interval=120)
        self.rest.timeout.connect(self._rest)

    def _getPixelRatio(self):                                        # VTK asks the screen that the mouse is on, which may be another one
        return self.devicePixelRatioF()

    # ------------------------------------------------------------------------------------------------ drawing
    def show_scene(self, scene, active):
        self.along = self.along and (self.drag is not None or not self._moved(scene))       # undo and typed values: nothing to go along with
        self.scene, self.active = scene, active
        for i, b in enumerate(scene.beams):
            g = b.grip
            size = (b.round, b.size, g.length, g.style, g.wall, g.bolt, g.pitch)
            self.beams[i].shape((b.round, b.size, b.lo, b.hi), lambda: solids.beam(b))
            self.beams[i].faces.GetProperty().SetColor(*(HELD if i == scene.fixed else FREE))
            self.beams[i].place(b.pose)
            base = self.alone and g.style == "halves"                # the cap is printed by itself
            self.grips[i].shape((*size, base), lambda: solids.grip(b).trim_by_plane((-1, 0, 0), 0) if base else solids.grip(b))
            if g.style != "glue":
                self.screws[i].shape(size, lambda: solids.screws(b))
            for s in (self.grips[i], self.screws[i]):
                s.place(b.frame())
        self._draw_forces()
        self.dress()

    def dress(self):
        """Which parts are drawn, and how."""
        s, down = self.scene, self.alone and self.bed is not None
        paint = down and self.paint and not self.stale
        for i, b in enumerate(s.beams):
            self.beams[i].show(not self.alone)
            self.grips[i].show(not paint)
            self.screws[i].show(not self.alone and b.grip.style != "glue")
        self.grown.SetVisibility(self.skin.known and not paint)
        self.painted.SetVisibility(paint)
        self.plate.SetVisibility(down)
        self.lattice.SetVisibility(down)
        self.props.SetVisibility(down and self.prop and not self.stale)
        for i, (shaft, cone, bow) in enumerate(self.forces):
            on = not self.alone and i < len(s.forces) and s.forces[i].beam == s.free
            shaft.show(on and not s.forces[i].twist)
            bow.show(on and s.forces[i].twist)
            cone.SetVisibility(on and s.forces[i].spread > 0)
        lit = (self.hot, self.focus, self.selected)
        for i in (0, 1):
            self.beams[i].light(("beam", i) in lit)
            self.grips[i].light(("grip", i) in lit)
        for i, (shaft, _, bow) in enumerate(self.forces):
            shaft.light(("force", i) in lit)
            bow.light(("force", i) in lit)
        self.Render()

    def _draw_forces(self):
        s, u = self.scene, self.scene.unit
        while len(self.forces) < len(s.forces):
            # a torque is among the solids: its beam hides the half behind it, else it would not seem to go round
            self.forces.append((Solid(self.top, FORCE, lines=False), actor(self.top, FORCE, 0.22), Solid(self.ren, FORCE, lines=False)))
        T = s.beams[s.free].pose
        for f, (shaft, cone, _) in zip(s.forces, self.forces):
            if f.twist:
                continue
            length = drag.drawn(s)
            both = f.kind == "both"
            shaft.shape((round(length, 2), u, both), lambda: arrow(length, 1.5 * u) + arrow(length, 1.5 * u).mirror((0, 0, 1)) if both else arrow(length, 1.5 * u))
            at = pose(T[:3, :3] @ f.at + T[:3, 3], T[:3, :3] @ along(f.dir))
            shaft.place(at)
            if f.spread:
                solid = cap(length * 0.92, max(f.spread, 2.0))
                if both:
                    solid += solid.mirror((0, 0, 1))
                cone.GetMapper().SetInputData(polydata(*solids.arrays(solid)))
                cone.SetUserMatrix(matrix(at))

    def show_grown(self, frame, holds=None):
        """holds: where the grips were when this shape was made."""
        self.shape = frame, holds
        self.along = self.along and self.pressed                     # the hand may be farther already
        self.wear()

    def wear(self):
        """What has grown as its surface, or as the cubes it is worked out on. What goes on the plate is the surface."""
        frame, holds = self.shape
        self.skin.show(cubes(frame["cells"]) if frame and self.cubes and not self.alone else frame, holds)
        self.dress()

    # ------------------------------------------------------------------------------------------------ the part on the plate
    def _make_plate(self):
        """A square of lines, two wide, in the frame of the plate, just under what stands on it."""
        n = 10
        t = np.linspace(-1, 1, n + 1)
        x, z = (k.ravel() for k in np.meshgrid(t, t, indexing="ij"))
        g = np.stack([x, 0 * x, z], 1)
        a = np.array([i * (n + 1) + j for i in range(n) for j in range(n)])
        self.plate.GetMapper().SetInputData(polydata(g, np.concatenate([np.stack([a, a + n + 2, a + n + 1], 1), np.stack([a, a + 1, a + n + 2], 1)])))
        quads, lines = polydata(g, np.zeros((0, 3), int)), vtkCellArray()
        for i in range(n + 1):
            for ends in ((i * (n + 1), i * (n + 1) + n), (i, n * (n + 1) + i)):
                lines.InsertNextCell(2, ends)
        quads.SetLines(lines)
        self.lattice.GetMapper().SetInputData(quads)

    def show_part(self, part, rests=()):
        """What is to be printed, for the plate, and the ways it rests in; None: not known, or not any more."""
        self.part, self.rests, self.stale = part, rests, True
        if part is None:
            self.bed = None
        else:
            d = polydata(part["points"], part["triangles"])
            d.GetPointData().SetScalars(numpy_to_vtk(np.arange(len(part["points"]), dtype=np.int32), deep=True))
            self.shards = sharp(d, 40)                               # where its faces meet a point has become several: which one they all were
            self.whose = vtk_to_numpy(self.shards.GetPointData().GetScalars()).copy()
            p = self.painted.GetMapper()
            p.SetInputData(self.shards)
            p.ScalarVisibilityOn()
            p.SetLookupTable(self.heat)
            p.SetScalarRange(0, part["warm"])
            if self.bed:
                self.put(self.bed[0])                                # another shape stands elsewhere
        self.dress()

    def show_print(self, m):
        """What the way it lies does to it: the pull between its layers, and its supports."""
        self.stale = False
        self.shards.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(m["pull"][self.whose], np.float32), deep=True))
        self.shards.Modified()
        top, long, wide = m["pillars"][:, None, :3], m["pillars"][:, 3], 0.3 * m["pillars"][:, 4, None]
        x, y, z = plate.axes_of(np.array(m["up"])).T
        ring = np.stack([(i * wide) * x + (j * wide) * z for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1)
        v = np.concatenate([top + ring, top + ring - long[:, None, None] * y], 1).reshape(-1, 3)
        side = np.array([[i, (i + 1) % 4, i + 4] for i in range(4)] + [[(i + 1) % 4, (i + 1) % 4 + 4, i + 4] for i in range(4)])
        self.props.GetMapper().SetInputData(polydata(v, (side + 8 * np.arange(len(top))[:, None, None]).reshape(-1, 3)))
        self.dress()

    def put(self, M):
        """Stands the part on the plate whose axes these are. To the eye the plate stays: the camera goes with it."""
        (c, size), before = plate.stand(self.part["hull"], M), self.bed
        self.bed = M, c, size
        wide = 0.55 * np.linalg.norm(np.ptp(self.part["hull"], axis=0)) + 4 * self.scene.unit       # for any way it may lie
        T = pose(c - 0.02 * self.scene.unit * M[:, 1], M @ np.diag([wide, 1, wide]))
        for a in (self.plate, self.lattice):
            a.SetUserMatrix(matrix(T))
        if before:
            (R, focal, far, centre), turn = self._camera(), M @ before[0].T
            self._put_camera(turn @ R, c + turn @ (focal - before[1]), far, centre)

    def lay(self, up, fly=True):
        """Lays the part another way: the plate turns under it as little as it may."""
        self.tip_over.stop()
        M = self.bed[0]
        if M[:, 1] @ up > 1 - 1e-9:
            return
        to = plate.tilted(M[:, 1], up) @ M
        if self.flight.state() == QVariantAnimation.Running:         # one camera, one flight
            self.flight.stop()
            self._put_camera(*self.goal)
        if fly:
            self.over_ = Slerp([0, 1], Rotation.from_matrix([M, to]))
            self.tip_over.start()
        else:
            self.put(to)

    def _in_sight(self):
        """The camera steps back if the part reaches out of the view."""
        R, _, far, centre = self.aim()
        focal, most = self._fit(R, centre)
        if most > 1.12 * far:
            self.go(focal=focal, far=most)

    def _on_plate(self, ray):
        """A ray in the frame of the plate."""
        M, c, _ = self.bed
        return (ray[0] - c) @ M, ray[1] @ M

    def _place_rings(self):
        """The rings round the part. While one is dragged it stays where it was."""
        M, c, size = self.bed
        if not (self.going and self.held):
            cam, (_, H), k = self.ren.GetActiveCamera(), self.GetRenderWindow().GetSize(), self.devicePixelRatioF()
            eye, ahead = (np.array(cam.GetPosition()) - c) @ M, -self._facing() @ M
            mm = lambda p: (p - eye) @ ahead * 2 * np.tan(np.radians(cam.GetViewAngle() / 2)) * k / H
            self.rings = plate.rings(size, eye, mm)
        out = [replace(h, at=c + M @ h.at, way=M @ h.way, about=M @ h.about, drag=lambda ray, h=h: h.drag(M, self.rests, self._on_plate(ray))) for h in self.rings]
        return [h for h in out if not (self.going and self.held) or h.key == self.held.key]

    def _tilt(self, ray):
        """A handle of the part is taken: what a move of the hand does."""
        go = self.held.drag(ray)

        def move(_, hand):
            found = go(self._on_plate(hand.ray), hand.alt, hand.ctrl)
            if found is None:
                return None
            self.scene.lay, self.scene.hand = "hand", [float(v) for v in found[0][:, 1]]
            self.put(found[0])
            return found[1]
        return move

    def _prepare(self, *_):
        """Before every picture: what keeps its size or its place on the screen."""
        if self.scene is None:
            return
        W, H = self.GetRenderWindow().GetSize()
        self.numbers.lay(self.card[0] if self.card else W, H, self.devicePixelRatioF())
        eye = np.array(self.ren.GetActiveCamera().GetPosition())
        for f, (_, _, bow) in zip(self.scene.forces, self.forces):   # a torque turns round its beam to where it is seen
            if f.twist and f.beam == self.scene.free:
                b, thick = bend_of(self.scene, f, eye), 1.5 * self.scene.unit
                bow.shape((round(b.radius, 2), round(b.sweep, 1), round(thick, 3)), lambda: bent(b.radius, b.sweep, thick))
                bow.place(pose(b.centre, np.stack([b.start, np.cross(b.axis, b.start), b.axis], 1)))
        self.skin.stretch(holds_of(self.scene) if self.along else None)
        self._place_handles()
        self._name()
        # the camera's range is that of the solids: a handle or a force that reaches out of them must not be cut off
        p = [q for h in self.handles for q in (h.at, h.at + h.way * h.long * h.mm)] + [q for f in self.scene.acting() for q in self._load(f, 4)]
        if p:
            cam = self.ren.GetActiveCamera()
            far, (lo, hi) = (p - eye) @ -self._facing(), cam.GetClippingRange()
            hi = max(hi, 1.1 * far.max())
            cam.SetClippingRange(max(min(lo, 0.8 * far.min()), hi / 1000), hi)

    # ------------------------------------------------------------------------------------------------ handles
    def open(self, thing):
        """A card is open for this thing: it stands out and has its handles."""
        self.selected, self.hand = thing, None

    def _place_handles(self):
        self.handles, k, (W, H) = [], self.devicePixelRatioF(), self.GetRenderWindow().GetSize()
        if self.alone:
            self.handles = self._place_rings() if self.bed else []
        elif self.selected:
            # what is left of the view beside the numbers, or under them, and beside the card
            x0, y0, x1, _ = self.numbers.rect
            free = (16 * k + (0 if self.numbers.flat else 0.8 * (x1 - x0)), 14 * k, (self.card[0] if self.card else W) - 16 * k, (y0 if self.numbers.flat else H) - 14 * k)
            cam = self.ren.GetActiveCamera()

            def room(p, way):
                (a, b), _ = self._px([p, p + way])
                d = b - a
                far = [((free[n + 2] if d[n] > 0 else free[n]) - a[n]) / d[n] for n in (0, 1) if abs(d[n]) > 1e-6]
                return np.linalg.norm(d) * max(min(far), 0) / k if far else np.inf
            size = within(min(free[2] - free[0], free[3] - free[1]) / k / 440, 0.7, 1)       # smaller where little of the view is free
            sight = Sight(np.array(cam.GetPosition()), -self._facing(), 2 * np.tan(np.radians(cam.GetViewAngle() / 2)) * k / H * size, lambda p, way: room(p, way) / size)
            taken = self.held if self.going else None
            self.handles = [h for h in handles_of(self.scene, *self.selected, sight, taken) if not taken or h.key == taken.key]
        for g in self.glyphs.values():
            g.show(False)
        for a in self.letters:
            a.show(False)
        for h in self.handles:                                       # while one is dragged the others are out of the way
            if h.key not in self.glyphs:
                self.glyphs[h.key] = Glyph(self.over, EDGE)
            self.glyphs[h.key].set(h, HOT if h.key == self.hand else HAND if h.axis is None else AXES[h.axis])
            if h.look == "move" and h.axis is not None:
                self.letters[h.axis].lay(self._px(h.at + h.way * (h.long + 14) * h.mm)[0][0], k)

    def _rest(self):
        """Nothing has moved for a while."""
        if not self.pressed and not self.style_.GetState():
            stand = self.ren.GetActiveCamera().GetPosition(), repr([(b.pose, b.lo, b.hi, b.size, b.grip) for b in self.scene.beams])
            if self.hand and stand != self.stood:                    # the handle that was under the mouse may have gone from there
                self.stood = stand
                self._hover()
        self.settled.emit()

    # ------------------------------------------------------------------------------------------------ names on the things
    def things(self):
        """Everything with a name, the most important first."""
        s = self.scene
        return [("force", k) for k, f in enumerate(s.forces) if f.beam == s.free] + [("beam", s.free), ("grip", s.free), ("grip", s.fixed), ("beam", s.fixed)]

    def title(self, thing):
        kind, i = thing
        if kind == "force":
            return self.scene.named(i)
        return "Part" if kind == "part" else "Grip" if kind == "grip" else "Fixed beam" if i == self.scene.fixed else "Loaded beam"

    def _px(self, p):
        """World points -> pixels from the lower left corner, and pixels per millimetre there."""
        cam, (W, H) = self.ren.GetActiveCamera(), self.GetRenderWindow().GetSize()
        M = cam.GetCompositeProjectionTransformMatrix(W / max(H, 1), -1, 1)
        q = np.c_[np.atleast_2d(p), np.ones(len(np.atleast_2d(p)))] @ np.array([[M.GetElement(i, j) for j in range(4)] for i in range(4)]).T
        w = np.maximum(q[:, 3], 1e-6)
        return (q[:, :2] / w[:, None] + 1) / 2 * (W, H), H / 2 / np.tan(np.radians(cam.GetViewAngle() / 2)) / w

    def _load(self, f, n=9):
        """Points along the arrow of a force or a torque."""
        if f.twist:
            b = bend_of(self.scene, f, np.array(self.ren.GetActiveCamera().GetPosition()))
            return along_bend(b, np.linspace(0, b.sweep, n))
        T, d = self.scene.beams[f.beam].pose, np.array(f.dir) / np.linalg.norm(f.dir)
        return T[:3, 3] + (np.array(f.at) + np.linspace(0, drag.drawn(self.scene), n)[:, None] * d) @ T[:3, :3].T

    def _name(self):
        """Put the names beside their things, where they hide the least and never each other or the numbers."""
        things = [] if self.alone else self.things()
        while len(self.tags) < len(things):
            self.tags.append(Tag(self.over))
            self.tip.lift()
        for t in self.tags[len(things):]:
            t.show(False)
        if not things:
            return
        s, k, (W, H) = self.scene, self.devicePixelRatioF(), self.GetRenderWindow().GetSize()
        crowd, near = [], []                                         # points that a name should not hide, and how far around them
        for b in s.beams:
            p, scale = self._px(b.pose[:3, 3] + np.linspace(b.lo, b.hi, 30)[:, None] * b.pose[:3, 2])
            crowd.append(p)
            near.append(scale * b.size / 2)
            c = b.corners()
            sides = np.array([c[4] - c[0], c[2] - c[0], c[1] - c[0]])
            p, scale = self._px(c[0] + np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 3), -1).reshape(-1, 3) @ sides)
            crowd.append(p)
            near.append(scale * np.linalg.norm(sides, axis=1).max() / 8)
        for f in s.acting():
            crowd.append(self._px(self._load(f, 18))[0])
            near.append(np.full(18, 7.0 * k))
        crowd, near = np.concatenate(crowd), np.concatenate(near)
        taken = [self.numbers.rect] + ([self.card] if self.card else []) + [box(h, self._px, 2 * k) for h in self.handles] + [a.rect for a in self.letters]
        pulled = ("force", self.active) if self.going and self.down and self.down[0] == "force" else None
        moving = self.going or self.style_.GetState() != 0
        for tag, thing in zip(self.tags, things):
            if thing == self.selected and thing not in (self.focus, pulled):       # the card says what it is, and its handles need the place
                tag.thing = thing
                tag.show(False)
                continue
            tag.slot = tag.slot if tag.thing == thing else None
            tag.write(thing, self.title(thing), "focus" if thing == self.focus else "open" if thing == self.selected else "hot" if thing in (self.hot, pulled) else "", k)
            half, anchor = np.array(tag.size) / 2, None
            reach = lambda d: np.abs(d) @ half + 7 * k               # how far off a name of this size stands in direction d
            kind, i = thing
            if kind == "beam":
                b, g = s.beams[i], s.beams[i].grip
                t = np.concatenate([a + np.linspace(0.25, 0.85, 7) * (e - a) for a, e in ((g.at - g.length / 2, b.lo), (g.at + g.length / 2, b.hi))])
                p, scale = self._px(b.pose[:3, 3] + t[:, None] * b.pose[:3, 2])
                d = self._px(b.pose[:3, 3] + (t + 1)[:, None] * b.pose[:3, 2])[0] - p
                d = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
                out = (scale * b.size / 2 + reach(d))[:, None] * d
                at, price = np.concatenate([p + out, p - out]), np.tile(np.tile(np.linspace(0, 1, 7), 2), 2)
            elif kind == "grip":
                (anchor,), (scale,) = self._px(self._face(i))
                a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                d = np.stack([np.cos(a), np.sin(a)], 1)
                far = np.array([46.0, 80, 115, 150])[:, None] * k + 0.4 * scale * s.beams[i].outer
                at = (anchor + (far + reach(d))[..., None] * d).reshape(-1, 2)
                price = np.repeat(np.arange(4.0), 24)
            elif s.forces[i].twist:                                  # beside its head, or as near to that as there is place
                p, a = self._px(self._load(s.forces[i]))[0][::-1], np.linspace(0, 2 * np.pi, 16, endpoint=False)
                d = np.stack([np.cos(a), np.sin(a)], 1)
                at, price = (p[:, None] + (6 * k + reach(d))[:, None] * d).reshape(-1, 2), np.repeat(np.arange(9) * 0.4, 16)
            else:
                p = self._px(self._load(s.forces[i]))[0]
                d = p[-1] - p[0]
                d = d / max(np.linalg.norm(d), 1e-6)
                q = np.array([-d[1], d[0]])
                at = np.array([p[-1] + d * reach(d), p[-1] + q * reach(q), p[-1] - q * reach(q), p[4] + q * reach(q), p[4] - q * reach(q)])
                price = np.array([0, 1, 1, 1.5, 1.5])
            hidden = (np.abs(at[:, None] - crowd[None]) < half + near[:, None]).all(-1).sum(-1).astype(float)
            if anchor is not None:                                   # the line should not run through another name
                way = at[:, None] + np.linspace(0.2, 1, 9)[:, None] * (anchor - at)[:, None]
                for x0, y0, x1, y1 in taken:
                    hidden += 3 * ((way > (x0, y0)) & (way < (x1, y1))).all(-1).any(-1)
            inside = (at > half + 6 * k).all(1) & (at < (W, H) - half - 6 * k).all(1)
            tag.lay(at, np.where(inside, price + 1.5 * hidden, np.inf), taken, anchor)
            dim = 0.35 if moving and thing != pulled else 1.0
            tag.actor.GetProperty().SetOpacity(dim)
            tag.line.GetProperty().SetOpacity(dim)
            taken.append(tag.rect)
        self.rest.start()

    def _face(self, i):
        """A spot on the side of a grip that is seen best, away from the other grip, where little grows. At its ends the beam runs through."""
        c = self.scene.beams[i].corners()
        mid = c.mean(0)
        away = mid - self.scene.beams[1 - i].corners().mean(0)
        away /= max(np.linalg.norm(away), 1e-9)
        half = np.array([c[4] - c[0], c[2] - c[0]]) / 2               # across the grip, to the middles of its sides
        n = half / np.linalg.norm(half, axis=1)[:, None]
        fit = [(sign * n[a] @ (self._facing() + 0.5 * away), sign, a) for a in (0, 1) for sign in (-1, 1)]
        _, sign, a = max(fit)
        return mid + sign * half[a] + 0.65 * (n[1 - a] @ away) * half[1 - a]

    # ------------------------------------------------------------------------------------------------ camera
    def _camera(self):
        """Its axes (right, up, towards the viewer), what it looks at, from how far, and how far that is left of the middle and below it."""
        cam = self.ren.GetActiveCamera()
        cam.OrthogonalizeViewUp()
        up, back = np.array(cam.GetViewUp()), self._facing()
        return np.stack([np.cross(up, back), up, back], 1), np.array(cam.GetFocalPoint()), cam.GetDistance(), np.array(cam.GetWindowCenter())

    def aim(self):
        """Where the camera is, or where it is on its way to."""
        return self.goal if self.flight.state() == QVariantAnimation.Running else self._camera()

    def _put_camera(self, R, focal, far, centre):
        cam = self.ren.GetActiveCamera()
        cam.SetViewAngle(ANGLE)
        cam.SetFocalPoint(*focal)
        cam.SetPosition(*(focal + R[:, 2] * far))
        cam.SetViewUp(*R[:, 1])
        cam.SetWindowCenter(*centre)
        self.ren.ResetCameraClippingRange()
        self.Render()

    def go(self, R=None, focal=None, far=None, centre=None, fly=True):
        """Move the camera; what is not given stays."""
        self.goal = tuple(a if b is None else b for a, b in zip(self.aim(), (R, focal, far, centre)))
        self.flight.stop()
        if fly:
            self.origin = self._camera()
            self.turning = Slerp([0, 1], Rotation.from_matrix([self.origin[0], self.goal[0]]))
            self.flight.start()
        else:
            self._put_camera(*self.goal)

    def _fly(self, t):
        t = t * t * (3 - 2 * t)
        self._put_camera(self.turning(t).as_matrix(), *(a + (b - a) * t for a, b in zip(self.origin[1:], self.goal[1:])))

    def look(self, direction=(-0.62, 0.42, 0.66), up=(0, 1, 0), fly=True):
        """Look at the joint and its forces, or at the part alone, from this side."""
        self.tip_over.stop()
        if self.pressed:
            self.later = lambda: self.look(direction, up, fly)
            return
        back = np.array(direction) / np.linalg.norm(direction)
        right = np.cross(up, back)
        right /= np.linalg.norm(right)
        R, taken = np.stack([right, np.cross(back, right), back], 1), self.covered()
        self.go(R, *self._fit(R, taken), taken, fly)

    def _fit(self, R, taken):
        """What to look at and from how far, so that everything is seen from this side when these shares of the width and the height are taken."""
        s = self.scene
        c = [b.corners() for b in s.beams]
        if self.alone and self.bed:
            M, at, size = self.bed
            wide, high = plate.hoop(size), size[1] / 2 + plate.hoop(size)          # with its rings, as far as they stand over the plate
            c = [at + np.array([[i * wide, j * high, k * wide] for i in (-0.7, 0.7) for j in (0, 1) for k in (-0.7, 0.7)]) @ M.T]
        elif not self.alone:
            c += [self._load(f) for f in s.acting()]
            c += [b.pose[:3, 3] + np.clip([[g.at - g.length / 2 - 3 * b.size], [g.at + g.length / 2 + 3 * b.size]], b.lo, b.hi) * b.pose[:3, 2] for b, g in ((b, b.grip) for b in s.beams)]
        q = np.concatenate(c) @ R
        mid = (q.min(0) + q.max(0)) / 2
        q -= mid
        W, H = self.GetRenderWindow().GetSize()
        high = np.tan(np.radians(ANGLE / 2)) * 0.74                  # some room around it
        return R @ mid, float((q[:, 2] + np.maximum(np.abs(q[:, 1]) / (1 - taken[1]), np.abs(q[:, 0]) / (1 - taken[0]) * H / max(W, 1)) / high).max())

    def covered(self):
        """What a card takes of the width, and what the numbers take of the height where they stand in a row."""
        (W, H), n = self.GetRenderWindow().GetSize(), self.numbers
        n.lay(self.card[0] if self.card else W, H, self.devicePixelRatioF())
        return np.array([1 - self.card[0] / W if self.card else 0, 1 - n.rect[1] / H if n.flat and n.parts else 0], float)

    def make_room(self, card):
        """A card covers this rectangle now (None: no card). The scene moves aside, and as far back as that takes, if the joint, the thing or a
        handle would be behind it. Not while something is held: it would run away from the hand."""
        if self.pressed:
            self.later = lambda: self.make_room(card)
            return
        self.card = card
        (R, focal, far, now), taken = self.aim(), self.covered()
        if not self.alone:
            whole = self._fit(R, (0, 0))[1]
            far *= whole / self._fit(R, now)[1]                      # as it would be without a card
            if card and self._behind(R, focal, far):
                far *= self._fit(R, taken)[1] / whole
            else:
                taken = np.zeros(2)
        if np.abs(taken - now).max() > 1e-6:
            self.go(far=far, centre=taken)
        self.Render()

    def _behind(self, *camera):
        """Whether the card, or the row of numbers, would hide something of what it is about."""
        here = self._camera()
        self._put_camera(*camera, (0, 0))
        c = [b.corners() for b in self.scene.beams]
        if self.selected and self.selected[0] == "force":
            c.append(self._load(self.scene.forces[self.selected[1]]))
        self._place_handles()
        right, top = np.max([self._px(np.concatenate(c))[0].max(0)] + [box(h, self._px, 0)[2:] for h in self.handles if not h.key.startswith("end")], 0)
        self._put_camera(*here)
        return right > self.card[0] - 20 or self.numbers.flat and top > self.numbers.rect[1]

    def keyPressEvent(self, e):
        """Arrows turn the camera, plus and minus zoom."""
        cam = self.ren.GetActiveCamera()
        turn = {Qt.Key_Left: (cam.Azimuth, 10), Qt.Key_Right: (cam.Azimuth, -10), Qt.Key_Up: (cam.Elevation, -10), Qt.Key_Down: (cam.Elevation, 10),
                Qt.Key_Plus: (cam.Dolly, 1.1), Qt.Key_Equal: (cam.Dolly, 1.1), Qt.Key_Minus: (cam.Dolly, 1 / 1.1)}.get(e.key())
        if turn is None or e.modifiers() & ~Qt.KeypadModifier & ~Qt.ShiftModifier:
            return e.ignore()
        turn[0](turn[1])
        cam.OrthogonalizeViewUp()
        self.ren.ResetCameraClippingRange()
        self.Render()

    # ------------------------------------------------------------------------------------------------ mouse
    def _ray(self):
        x, y = self.GetEventPosition()
        p = []
        for z in (0, 1):
            self.ren.SetDisplayPoint(x, y, z)
            self.ren.DisplayToWorld()
            w = np.array(self.ren.GetWorldPoint())
            p.append(w[:3] / w[3])
        d = p[1] - p[0]
        return p[0], d / np.linalg.norm(d)

    def _facing(self):
        return -np.array(self.ren.GetActiveCamera().GetDirectionOfProjection())

    def _pick(self, renderer, actors):
        self.picker.InitializePickList()
        for a in actors:
            self.picker.AddPickList(a)
        x, y = self.GetEventPosition()
        if not self.picker.Pick(x, y, 0, renderer):
            return None, None
        return self.picker.GetActor(), np.array(self.picker.GetPickPosition())

    def _under(self):
        """What the mouse is on: (kind, index, point), of a handle (what it does, itself, None). The names are not asked."""
        s = self.scene
        h = under(self.handles, self._px, self.GetEventPosition(), REACH * self.devicePixelRatioF())
        if h:
            return h.look, h, None
        if self.alone:
            return None, None, None
        a, p = self._pick(self.top, [f[0].faces for f in self.forces if f[0].faces.GetVisibility()])
        for i, f in enumerate(self.forces):
            if a is not None and f[0].faces is a:
                return "force", i, p
        a, p = self._pick(self.ren, [x.faces for x in self.beams + self.grips] + ([self.grown] if self.grown.GetVisibility() else []))
        i = self._wound(p)
        if i is not None:
            return "wind", i, None
        for i in (0, 1):
            if a is self.grips[i].faces:
                return ("end" if drag.at_end(s, s.beams[i], p) else "slide"), i, p
            if a is self.beams[i].faces:
                return ("fixed" if i == s.fixed else "loaded"), i, p
        return ("shape" if a is self.grown else None), None, p

    def _wound(self, p):
        """The torque that the mouse is on, or near enough to take, if it is in front of what stands at p there."""
        eye = np.array(self.ren.GetActiveCamera().GetPosition())
        best = np.inf if p is None else np.linalg.norm(p - eye), None
        for i, f in enumerate(self.scene.forces):
            if f.twist and f.beam == self.scene.free:
                q = self._load(f, 60)
                at, scale = self._px(q)
                far = np.linalg.norm(q - eye, axis=1)[np.linalg.norm(at - self.GetEventPosition(), axis=1) < 5 * self.scene.unit * scale]
                best = min(best, (far.min(initial=np.inf), i), key=lambda v: v[0])
        return best[1]

    @staticmethod
    def _thing(kind, i):
        """The thing whose card a click there opens."""
        return {"force": ("force", i), "wind": ("force", i), "slide": ("grip", i), "end": ("grip", i), "loaded": ("beam", i), "fixed": ("beam", i)}.get(kind)

    def _tag(self):
        x, y = self.GetEventPosition()
        return next((t.thing for t in self.tags if t.over(x, y)), None)

    HINTS = {"loaded": "Drag to pull a force out of this point. Click to move, turn and size the beam.", "fixed": "This beam is held. Click to move, turn and size it.",
             "slide": "Drag to slide the grip along the beam. Click to turn and size it.", "end": "Drag to change the length of the grip. Click to turn and size it.",
             "force": "Drag to aim the force. Hold Alt to aim freely. Click to move it, turn it and set its strength.", "move": "Drag to move it along this arrow.",
             "wind": "Drag it round the beam: the further, the stronger. Click for more.",
             "free": "Drag to move it anywhere.", "turn": "Drag to turn it. Hold Ctrl for steps of 15°.", "size": "Drag to change this size.", "shape": "This is what grew. Material, voxel and rounding shape it."}

    @property
    def quiet(self):
        """What is said while nothing is pointed at."""
        if self.alone:
            return "Drag a ring to turn the part on the plate. Drag anywhere else to look at it from another side."
        if self.selected:
            return "The arrow moves it along the beam, rings turn it." if self.selected[0] == "force" else "Arrows move it, rings turn it, cubes change its size."
        return "Drag the loaded beam to pull a force. Click a beam or a grip to move, turn and size it." if self.scene.acting() else \
            "Drag the loaded beam to add a force: the material grows to carry it."

    def _press(self, *_):
        if self.scene is None:
            return
        self.flight.stop()
        self.tip_over.stop()
        tag, (kind, i, p) = self._tag(), self._under()
        self._begin(tag, kind, i, p)
        s, ray, eye = self.scene, self._ray(), np.array(self.ren.GetActiveCamera().GetPosition())
        self.drag = self._tilt(ray) if self.held and self.alone else i.drag(ray) if self.held else {"loaded": lambda: drag.pull(s, p, eye), "force": lambda: drag.aim(s, i, ray, eye),
                                                   "wind": lambda: wind(s, i, eye, ray),
                                                   "slide": lambda: drag.slide(s, i, ray), "end": lambda: drag.stretch(s, i, p, ray)}.get(kind, lambda: None)()
        if self.drag:
            self.before = deepcopy(s)
            self.setCursor({"loaded": Qt.CrossCursor, "end": Qt.SizeHorCursor}.get(kind, Qt.ClosedHandCursor))
        else:
            self.style_.OnLeftButtonDown()

    def _begin(self, tag, kind, i, p):
        """A button goes down here. Remembers what a click would open."""
        self.start, self.moved, self.stray = np.array(self.GetEventPosition()), False, PULL if kind == "loaded" else STILL
        self.pressed, self.held = True, i if kind in LOOKS and not tag else None
        self.down = tag or self._thing(kind, i)

    def _move(self, *_):
        self.moved = self.moved or self.pressed and np.abs(np.array(self.GetEventPosition()) - self.start).max() >= self.stray * self.devicePixelRatioF()
        if self.drag:
            if self.moved:
                if not self.going:
                    self.began.emit()
                self.going = self.along = True
                self.last = drag.Hand(self._ray(), self.alt, bool(self.GetControlKey()))
                said = self.drag(self, self.last)
                if self.down and self.down[0] == "beam":             # what comes out of it is a force
                    self.down = "force", self.active
                self.hot = self.down
                if said:
                    self._tell(said)
                self.changed.emit()
        elif self.style_.GetState():                                 # the camera is moving
            self.style_.OnMouseMove()
        elif self.scene is not None:
            self._hover()

    def _hover(self):
        (kind, i, _), tag = self._under(), self._tag()
        h = i if kind in LOOKS and not tag else None
        hot, hand = tag or self._thing(kind, i), h and h.key
        new = (hot, hand) != (self.hot, self.hand)
        self.hot, self.hand = hot, hand
        self._tell(h and h.name)
        if new:
            self.dress()
        elif h:
            self.Render()                                            # its name goes along with the mouse
        self.setCursor(Qt.PointingHandCursor if tag else {"loaded": Qt.CrossCursor, "end": Qt.SizeHorCursor, "fixed": Qt.PointingHandCursor, "shape": Qt.ArrowCursor,
                                                          None: Qt.ArrowCursor}.get(kind, Qt.OpenHandCursor))
        self.hint.emit(f"Click to change: {self.title(tag)}." if tag else self.HINTS.get(kind) or self.quiet)

    def _tell(self, text):
        """Says a word beside the mouse, or nothing."""
        W, H = self.GetRenderWindow().GetSize()
        self.tip.say(text, self.GetEventPosition(), self.card[0] if self.card else W, H, self.devicePixelRatioF())

    def leaveEvent(self, e):
        super().leaveEvent(e)
        if not self.drag:
            if self.hot or self.hand:
                self.hot = self.hand = None
                self._tell(None)
                self.dress()
            self.hint.emit(self.quiet)

    def _moved(self, scene):
        """Whether the grips of another scene are elsewhere."""
        return any(np.abs(a.frame() - b.frame()).max() > 1e-9 for a, b in zip(scene.beams, self.scene.beams))

    def drop(self):
        """The hand lets go of what it drags."""
        self.drag, self.going = None, False
        self._tell(None)

    def _let_go(self):
        self.pressed = False
        self.drop()
        later, self.later = self.later, None
        if later:
            later()

    def _release(self, *_):
        if self.scene is None:
            return
        went, dragged = self.going, self.drag
        if went:                                                     # it comes to rest on a round number
            self.drag(self, self.last._replace(done=True))
            self.changed.emit()
        self._let_go()
        if not dragged:
            self.style_.OnLeftButtonUp()
        if went:
            self.finished.emit()
            self.Render()
            self._hover()
        elif not self.moved and not self.held:
            self._click(self.down)

    def _click(self, thing):
        QTimer.singleShot(0, lambda: self.click(thing))              # after VTK is done with the event

    def click(self, thing):
        self.clicked.emit(thing)
        self.Render()

    def _right(self, *_):
        if self.scene is not None:
            self._begin(self._tag(), *self._under())
        self.style_.OnRightButtonDown()

    def _right_up(self, *_):
        self._let_go()
        self.style_.OnRightButtonUp()
        if self.scene is not None and not self.moved and not self.held:
            self._click(self.down)

    def mouseMoveEvent(self, e):
        self.alt = bool(e.modifiers() & Qt.AltModifier)
        super().mouseMoveEvent(e)

    def wheelEvent(self, e):
        d = e.angleDelta().y() or e.angleDelta().x()
        if e.modifiers() & Qt.ShiftModifier:
            self.material.emit(1 if d > 0 else -1)
        elif d and not self.drag:
            self.flight.stop()
            (self.style_.OnMouseWheelForward if d > 0 else self.style_.OnMouseWheelBackward)()
