"""The task as the window edits it and the solver gets it: two beams, a grip on each, forces on the free one.

Millimetres, degrees, newtons. A beam's own frame: z along the beam. A grip's frame: z along the beam, y towards its screws
(clamp, set screws), x across the slit. Of two halves the one on -x is the base that material grows on, the other is a cap.
"""
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_UP, Context
import numpy as np

CLEAR = 0.15                       # play between a beam and its bore
STYLES = {"clamp": "Clamp", "halves": "Two halves", "set": "Set screws", "glue": "Glued"}
LAYOUTS = {"cross": "Cross", "tee": "Tee", "corner": "Corner", "parallel": "Side by side", "inline": "In line"}
LAYS = {"strong": "Strongest layers", "even": "In between", "few": "Fewest supports", "hand": "By hand"}      # ways to lay it on the printer
REACH = 10.0                       # room for material past the hull of the grips, for 25 mm beams: more makes hardly any joint stiffer
CELLS = 220_000                    # voxels in the box round the room at most; a larger joint gets larger ones


@dataclass(frozen=True)
class Screw:
    d: float
    hole: float                    # radius of the hole it passes
    head: float                    # cap head: radius, height
    head_h: float
    key: float                     # radius of the straight way to a head or a nut
    nut: float                     # half width across flats, height
    nut_h: float
    insert: float                  # radius and depth of the hole for a heat-set insert
    insert_l: float


SCREWS = {"M3": Screw(3, 1.7, 2.75, 3, 3.75, 2.75, 2.4, 2.0, 6.0), "M4": Screw(4, 2.25, 3.5, 4, 4.6, 3.5, 3.2, 2.8, 8.5),
          "M5": Screw(5, 2.75, 4.25, 5, 5.5, 4.0, 4.7, 3.2, 10.0), "M6": Screw(6, 3.3, 5.0, 6, 6.3, 5.0, 5.2, 4.0, 13.0),
          "M8": Screw(8, 4.5, 6.5, 8, 8.0, 6.5, 6.8, 4.85, 13.0)}


def tidy(v, digits=2):
    """Rounded to so many significant digits, a half upwards as the web page does it."""
    return float(Context(digits, ROUND_HALF_UP).create_decimal_from_float(float(v)))


def within(v, lo, hi):
    """The number, or the nearest limit. A whole number stays one, so that a scene is written as it was read."""
    v = min(max(v, lo), hi)
    return v if isinstance(v, int) else float(v)


def turn_z(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def rotation(rx, ry, rz):
    """Turn about the fixed x, then z, then y axis. In this order two of them turn about one line only when x comes to lie along y,
    which no usual layout of the beams does."""
    x, y = np.radians(rx), np.radians(ry)
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    return Ry @ turn_z(rz) @ Rx


def angles(R):
    """The rx, ry, rz of rotation()."""
    rz = np.arcsin(np.clip(R[1, 0], -1, 1))
    if abs(R[1, 0]) > 1 - 1e-9:                                    # x and y turn about one line: give it all to x
        return np.degrees([np.arctan2(R[2, 1], R[2, 2]), 0.0, rz])
    return np.degrees([np.arctan2(-R[1, 2], R[1, 1]), np.arctan2(-R[2, 0], R[0, 0]), rz])


def pose(origin, R=np.eye(3)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, origin
    return T


@dataclass
class Grip:
    at: float = 0.0                # its middle along the beam
    length: float = 78.0
    turn: float = 0.0              # about the beam
    style: str = "clamp"
    wall: float = 3.5
    bolt: str = "M5"
    pitch: float = 0.0             # between screws; 0: the usual one for the screw


@dataclass
class Beam:
    round: bool = True
    size: float = 25.0             # diameter or side
    lo: float = -200.0             # where the beam begins and ends
    hi: float = 200.0
    pose: np.ndarray = field(default_factory=lambda: np.eye(4))
    grip: Grip = field(default_factory=Grip)

    # sizes of the grip; for M5 and a 3.5 mm wall on 25 mm they are those of the drawn Orbiter clamp
    screw_ = property(lambda s: SCREWS[s.grip.bolt])
    r = property(lambda s: s.size / 2 + CLEAR)                     # bore: radius or half side
    outer = property(lambda s: s.r + s.grip.wall)
    slit = property(lambda s: float(np.clip(0.4 * s.screw_.d, 1.0, 3.0)))

    @property
    def jaw(self):
        """Slit plane to the head seat; of a clamp also to the nut's face."""
        k = self.screw_
        if self.grip.style == "halves":
            return self.slit / 2 + max(self.grip.wall, 0.9 * k.d)
        return max(min(self.r + 0.2 * k.d, 2.73 * k.d), self.slit / 2 + k.nut_h + 0.8 * k.d)

    @property
    def base(self):
        """Slit plane to the back of the strip that holds the inserts (two halves)."""
        return self.slit / 2 + self.screw_.insert_l + 1.5

    def _side(self, x):
        """How far the sleeve reaches in y at this distance from its middle."""
        return np.sqrt(max(self.outer ** 2 - x * x, 0)) if self.round else self.outer if x < self.outer else 0.0

    @property
    def screw(self):
        """Beam axis to the screws, so that heads and nuts clear the sleeve."""
        k, near = self.screw_, self.r + 1.3 * self.screw_.d
        if self.grip.style == "clamp" and not self.round and self.jaw >= self.r:
            return max(near, self.outer + k.key - 0.714 * self.grip.wall)       # they may sink into the sleeve's corner
        return max(near, self._side(self.jaw) + k.key + 0.2)

    @property
    def boss(self):
        """Half width of the strip that holds set screws."""
        return self.screw_.insert + max(1.5, 0.5 * self.grip.wall)

    @property
    def reach(self):
        """Beam axis to the end of the strip. Never inside a thick sleeve, or the slit would not open it."""
        s = self.grip.style
        end = self.outer if s == "glue" else self.r + self.screw_.insert_l + 1.0 if s == "set" else self.screw + 1.2 * self.screw_.d
        return max(end, self.outer)

    def pitch(self):
        if self.grip.pitch > 0:
            return max(self.grip.pitch, 2.2 * self.screw_.key)
        return self.screw_.d * (5.0 if self.grip.style == "set" else 6.04 if self.round else 4.13)

    def screws(self):
        """Screw places along the grip, from its middle."""
        if self.grip.style == "glue":
            return np.zeros(0)
        n = max(int((self.grip.length - 3.4 * self.screw_.d) / self.pitch() + 1e-6), 0) + 1
        return (np.arange(n) - (n - 1) / 2) * self.pitch()

    def lengths(self):
        """The shortest and the longest grip this beam takes."""
        return max(3.4 * self.screw_.d, 5.0) if self.grip.style != "glue" else 5.0, self.hi - self.lo

    def hold(self):
        """Keep the grip on the beam, and the beam long enough for one."""
        g = self.grip
        self.hi = max(self.hi, self.lo + self.lengths()[0])
        g.length = within(g.length, *self.lengths())
        g.at = within(g.at, self.lo + g.length / 2, self.hi - g.length / 2)

    def frame(self):
        """Grip frame -> world."""
        return self.pose @ pose([0, 0, self.grip.at], turn_z(self.grip.turn))

    def corners(self):
        """The eight corners of the grip's box, world."""
        s, h = self.grip.style, self.grip.length / 2
        x = {"clamp": (-max(self.outer, self.jaw), max(self.outer, self.jaw)), "halves": (-max(self.outer, self.base), max(self.outer, self.jaw))}.get(s, (-self.outer, self.outer))
        y = (-self.reach if s == "halves" else -self.outer, self.reach)
        c = np.array([[a, b, z] for a in x for b in y for z in (-h, h)])
        T = self.frame()
        return c @ T[:3, :3].T + T[:3, 3]


    def box(self):
        """The eight corners of the beam itself, world, in the order of corners()."""
        r = self.size / 2
        c = np.array([[a, b, z] for a in (-r, r) for b in (-r, r) for z in (self.lo, self.hi)])
        return c @ self.pose[:3, :3].T + self.pose[:3, 3]


def suggest(beam):
    """The usual screw, wall and length for a beam of this size."""
    D = beam.size
    bolt = "M3" if D < 14 else "M4" if D < 22 else "M5" if D < 45 else "M6" if D < 70 else "M8"
    return {"bolt": bolt, "wall": round(float(np.clip(0.14 * D, 2.0, 10.0)) * 2) / 2, "length": float(round(2.8 * D))}


def restyle(grip, style):
    """Another profile. A strip points away from the other beam, a base half faces it, which is a quarter turn apart."""
    if (style == "halves") != (grip.style == "halves"):
        grip.turn = (grip.turn + (90 if style == "halves" else -90) + 180) % 360 - 180
    grip.style = style


@dataclass
class Force:
    beam: int                      # it belongs to this beam and moves with it
    at: list                       # point and direction in the beam's frame
    dir: list
    newtons: float = 20.0          # of a twist: newton metres
    kind: str = "vector"           # vector, cone, both (a cone and the one opposite; with angle 0 a line, pushed and pulled), twist: a torque about
    #                                the beam's own axis, dir is its z or the opposite; at is only where it is drawn, anywhere on the beam it acts alike
    angle: float = 30.0            # half angle of the cone

    twist = property(lambda s: s.kind == "twist")

    @property
    def spread(self):
        return 0.0 if self.kind in ("vector", "twist") else self.angle

    @property
    def steady(self):
        """The share of it that stays when its directions are averaged: all of a straight one, nothing of one that comes as often from the
        other side."""
        return 0.0 if self.kind == "both" or self.spread >= 90 else (1 + float(np.cos(np.radians(self.spread)))) / 2


@dataclass
class Scene:
    beams: list
    forces: list
    fixed: int = 1
    material: float = 48.0         # cm3 between the grips
    voxel: float = 2.5             # size of the voxels it grows on; a joint too large for them gets the finest that fit it
    fair: bool = True              # finished look: spline surfaces and fillets instead of the raw shape
    smooth: float = 0.6            # how far they may leave the raw shape, and
    fillet: float = 1.4            # the radius where they meet the grips, both in thicknesses of the thinner wall
    lay: str = "strong"            # how it lies on the printer: one of LAYS
    hand: list = None              # the build direction (world) it was last turned to by hand

    free = property(lambda s: 1 - s.fixed)
    wall = property(lambda s: min(b.grip.wall for b in s.beams))
    unit = property(lambda s: sum(b.size for b in s.beams) / 50)    # 1 for the 25 mm beams the drawing sizes were chosen on
    reach = property(lambda s: REACH * s.unit)                      # how far material may leave the hull of the two grips

    def acting(self):
        return [f for f in self.forces if f.beam == self.free]

    def carrying(self):
        """Whether the loads, which all act at the same time, leave anything to carry: they may cancel each other out."""
        whole, size = np.zeros(6), np.zeros(2)
        for f in self.acting():
            if f.steady < 1:
                return True
            d = np.array(f.dir) / np.linalg.norm(f.dir) * f.newtons
            one = np.concatenate([np.zeros(3), 1000 * d] if f.twist else [d, np.cross(f.at, d)])
            whole += one
            size += np.linalg.norm(one[:3]), np.linalg.norm(one[3:])
        return bool((np.linalg.norm(whole.reshape(2, 3), axis=1) > 1e-6 * size).any())

    def alike(self, k):
        """The loads of the free beam that are of the kind of this one: forces, or torques."""
        return [i for i, f in enumerate(self.forces) if f.beam == self.free and f.twist == self.forces[k].twist]

    def named(self, k):
        """A load of the free beam by its strength, and by its number where there are several of its kind."""
        f, mine = self.forces[k], self.alike(k)
        return f"{'Torque' if f.twist else 'Force'} {f'{mine.index(k) + 1}, ' if len(mine) > 1 else ''}{tidy(f.newtons, 3):g} {'N·m' if f.twist else 'N'}"

    def frame(self):
        """The frame of the voxels -> world. It lies along the fixed beam, so its slit and walls fall on whole voxels."""
        b = self.beams[self.fixed]
        return b.pose @ pose([0, 0, 0], turn_z(b.grip.turn))

    def place(self):
        """Where the free beam's grip is and how it is turned, in the frame of the fixed beam: x, y, z, rx, ry, rz."""
        b = self.beams[self.free]
        T = np.linalg.inv(self.beams[self.fixed].pose) @ b.pose
        return [*(T[:3, 3] + T[:3, 2] * b.grip.at), *angles(T[:3, :3])]

    def put(self, origin, R):
        """Move the free beam so that its grip's middle is at origin, turned to R (world)."""
        b = self.beams[self.free]
        b.pose = pose(np.asarray(origin) - R[:, 2] * b.grip.at, R)

    def resize(self, i, size):
        """Another size of a beam. The grip keeps following it until its own values are changed by hand; forces stay on the surface."""
        b, unit = self.beams[i], self.unit
        usual, k = suggest(b), size / b.size
        same = [n for n, v in usual.items() if getattr(b.grip, n) == v]
        b.size, b.lo, b.hi = size, b.lo * k, b.hi * k
        b.grip.at *= k
        for n in same:
            setattr(b.grip, n, suggest(b)[n])
        for f in self.forces:
            if f.beam == i:
                f.at = [x * k for x in f.at]
        self.material *= (self.unit / unit) ** 3
        self.voxel *= self.unit / unit
        b.hold()

    def resized(self, i, size):
        """A copy with another size of a beam. The loaded one makes way when the two would come too close."""
        s = deepcopy(self)
        if size == s.beams[i].size:
            return s
        room = min(self.clearance()[0], 0.0)
        s.resize(i, size)
        for _ in range(100):
            far, way = s.clearance()
            if far >= room - 1e-6:
                break
            s.beams[s.free].pose[:3, 3] += way * max(room - far, 0.02 * s.unit)
        return s

    def clearance(self):
        """How far the free beam with its grip is from the held one, and which way it leads off."""
        held, mine = ((b.corners(), b.box()) for b in (self.beams[self.fixed], self.beams[self.free]))
        return min((_apart(p, q) for p in held for q in mine), key=lambda d: d[0])

    def usual_voxel(self):
        """Voxels that show a usual joint well and still grow at once."""
        return tidy(min(2.5 * self.unit, self.wall))

    def usual_twist(self):
        """N m: about what the usual force does at the end of its beam."""
        return tidy(3 * self.unit ** 3)

    def usual(self):
        """Material, voxels and loads that are usual for beams of this size."""
        self.material, self.voxel = tidy(48 * self.unit ** 3), self.usual_voxel()
        for f in self.acting():
            f.newtons = self.usual_twist() if f.twist else tidy(20 * self.unit ** 2)

    def swap(self):
        """Hold the other beam. The forces go over to the one that is free now and keep their direction; a torque twists that one."""
        old, new = self.beams[self.free], self.beams[self.fixed]
        for f in self.acting():
            z = new.lo + (f.at[2] - old.lo) / (old.hi - old.lo) * (new.hi - new.lo)
            if f.twist:
                f.beam, f.at = self.fixed, [0, 0, z]
                continue
            d = new.pose[:3, :3].T @ old.pose[:3, :3] @ f.dir
            f.beam, f.dir, f.at = self.fixed, d.tolist(), [0, 0, z]
        self.fixed = self.free

    def form(self):
        """Everything the grown shape depends on, so not how it is printed."""
        return repr([(b.round, b.size, b.lo, b.hi, b.pose.tolist(), b.grip) for b in self.beams] + [self.forces, self.fixed, self.material, self.voxel])

    def to_json(self):
        d = asdict(self)
        for b in d["beams"]:
            b["pose"] = np.asarray(b["pose"]).tolist()
        return json.dumps(d, indent=1)

    @staticmethod
    def from_json(text):
        """Reads the files of every version and those of the web page. Values that no longer exist are dropped, missing ones are the
        usual ones, those beyond what a control allows are brought back into its range. ValueError with a plain reason: no joint."""
        def finite(v):
            return isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e9

        def number(d, name, usual, lo=-1e9, hi=1e9):
            return within(d[name], lo, hi) if finite(d.get(name)) else usual

        def vector(v, what):
            if not isinstance(v, list) or len(v) != 3 or not all(map(finite, v)):
                raise ValueError(what)
            return v

        def direction(v, what):
            if np.linalg.norm(vector(v, what)) < 1e-9:
                raise ValueError(what)
            return v
        try:
            d = json.loads(text)
        except ValueError:
            raise ValueError("it cannot be read") from None
        if not isinstance(d, dict) or not all(isinstance(d.get(n), list) for n in ("beams", "forces")) or len(d["beams"]) != 2:
            raise ValueError("it has no two beams with forces")
        beams, forces = [], []
        for b in d["beams"]:
            if not isinstance(b, dict) or not isinstance(b.get("grip"), dict):
                raise ValueError("a beam has no grip")
            try:
                T = np.array(b.get("pose"), float).reshape(4, 4)
            except (ValueError, TypeError):
                T = np.zeros((4, 4))
            if not np.abs(T[:3, :3] @ T[:3, :3].T - np.eye(3)).max() < 1e-3 or not np.abs(T[3] - [0, 0, 0, 1]).max() < 1e-3 or not np.abs(T).max() < 1e9:
                raise ValueError("a beam has no place")
            g = {n: b["grip"].get(n, v) for n, v in asdict(Grip()).items()}
            if g["style"] not in tuple(STYLES):
                raise ValueError(f"a grip is of an unknown kind, {g['style']}")
            if g["bolt"] not in tuple(SCREWS):
                raise ValueError(f"a grip has unknown screws, {g['bolt']}")
            if not all(finite(v) for n, v in g.items() if n not in ("style", "bolt")):
                raise ValueError("a grip has no size")
            g["wall"] = within(g["wall"], 1, 20)
            half = number(b, "half", Beam.hi)                         # files of the first version have it in place of lo and hi
            beam = Beam(b.get("round") is not False, number(b, "size", Beam.size, 4, 120), number(b, "lo", -half), number(b, "hi", half), T, Grip(**g))
            beam.hold()
            beams.append(beam)
        for f in d["forces"]:
            if not isinstance(f, dict) or f.get("beam") not in (0, 1):
                raise ValueError("a force is on no beam")
            at, way = vector(f.get("at"), "a force has no place"), direction(f.get("dir"), "a force has no direction")
            kind = f["kind"] if f.get("kind") in ("cone", "both", "twist") else "vector"
            if kind == "twist":
                way = [0, 0, -1 if way[2] < 0 else 1]
            forces.append(Force(int(f["beam"]), [0, 0, at[2]], way, number(f, "newtons", Force.newtons, 0.01, 9999), kind, number(f, "angle", Force.angle, 0, 90)))
        scene = Scene(beams, forces, 0 if d.get("fixed") == 0 else 1, number(d, "material", Scene.material, 1e-3, 1e5),
                      fair=d.get("fair") is not False, smooth=number(d, "smooth", Scene.smooth, 0.05, 4), fillet=number(d, "fillet", Scene.fillet, 0, 6),
                      hand=direction(d["hand"], "the way it lies is none") if d.get("hand") is not None else None)
        if d.get("lay") in LAYS and (d["lay"] != "hand" or scene.hand):
            scene.lay = d["lay"]
        scene.voxel = number(d, "voxel", scene.usual_voxel(), 0.1, 60)
        return scene


def finest(scene, cells=CELLS):
    """The smallest voxels this scene can have, mm: so many of them fill the box round its room. The box lies along the voxels."""
    R = scene.frame()[:3, :3]
    p = np.concatenate([b.corners() for b in scene.beams]) @ R
    return float((np.prod(np.ptp(p, 0) + 2 * scene.reach) / cells) ** (1 / 3))


def orbiter():
    """The joint of the Orbiter arm: a 25 mm tube across a 25 mm square bar, the arm's weight on the tube."""
    tube = Beam(True, pose=pose([0, -30.3, -12.0], np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0.0]])), grip=Grip(0, 78))
    bar = Beam(False, grip=Grip(0, 61))
    return Scene([tube, bar], [Force(0, [0, 0, -150.0], [0, 1.0, 0], 20.0)])


def _apart(p, q):
    """How far two boxes given by their corners are apart (negative: how deep they overlap), and which way q leads off p, by
    separating axes."""
    a, b = (np.array([c[4] - c[0], c[2] - c[0], c[1] - c[0]]) for c in (p, q))
    a, b = (e / np.linalg.norm(e, axis=1)[:, None] for e in (a, b))
    x, y = np.repeat(a, 3, 0), np.tile(b, (3, 1))
    axes = np.concatenate([a, b, x[:, [1, 2, 0]] * y[:, [2, 0, 1]] - x[:, [2, 0, 1]] * y[:, [1, 2, 0]]])
    n = np.linalg.norm(axes, axis=1)
    axes = axes[n > 1e-6] / n[n > 1e-6, None]
    u, v = p @ axes.T, q @ axes.T
    far = np.stack([v.min(0) - u.max(0), u.min(0) - v.max(0)], 1)
    k, back = divmod(int(np.argmax(np.round(far, 9))), 2)            # of equal ones the first
    return float(far[k, back]), -axes[k] if back else axes[k]


def arrange(scene, layout, gap, angle=0.0):
    """Put the beams into a usual layout: the held one along z, the free one below it or beside its end.

    A beam's y axis points away from the other beam, so a strip lies on the outer side. angle turns the free beam from the
    straight position; it is then moved out until neither its grip nor the beam itself is nearer than gap to the other.
    Sets the poses, ends, places and turns of the grips and moves the forces to the far end.
    """
    a, b = scene.beams[scene.fixed], scene.beams[scene.free]
    for m in (a, b):
        m.grip.turn = 90.0 if m.grip.style == "halves" else 0.0
    far = lambda m: max(8 * m.size, 2 * m.grip.length)
    x, y, z = np.eye(3)
    basis = lambda out, way: np.stack([np.cross(out, way), out, way], 1)
    a.pose, a.lo, a.hi, a.grip.at = pose([0, 0, 0], basis(y, z)), -far(a), far(a), 0.0
    b.lo, b.hi, b.grip.at = -far(b), far(b), 0.0
    if layout in ("cross", "parallel"):
        start, out, R = np.zeros(3), -y, rotation(0, angle, 0) @ basis(-y, x if layout == "cross" else z)
    else:                                                          # the free beam ends at the joint
        b.lo, b.grip.at = 0.0, b.grip.length / 2
        if layout == "tee":
            start, out, R = np.zeros(3), -y, rotation(angle, 0, 0) @ basis(z, -y)
        else:
            a.lo, a.grip.at = 0.0, a.grip.length / 2
            if layout == "corner":
                start, out, R = y * a.outer, -z, rotation(angle, 0, 0) @ basis(-z, -y)
            else:
                start, out, R = np.zeros(3), -z, rotation(angle, 0, 0) @ basis(y, -z)
    b.pose, moved = pose(start, R), 0.0
    for _ in range(400):
        apart = scene.clearance()[0]
        if apart >= gap - 1e-6:
            break
        moved += max(gap - apart, 0.02 * scene.unit)
        b.pose[:3, 3] = start + out * moved
    down = b.pose[:3, :3].T @ (-y if abs(b.pose[1, 2]) < 0.7 else x)       # across the beam: down, or aside for a standing one
    down[2] = 0
    down /= np.linalg.norm(down)
    end = b.hi * 0.8 if b.lo == 0 else b.lo * 0.75
    mine = scene.acting()
    if not mine:
        scene.forces.append(Force(scene.free, [0, 0, 0], [0, 0, 0]))
        mine = scene.forces[-1:]
    for f in mine:
        f.dir, f.at = ([0, 0, 1], twist_at(b)) if f.twist else (down.tolist(), [0, 0, end])


def twist_at(beam):
    """Where a torque is drawn: nearer to the joint than the usual force."""
    return [0, 0, beam.lo * 0.5 or beam.hi * 0.55]
