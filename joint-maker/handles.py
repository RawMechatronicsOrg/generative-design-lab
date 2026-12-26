"""The gizmo of the thing that is open, as in any 3D program: in the middle of its grip arrows along the axes move it, rings about them turn
it, the ball in the middle moves it freely. X is red, Y green, Z blue, as in its card. Cubes on the thing itself change its sizes.

It is as large on the screen however near the joint is, so all its sizes are in pixels (those of a screen at 100 %), and drawn over
everything. The web version has the same one in handles.ts, a change here belongs there too.
"""
from dataclasses import dataclass
from typing import Callable, NamedTuple
import numpy as np
from drag import along_beam, carry, extend, grow, shift, slide, spin, stretch, swing, thicken, twist

SHAFT, HEAD, CUBE, BALL, HOOP = 3, (9, 17), 8, 9, 2.6                # half a shaft, a head's radius and length, half a cube, the ball, half a ring's thickness
GAP, ARM, RING = 16, 118, 78                                         # an arrow begins so far from the middle and ends there; radius of a ring
DOT = 0.2                                                            # sine of the angle to the line of sight: an arrow nearer to it is a dot
FACE = 0.93                                                          # cosine of it from which on a ring is seen whole, not only its nearer half


@dataclass
class Handle:
    key: str
    look: str                      # move, turn, size, free
    name: str                      # what it does, in a word or two
    at: np.ndarray                 # the foot of an arrow, the middle of a cube, of a ball or of the arc of a ring
    way: np.ndarray                # where an arrow points; from the thing to a cube; from the middle of a ring to that of its arc
    long: float                    # of an arrow, of the line from the thing to a cube, of the arc of a ring, pixels
    mm: float                      # millimetres of a pixel there
    drag: Callable                 # of the ray it is taken by -> what drag.py returns
    axis: int = None               # for its colour
    both: bool = False             # an arrow with a head at either end
    about: np.ndarray = None       # what a ring turns about, and its radius, pixels
    radius: float = 0.0


class Sight(NamedTuple):
    eye: np.ndarray
    ahead: np.ndarray
    mm: float                      # millimetres of a pixel for each millimetre the eye is away, for handles as large as suits the window
    room: Callable                 # (p, way): how far it is along the way to where the window ends or something covers it, such pixels


def _unit(v):
    return v / np.linalg.norm(v)


def _square(v, a):
    """The direction square to a that is nearest to v."""
    p = v - a * (v @ a)
    return _unit(p) if np.linalg.norm(p) > 0.05 else None


def ring(key, name, o, about, eye, radius, mm, drag, axis=None):
    """A ring about an axis through o: the half of it that is nearer to the eye, or all of it when it is seen from its axis. drag: of the point
    where it is taken and the ray."""
    to = _unit(eye - o)
    way = _square(to, about)
    way = _unit(np.cross(about, np.eye(3)[np.argmin(np.abs(about))])) if way is None else way
    h = Handle(key, "turn", name, o + way * radius * mm, way, (2 if abs(to @ about) > FACE else 1) * np.pi * radius, mm, None, axis, about=about, radius=radius)

    def take(ray):
        p = beads(h)[0]
        off = np.linalg.norm(np.cross(p - ray[0], ray[1]), axis=1)
        return drag(p[off.argmin()], ray)
    h.drag = take
    return h


def of_force(s, k, sight):
    """Those of a force: along its beam, and about the axes. A torque has none, its arrow says it all."""
    f = s.forces[k]
    if f.twist:
        return []
    T = s.beams[f.beam].pose
    a, o, way = T[:3, 2], T[:3, 3] + T[:3, 2] * f.at[2], _unit(T[:3, :3] @ f.dir)
    mm, to = float((o - sight.eye) @ sight.ahead * sight.mm), _unit(sight.eye - o)
    out = [ring(f"turn{n}", f"Turn about {'XYZ'[n]}", o, axis, sight.eye, RING, mm, lambda p, ray, axis=axis: swing(s, k, axis, p, ray), n)
           for n, axis in enumerate(s.beams[s.fixed].pose[:3, :3].T) if abs(axis @ way) < 0.98]          # about itself it would not turn
    if np.linalg.norm(np.cross(a, to)) >= DOT:
        out.append(Handle("along", "move", "Move along the beam", o - a * ARM * mm, a, 2 * ARM, mm, lambda ray: along_beam(s, k, ray), both=True))
    return out


def handles_of(s, kind, side, sight, taken=None):
    """Those of a thing. side: of a beam or a grip, the number of a force. taken: the handle that is dragged: a ring keeps what it turns about."""
    if kind == "force":
        return of_force(s, side, sight)
    b, T = s.beams[side], s.beams[side].frame()
    a, o, half = b.pose[:3, 2], T[:3, 3], b.grip.length / 2
    mm = lambda p: float((p - sight.eye) @ sight.ahead * sight.mm)
    to, k, out = _unit(sight.eye - o), mm(o), []
    # across the thing as it is seen, off the joint
    away = o - s.beams[1 - side].frame()[:3, 3]
    lat = _square(np.cross(a, to), a)
    lat = T[:3, 0] if lat is None else lat
    lat = -lat if lat @ away < 0 else lat
    slim = max(np.linalg.norm(np.cross(a, to)), 0.4)                 # a beam that points at the eye is drawn short: what lies along it stands further apart
    seen = np.linalg.norm(np.cross(a, to)) >= DOT

    if kind == "grip":
        if seen:
            out.append(Handle("slide", "move", "Slide", o - a * ARM * k, a, 2 * ARM, k, lambda ray: slide(s, side, ray), both=True))
        out.append(ring("turn", "Turn", o, a, sight.eye, RING, k, lambda p, ray: twist(s, side, p, ray)))
        x, y = T[:3, 0], T[:3, 1]
        for d in (1, -1) if seen else ():
            p = o + a * d * half + lat * b.outer
            out.append(Handle(f"length{d}", "size", "Length", p, a * d, 0.0, mm(p), lambda ray, d=d: stretch(s, side, o + a * d * half, ray)))
        # on the side that looks most that way, not where the screws are
        faces = [y, -y, x] if b.grip.style == "halves" else [x, y, -x, -y] if b.grip.style == "glue" else [x, -x, -y]
        face = max(faces, key=lambda d: d @ lat)
        p = o + face * (max(b.outer, b.jaw) if abs(face @ x) > 0.5 and b.grip.style != "glue" else b.outer) + face * 20 * k
        flat = lambda v: v - np.multiply.outer(v @ to, to)           # as it is seen
        others = flat(np.concatenate([beads(h)[0] for h in out]))
        p = max((p + a * half * t for t in (0, 0.5, -0.5, 0.25, -0.25)), key=lambda p: np.linalg.norm(others - flat(p), axis=1).min())
        out.append(Handle("wall", "size", "Wall", p, face, 20, k, lambda ray: grow(s, side, face, ray)))
        return out

    for n, axis in enumerate(s.beams[s.fixed].pose[:3, :3].T):
        if np.linalg.norm(np.cross(axis, to)) >= DOT:
            out.append(Handle(f"move{n}", "move", f"Move along {'XYZ'[n]}", o + axis * GAP * k, axis, ARM - GAP, k, lambda ray, n=n: shift(s, side, n, ray), n))
        about = taken.about if taken and taken.key == f"turn{n}" else axis               # those of the fixed beam turn with it
        out.append(ring(f"turn{n}", f"Turn about {'XYZ'[n]}", o, about, sight.eye, RING, k, lambda p, ray, about=about: spin(s, side, about, p, ray), n))
    out.append(Handle("free", "free", "Move freely", o, to, 0.0, k, lambda ray: carry(s, side, sight.eye, ray)))
    if not seen:
        return out
    ends = {1: b.hi - b.grip.at, -1: b.grip.at - b.lo}
    last = {d: min(ends[d] + 18 * k / slim, max(sight.room(o, a * d) - 26, ARM + 60) * k / slim) for d in ends}      # one out of the view is pulled from the last place in it
    for d in ends:
        p = o + a * d * last[d]
        out.append(Handle(f"end{d}", "size", "Length", p, a * d, max((last[d] - ends[d]) / k * slim, 0.0), mm(p), lambda ray, d=d: extend(s, side, d, ray)))
    d = max(ends, key=lambda d: last[d] + 40 * k * d * (a @ to))
    p = o + a * d * min((ARM + 26) * k / slim, last[d] - 30 * k / slim) + lat * b.size / 2
    out.append(Handle("size", "size", "Size", p + lat * 20 * mm(p), lat, 20, mm(p), lambda ray: thicken(s, side, lat, ray)))
    return out


def beads(h):
    """Points along a handle, world, and how far it reaches round each of them, its own pixels."""
    if h.look in ("size", "free"):
        return h.at[None], np.array([1.3 * CUBE if h.look == "size" else BALL])
    if h.look == "turn":
        turn, far = np.linspace(-0.5, 0.5, 73) * h.long / h.radius, h.radius * h.mm
        return h.at - h.way * far + np.outer(np.cos(turn) * far, h.way) + np.outer(np.sin(turn) * far, np.cross(h.about, h.way)), np.full(73, HOOP)
    t = np.linspace(0, h.long, 41)
    tip = h.long - t if not h.both else np.minimum(t, h.long - t)
    return h.at + np.outer(t * h.mm, h.way), np.where(tip < HEAD[1], np.maximum(HEAD[0] * tip / HEAD[1], SHAFT), SHAFT)


def box(h, screen, rim):
    """The rectangle round a handle on the screen. screen: world points -> their pixels, and pixels per millimetre there."""
    p, r = beads(h)
    p, scale = screen(p)
    r = (r * h.mm * scale)[:, None] + rim
    return *(p - r).min(0), *(p + r).max(0)


def under(handles, screen, at, reach):
    """Of the handles that a pixel is on, or no farther than reach pixels beside, the one that is nearest on the screen, whatever is in front."""
    best = None, np.inf
    for h in handles:
        p, r = beads(h)
        p, scale = screen(p)
        away = np.linalg.norm(p - at, axis=1) - r * h.mm * scale
        if away.min() <= reach and away.min() < best[1]:
            best = h, away.min()
    return best[0]
