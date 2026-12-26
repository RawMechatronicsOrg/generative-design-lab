"""A torque on the loaded beam: how it is drawn, wound up and added. The web version has the same in twist.ts."""
from copy import deepcopy
from typing import NamedTuple
import numpy as np
from drag import about, angle_gone, usual_force
from scene import Force, tidy, twist_at, within

BACK = 110                         # it begins this far back from the side that is seen, so that its head shows, degrees
SWEEP = 40, 250                    # what it goes round at least and at most


class Bend(NamedTuple):
    """An arrow bent about an axis, from start on, in the world: millimetres and degrees."""
    centre: np.ndarray
    axis: np.ndarray
    start: np.ndarray
    radius: float
    sweep: float


def bend_of(s, f, eye):
    """Half a turn is the usual torque for the beams."""
    b = s.beams[f.beam]
    axis, centre = b.pose[:3, 2] * (-1 if f.dir[2] < 0 else 1), b.pose[:3, 3] + b.pose[:3, 2] * f.at[2]
    to = eye - centre
    front = to - axis * (to @ axis)
    n = np.linalg.norm(front)
    front = front / n if n > 1e-3 * np.linalg.norm(to) else b.pose[:3, 0]
    return Bend(centre, axis, about(front, axis, -BACK), b.size / 2 * (1 if b.round else 2 ** 0.5) + 8 * s.unit, within(180 * f.newtons / s.usual_twist(), *SWEEP))


def along_bend(b, degrees):
    """Its points that are so many degrees from its start."""
    t = np.radians(np.atleast_1d(degrees))[:, None]
    return b.centre + b.radius * (b.start * np.cos(t) + np.cross(b.axis, b.start) * np.sin(t))


def wind(s, k, eye, ray):
    """The head follows the hand round the beam, as often as it goes round. Through nothing it turns the other way."""
    f, b = s.forces[k], bend_of(s, s.forces[k], eye)
    gone, strength, way = angle_gone(b.centre, b.axis, along_bend(b, b.sweep)[0], ray), f.newtons, f.dir
    per_degree = max(s.usual_twist(), strength) / 180
    last = whole = 0.0

    def go(work, hand):
        nonlocal last, whole
        work.active, now = k, gone(hand.ray)
        if now is None:
            return
        whole += (now - last + 180) % 360 - 180                      # the nearest way from where it was
        last, to = now, strength + whole * per_degree
        g = work.scene.forces[k]
        g.newtons, g.dir = within(tidy(abs(to)) if hand.done else float(abs(to)), 0.01, 9999), [0, 0, -way[2]] if to < 0 else way
    return go


def add_load(s, twist):
    """Another load of a kind: like the last one of it, a little farther along the beam, or the usual one. -> its number"""
    b, like = s.beams[s.free], next((f for f in s.forces[::-1] if f.beam == s.free and f.twist == twist), None)
    if like:
        f = deepcopy(like)
        f.at = [0, 0, within(f.at[2] + 1.6 * b.size * (1 if f.at[2] < (b.lo + b.hi) / 2 else -1), b.lo, b.hi)]
    elif twist:
        f = Force(s.free, twist_at(b), [0, 0, 1], s.usual_twist(), "twist", 0.0)
    else:
        x, y = -b.pose[1, :2] if abs(b.pose[1, 2]) < 0.7 else b.pose[0, :2]          # down is across this beam, of a standing one aside
        n = np.hypot(x, y)
        down = [float(x / n), float(y / n), 0.0]
        f = usual_force(s, s.free, b.lo * 0.75 or b.hi * 0.8, down)
    s.forces.append(f)
    return len(s.forces) - 1
