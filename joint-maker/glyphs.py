"""How the handles look: light with a dark rim, so that they show on everything."""
import numpy as np
from handles import BALL, CUBE, HEAD, HOOP, SHAFT
from parts import actor, along, matrix, polydata, sharp

RIM = 2                                                              # of the dark round everything, pixels


def _grid(rings):
    """The skin over rings of equally many points (m, n, 3), seen from outside when they turn left on the way up."""
    m, n = rings.shape[:2]
    k = np.arange((m - 1) * n).reshape(m - 1, n)
    a, b, c, d = k, np.roll(k, -1, 1), k + n, np.roll(k, -1, 1) + n
    return rings.reshape(-1, 3), np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((a, b, d), (a, d, c))])


def _turned(*profile):
    """A body of revolution about z through these (radius, z), from below."""
    t, (r, z) = np.linspace(0, 2 * np.pi, 24, endpoint=False), np.array(profile, float).T
    return _grid(np.stack([np.outer(r, np.cos(t)), np.outer(r, np.sin(t)), np.outer(z, np.ones(24))], -1))


def _rod(r, lo, hi):
    return _turned((0, lo), (r, lo), (r, hi), (0, hi))


def _head(tip, pad):
    """With its point at tip."""
    lo = tip - HEAD[1] - 0.7 * pad
    return _turned((0, lo), (HEAD[0] + 1.2 * pad, lo), (0, tip + 1.7 * pad))


def _placed(part, R, t=(0, 0, 0)):
    return part[0] @ np.array(R, float).T + t, part[1]


def picture(h, pad=0.0):
    """A handle, fatter by pad, in pixels: points and triangles. An arrow and a cube lie along z, a ring about it with the middle of its arc on x."""
    if h.look == "move":
        parts = [_rod(SHAFT + pad, HEAD[1] / 2 if h.both else -pad, h.long - HEAD[1] / 2), _head(h.long, pad)]
        if h.both:
            parts.append(_placed(_head(0, pad), np.diag([1, -1, -1])))
    elif h.look == "size":
        c = CUBE + pad
        t = np.radians([45, 135, 225, 315])
        square = lambda r, z: np.c_[r * np.cos(t), r * np.sin(t), np.full(4, z)]
        parts = [_grid(np.stack([square(r, z) for r, z in ((0, -c), (2 ** 0.5 * c, -c), (2 ** 0.5 * c, c), (0, c))]))]
        if h.long > CUBE:
            parts.append(_rod(1.4 + 0.8 * pad, -h.long, -CUBE))
    elif h.look == "free":
        t = np.linspace(-np.pi / 2, np.pi / 2, 13)
        parts = [_turned(*zip((BALL + pad) * np.cos(t), (BALL + pad) * np.sin(t)))]
    else:
        half = h.long / 2 / h.radius
        t, u = np.linspace(-half, half, 65), np.linspace(0, 2 * np.pi, 13)[:-1]
        r = h.radius + (HOOP + pad) * np.cos(u)
        parts = [_grid(np.stack([np.outer(np.cos(t), r) - h.radius, np.outer(np.sin(t), r), np.outer(np.ones(65), -(HOOP + pad) * np.sin(u))], -1))]
    first = np.cumsum([0] + [len(v) for v, _ in parts])
    return np.concatenate([v for v, _ in parts]), np.concatenate([f + n for (_, f), n in zip(parts, first)])


class Glyph:
    """A handle as it is drawn."""

    def __init__(self, renderer, rim):
        self.rim, self.face, self.key = actor(renderer, rim, flat=True), actor(renderer, (1, 1, 1)), None
        self.rim.GetProperty().FrontfaceCullingOn()                  # of the fatter one only what shows beside the other
        self.face.GetProperty().SetAmbient(0.42)
        self.face.GetProperty().SetDiffuse(0.6)
        self.face.GetProperty().SetSpecular(0)

    def set(self, h, colour):
        key = h.look, h.both, round(h.long), round(h.radius)
        if key != self.key:
            self.key = key
            self.face.GetMapper().SetInputData(sharp(polydata(*picture(h)), 40))
            self.rim.GetMapper().SetInputData(polydata(*picture(h, RIM)))
        T = np.eye(4)
        T[:3, :3] = h.mm * (np.stack([h.way, np.cross(h.about, h.way), h.about], 1) if h.look == "turn" else along(h.way))
        T[:3, 3] = h.at
        for a in (self.rim, self.face):
            a.SetUserMatrix(matrix(T))
        self.face.GetProperty().SetColor(*colour)
        self.show(True)

    def show(self, on):
        for a in (self.rim, self.face):
            a.SetVisibility(on)
