"""Signed distances of the scene in torch (mm, negative inside): the grips, what must stay empty, the room to grow in."""
import numpy as np
import torch
from scipy.spatial import ConvexHull


def _box(p, *half):
    d = torch.stack([p[..., a].abs() - h for a, h in enumerate(half) if h is not None], -1)
    return d.amax(-1).clamp_max(0) + d.clamp_min(0).norm(dim=-1)


def _all(*d):
    """Inside all of them."""
    out = d[0]
    for v in d[1:]:
        out = torch.maximum(out, v)
    return out


def local(p, T):
    """Points p (..., 3) in the frame T (4x4)."""
    T = torch.as_tensor(np.linalg.inv(T), dtype=p.dtype, device=p.device)
    return p @ T[:3, :3].T + T[:3, 3]


def slit(q, beam, half):
    """The slit of a clamp or between two halves, half as wide as asked. It ends a bore radius past the grip: a bridge nearer
    than that would keep the jaws from closing."""
    x, y, z = q.unbind(-1)
    far = z.abs() - beam.grip.length / 2 - beam.r, (y.abs() if beam.grip.style == "halves" else y) - beam.reach - beam.r
    if beam.grip.style == "halves":
        return _all(x.abs() - half, *far)
    return _all(x.abs() - half, beam.r - 0.3 - y, *far)


def grip(q, beam):
    """-> bore, as if it had no end, body, cuts in the body, and where only grown material must not be; q in the grip's frame."""
    x, y, z = q.unbind(-1)
    k, style, L = beam.screw_, beam.grip.style, beam.grip.length
    along = z + beam.grip.at
    beyond = torch.maximum(beam.lo - along, along - beam.hi)        # past the ends of the beam
    ends = z.abs() - L / 2
    tube = torch.hypot(x, y) if beam.round else None
    bore = tube - beam.r if beam.round else _box(q, beam.r, beam.r, None)
    sleeve = tube - beam.outer if beam.round else _box(q, beam.outer, beam.outer, None)
    keep = [_all(sleeve, -ends, beyond)]                            # past the grip the beam runs on bare
    body, cuts = sleeve, [_all(bore, beyond)]
    if style == "clamp":
        body = torch.minimum(body, _all(x.abs() - beam.jaw, y - beam.reach, -y))
        cuts.append(slit(q, beam, beam.slit / 2))
        for s in beam.screws():
            u, v = y - beam.screw, z - float(s)
            rad = torch.hypot(u, v)
            flats = torch.stack([(u * np.cos(t) + v * np.sin(t)).abs() for t in (np.pi / 6, np.pi / 2, 5 * np.pi / 6)]).amax(0) - k.nut
            cuts += [rad - k.hole, _all(rad - k.key, beam.jaw - x.abs()), _all(flats, beam.jaw - k.nut_h - x)]
    elif style == "halves":
        body = torch.minimum(body, _all(x - beam.jaw, -x - beam.base, y.abs() - beam.reach))
        cuts.append(slit(q, beam, beam.slit / 2))
        for s in beam.screws():
            rad = torch.hypot(y.abs() - beam.screw, z - float(s))
            cuts += [_all(rad - k.hole, -x), _all(rad - k.key, beam.jaw - x), _all(rad - k.insert, x, -x - beam.slit / 2 - k.insert_l)]
        keep += [_all(-x, y.abs() - beam.reach - 0.5, ends - 0.5), _all(-x, y.abs() - beam.r - 0.3, beyond)]      # the cap and the beam come off
    elif style == "set":
        body = torch.minimum(body, _all(x.abs() - beam.boss, y - beam.reach, -y))
        for s in beam.screws():
            rad = torch.hypot(x, z - float(s))
            cuts += [_all(rad - k.hole, -y), _all(rad - k.insert, beam.reach - k.insert_l - y), _all(rad - k.key, beam.reach - y)]
    return bore, _all(body, ends), torch.stack(cuts).amin(0), torch.stack(keep).amin(0)


class Room:
    """Convex hull of both grips, moved out by the reach of the scene."""

    def __init__(self, scene, to_grid):
        p = np.concatenate([b.corners() for b in scene.beams]) @ to_grid[:3, :3].T + to_grid[:3, 3]
        self.planes = np.unique(ConvexHull(p).equations.round(6), axis=0)
        self.reach = scene.reach
        self.lo, self.hi = p.min(0) - self.reach, p.max(0) + self.reach

    def __call__(self, p):
        n = torch.as_tensor(self.planes, dtype=p.dtype, device=p.device)
        out = None
        for a, b, c, d in n:                                        # one plane at a time: memory on the fine grid
            v = p[..., 0] * a + p[..., 1] * b + p[..., 2] * c + d
            out = v if out is None else torch.maximum(out, v)
        return out - self.reach


def scene_fields(p, scene, to_world):
    """At points p of a grid whose frame is to_world -> per beam its bore without an end, what is past the ends of the grip, the
    grip and the holes in it; all cuts, other keep-outs. The plastic is glued to the beam where the bore and the ends are negative.

    A grip is cut only by its own bore, slit and screw holes, as the exact solid is. For grown material every cut counts.
    """
    bores, ends, kept, holes, cut, bare = [], [], [], [], None, None
    for b in scene.beams:
        q = local(p, np.linalg.inv(to_world) @ b.frame())
        hole, body, c, k = grip(q, b)
        bores.append(hole)
        ends.append(q[..., 2].abs() - b.grip.length / 2)
        kept.append(torch.maximum(body, -c))
        holes.append(torch.maximum(body, c))
        cut = c if cut is None else torch.minimum(cut, c)
        bare = k if bare is None else torch.minimum(bare, k)
    return bores, ends, kept, holes, cut, bare
