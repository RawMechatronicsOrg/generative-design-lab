"""What a drag in the view does to the joint: plain functions of the ray under the mouse.

Each of them starts a drag and returns what a move of the mouse does: go(work, hand) brings work.scene to where the hand is now and
returns what is said beside it, or None. work also has active, the force that a drag on the loaded beam moves.

A thing goes with the hand without steps and comes to rest on a round number when the hand lets go: steps of a millimetre or a degree are
jumps of several pixels. With Ctrl it goes by steps all the way.
"""
from collections import namedtuple
import numpy as np
from scene import Force, pose, tidy, within

Hand = namedtuple("Hand", "ray alt ctrl done", defaults=(False,))     # ray: a point and a direction of length 1; done: it lets go
END = 9.0                          # at each end of a grip, on a 25 mm beam: there a drag sets the length instead of sliding it
SNAP = 6                           # closer than this to an axis of the fixed beam a force lies along it, degrees
LEVEL = 0.5                        # an axis that looks shorter than this share of its length points at the eye: a hand on the screen does not mean it
BLEND = 40                         # as far as this it turns before a force is exactly where the hand is, degrees
EDGE = 0.5                         # a circle whose axis is closer than this to square with the ray is seen edge on
WALL, SIZE, LONGEST = (1, 20), (4, 120), 1000                        # what a wall and a beam may measure, how far a beam may reach


def drawn(s):
    """Length of a force's arrow: two beams, whatever its strength. What grows depends on where the forces point and only on the ratio of
    their strengths, so the hand aims them and nothing else."""
    return 50 * s.unit


def grid(s):
    """The step things are moved by."""
    return 1.0 if s.unit > 0.6 else 0.5 if s.unit > 0.3 else 0.1


def stepped(v, step):
    return round(float(np.floor(v / step + 0.5) * step), 4) + 0.0


def follow(v, step, hand):
    return stepped(v, step) if hand.ctrl or hand.done else float(v)


def short(v):
    return f"{round(v, 2):g}"


def signed(v):
    return f"−{short(-v)}" if v < 0 else f"+{short(v)}"


def on_line(ray, start, axis):
    """How far along a line the hand is: at the place nearest to its ray."""
    (p, d), b = ray, axis @ ray[1]
    w, k = start - p, 1 - b * b
    return (b * (d @ w) - axis @ w) / k if k > 1e-4 else 0.0


def on_plane(ray, point, normal):
    p, d = ray
    k = d @ normal
    return p + d * ((point - p) @ normal) / k if abs(k) > 1e-4 else None


def at_end(s, b, point):
    """Whether a drag from this point of a grip sets its length."""
    return abs(b.pose[:3, 2] @ (point - b.frame()[:3, 3])) > b.grip.length / 2 - min(END * s.unit, b.grip.length / 4)


# ---------------------------------------------------------------------------------------------------- a grip
def slide(s, i, ray):
    b = s.beams[i]
    o, axis, at = b.pose[:3, 3], b.pose[:3, 2], b.grip.at
    off = at - on_line(ray, o, axis)

    def go(work, hand):
        c, step = work.scene.beams[i], grid(work.scene)
        c.grip.at = follow(off + on_line(hand.ray, o, axis), step, hand)
        c.hold()
        return f"{signed(stepped(c.grip.at - at, step))} mm"
    return go


def stretch(s, i, point, ray):
    """Another length, by the end that is nearer to the point. The other end stays."""
    b = s.beams[i]
    o, axis = b.pose[:3, 3], b.pose[:3, 2]
    side = 1 if axis @ (point - b.frame()[:3, 3]) > 0 else -1
    other = b.grip.at - side * b.grip.length / 2
    off = b.grip.at + side * b.grip.length / 2 - on_line(ray, o, axis)

    def go(work, hand):
        c, step = work.scene.beams[i], grid(work.scene)
        most = c.hi - other if side > 0 else other - c.lo
        c.grip.length = within(follow(side * (on_line(hand.ray, o, axis) + off - other), step, hand), c.lengths()[0], most)
        c.grip.at = other + side * c.grip.length / 2
        return f"Length {short(stepped(c.grip.length, step))} mm"
    return go


def grow(s, i, out, ray):
    """The wall follows the hand along out, a way off the grip."""
    o, wall = s.beams[i].frame()[:3, 3], s.beams[i].grip.wall
    start = on_line(ray, o, out)

    def go(work, hand):
        g = work.scene.beams[i].grip
        g.wall = within(follow(wall + on_line(hand.ray, o, out) - start, 0.5, hand), *WALL)
        return f"Wall {short(stepped(g.wall, 0.5))} mm"
    return go


def twist(s, i, point, ray):
    """Turns a grip about its beam. It holds on a little where it lies as the beam does."""
    b = s.beams[i]
    start, gone = b.grip.turn, angle_gone(b.frame()[:3, 3], b.pose[:3, 2], point, ray)

    def go(work, hand):
        by = gone(hand.ray)
        if by is None:
            return None
        to, step = start + by, 15 if hand.ctrl else 1
        straight = 90 * stepped(to / 90, 1)
        to = straight if abs(to - straight) < SNAP else follow(to, step, hand)
        work.scene.beams[i].grip.turn = (to + 180) % 360 - 180
        return f"{signed(stepped(work.scene.beams[i].grip.turn, step))}°"
    return go


# ---------------------------------------------------------------------------------------------------- a beam
def put_beam(b, at, R):
    """Moves a beam so that the middle of its grip is at a point, turned to R (world)."""
    b.pose = pose(at - R[:, 2] * b.grip.at, R)


def shift(s, i, k, ray):
    """Along an axis of the fixed beam."""
    o, axis, R = s.beams[i].frame()[:3, 3], s.beams[s.fixed].pose[:3, k], s.beams[i].pose[:3, :3]
    start = on_line(ray, o, axis)

    def go(work, hand):
        step = grid(work.scene)
        by = follow(on_line(hand.ray, o, axis) - start, step, hand)
        put_beam(work.scene.beams[i], o + axis * by, R)
        return f"{'XYZ'[k]} {signed(stepped(by, step))} mm"
    return go


def carry(s, i, eye, ray):
    """Anywhere, square to the line of sight."""
    o, F, R = s.beams[i].frame()[:3, 3], s.beams[s.fixed].pose[:3, :3], s.beams[i].pose[:3, :3]
    facing = (eye - o) / np.linalg.norm(eye - o)
    start = on_plane(ray, o, facing)

    def go(work, hand):
        to, step = on_plane(hand.ray, o, facing), grid(work.scene)
        if to is None:
            return None
        by = [follow(v, step, hand) for v in F.T @ (to - start)]
        put_beam(work.scene.beams[i], o + F @ by, R)
        return "  ".join(f"{n} {signed(stepped(v, step))}" for n, v in zip("XYZ", by)) + " mm"
    return go


def angle_gone(o, axis, point, start):
    """-> the angle that the hand has gone round an axis through o since it was at point, degrees. A circle that is seen edge on is a
    line for the hand: there it goes round as far as it goes along it."""
    r = point - o
    out = r - axis * (r @ axis)
    out /= np.linalg.norm(out)
    side, far = np.cross(axis, out), r @ out
    if abs(start[1] @ axis) < EDGE:
        first = on_line(start, point, side)
        return lambda ray: np.degrees((on_line(ray, point, side) - first) / far)

    def angle(ray):
        q = on_plane(ray, point, axis)
        return None if q is None else np.degrees(np.arctan2(side @ (q - o), out @ (q - o)))
    first = angle(start)

    def gone(ray):
        to = angle(ray)
        return None if to is None else (to - first + 180) % 360 - 180
    return gone


def about(v, axis, degrees):
    """v, or each row of it, turned about an axis."""
    t = np.radians(degrees)
    return v * np.cos(t) + np.cross(axis, v) * np.sin(t) + np.multiply.outer(v @ axis, axis) * (1 - np.cos(t))


def spin(s, i, axis, point, ray):
    """Turns a beam about an axis (world) through the middle of its grip."""
    o, R, gone = s.beams[i].frame()[:3, 3], s.beams[i].pose[:3, :3], angle_gone(s.beams[i].frame()[:3, 3], axis, point, ray)

    def go(work, hand):
        to = gone(hand.ray)
        if to is None:
            return None
        step = 15 if hand.ctrl else 1
        by = follow(to, step, hand)
        put_beam(work.scene.beams[i], o, about(R.T, axis, by).T)
        return f"{signed(stepped(by, step))}°"
    return go


def thicken(s, i, out, ray):
    """The surface of a beam follows the hand along out. Always from the joint as it was, so that there and back again is no change."""
    o, size = s.beams[i].frame()[:3, 3], s.beams[i].size
    start = on_line(ray, o, out)

    def go(work, hand):
        way = on_line(hand.ray, o, out) - start
        guess = within(size + 2 * way, *SIZE)
        b = s.resized(i, guess).beams[i]                             # a loaded beam may have made way: how far its face has come
        moved = (b.frame()[:3, 3] - o) @ out + (b.size - size) / 2
        to = within(follow(size + (guess - size) * way / moved if abs(moved) > 1e-6 else guess, 0.5, hand), *SIZE)
        work.scene = s.resized(i, to)
        return f"Size {short(stepped(to, 0.5))} mm"
    return go


def set_end(s, i, side, value):
    """Where a beam ends. It keeps its grip, and the forces on it."""
    b, half = s.beams[i], s.beams[i].grip.length / 2
    if side > 0:
        b.hi = within(value, b.grip.at + half, LONGEST)
    else:
        b.lo = within(value, -LONGEST, b.grip.at - half)
    for f in s.forces:
        if f.beam == i:
            f.at = [0, 0, within(f.at[2], b.lo, b.hi)]


def extend(s, i, side, ray):
    b = s.beams[i]
    o, axis = b.pose[:3, 3], b.pose[:3, 2]
    off = (b.hi if side > 0 else b.lo) - on_line(ray, o, axis)

    def go(work, hand):
        c, step = work.scene.beams[i], grid(work.scene)
        set_end(work.scene, i, side, follow(off + on_line(hand.ray, o, axis), step, hand))
        return f"Length {short(stepped(c.hi - c.lo, step))} mm"
    return go


# ---------------------------------------------------------------------------------------------------- a force
def usual_force(s, i, z, way):
    """The usual force on a beam, so far along it. A force acts on the axis: beside it, it would twist the beam as well, which nobody sees."""
    return Force(i, [0, 0, float(z)], way, tidy(20 * s.unit ** 2))


def along_beam(s, k, ray):
    """Moves a force along its beam."""
    f = s.forces[k]
    b = s.beams[f.beam]
    o, axis, was = b.pose[:3, 3], b.pose[:3, 2], f.at[2]
    off = was - on_line(ray, o, axis)

    def go(work, hand):
        c, step = work.scene.beams[f.beam], grid(work.scene)
        z = within(follow(off + on_line(hand.ray, o, axis), step, hand), c.lo, c.hi)
        work.active, work.scene.forces[k].at = k, [0, 0, z]
        return f"{signed(stepped(z - was, step))} mm"
    return go


def swing(s, k, axis, point, ray):
    """Turns a force about an axis (world) through its foot. It holds on a little where it lies along an axis of the fixed beam."""
    f = s.forces[k]
    T, F = s.beams[f.beam].pose, s.beams[s.fixed].pose[:3, :3].T
    d, gone = T[:3, :3] @ f.dir / np.linalg.norm(f.dir), angle_gone(T[:3, 3] + T[:3, 2] * f.at[2], axis, point, ray)

    def go(work, hand):
        by = gone(hand.ray)
        if by is None:
            return None
        step = 15 if hand.ctrl else 1
        by = follow(by, step, hand)
        to = about(d, axis, by)
        near = max((*F, *-F), key=lambda v: v @ to)
        if not hand.alt and near @ to > np.cos(np.radians(SNAP)):
            to = near
        work.active, work.scene.forces[k].dir = k, (T[:3, :3].T @ to).tolist()
        return f"{signed(stepped(by, step))}°"
    return go


def _set_way(s, f, d, facing, far, hand):
    """Force f points along d (world). Unless Alt is held it comes to lie along an axis of the fixed beam that it is near to; an axis that leans
    towards the eye looks shorter, so when the hand is as far out as its tip it is enough that the two look alike. far: how far that is, in
    lengths of the arrow; facing: from its foot to the eye."""
    if not hand.alt:
        def off(v):
            """How far apart they are, degrees."""
            flat, seen = (w - facing * (w @ facing) for w in (d, v))
            long = np.linalg.norm(seen)
            alike = flat @ seen / max(np.linalg.norm(flat) * long, 1e-9) if long > LEVEL and far > 0.9 * long else -1
            return np.degrees(np.arccos(np.clip(max(d @ v, alike), -1, 1)))
        F = s.beams[s.fixed].pose[:3, :3].T
        best = min((*F, *-F), key=off)
        d = best if off(best) < SNAP else d
    f.dir = (s.beams[f.beam].pose[:3, :3].T @ d).tolist()


def pull(s, point, eye):
    """A force comes out of the loaded beam where the hand took it, square to the line of sight."""
    i, R, o = s.free, s.beams[s.free].pose[:3, :3], s.beams[s.free].pose[:3, 3]
    z = float((point - o) @ R[:, 2])
    point = o + R[:, 2] * z
    facing = (eye - point) / np.linalg.norm(eye - point)

    def go(work, hand):
        to, s = on_plane(hand.ray, point, facing), work.scene
        if to is None:
            return
        mine = [k for k, f in enumerate(s.forces) if f.beam == i and not f.twist]      # a torque is wound up, not pulled
        if not mine:
            s.forces.append(usual_force(s, i, z, (facing @ R).tolist()))
            mine = [len(s.forces) - 1]
        if work.active not in mine:
            work.active = mine[-1]
        f, v = s.forces[work.active], to - point
        far = np.linalg.norm(v)
        f.at = [0, 0, z]
        if far > 4 * s.unit:
            _set_way(s, f, v / far, facing, far / drawn(s), hand)
    return go


def aim(s, k, ray, eye):
    """The place where the arrow was taken goes with the hand round its foot, on the side of the ball that it was on: towards the eye or away from
    it. Out past the ball it lies square to the line of sight, and comes back on the side of the eye."""
    f = s.forces[k]
    T, d = s.beams[f.beam].pose, np.array(f.dir) / np.linalg.norm(f.dir)
    at, d = T[:3, :3] @ f.at + T[:3, 3], T[:3, :3] @ d
    facing = (eye - at) / np.linalg.norm(eye - at)
    taken = on_line(ray, at, d)
    back = -1 if taken < 0 else 1                                    # by the arrow the other way of a force that goes both ways
    radius, near = max(abs(taken), 0.4 * drawn(s)), 1 if back * d @ facing > -1e-6 else -1

    def way(ray):
        """Where the hand is, seen from the foot, and how far out, in radii."""
        nonlocal near
        (p, v), w = ray, at - ray[0]
        nearest = p + v * (w @ v) - at
        far = np.linalg.norm(nearest) / radius
        if far >= 1:
            near, out = 1, nearest - facing * (nearest @ facing) * min(2 * far - 2, 1)
        else:
            out = nearest - near * v * radius * np.sqrt(1 - far ** 2)
        return out / np.linalg.norm(out), far
    first = way(ray)[0]
    axis, apart = np.cross(first, back * d), lambda v: np.degrees(np.arccos(np.clip(first @ v, -1, 1)))
    axis, off = axis / max(np.linalg.norm(axis), 1e-9), apart(back * d)

    def go(work, hand):
        work.active, (to, far) = k, way(hand.ray)
        to = about(to, axis, off * max(1 - apart(to) / BLEND, 0))    # it does not jump into the hand, but comes to it on the way
        _set_way(work.scene, work.scene.forces[k], back * to, facing, far, hand)
    return go


def way_of(s, f):
    """Where a force points, seen from the fixed beam."""
    return s.beams[s.fixed].pose[:3, :3].T @ s.beams[f.beam].pose[:3, :3] @ f.dir / np.linalg.norm(f.dir)


def set_way(s, f, k, value):
    """Sets one of its three parts, the other two keep their ratio. A force along that axis has no others to turn to and stays."""
    d, v = way_of(s, f), within(value, -1, 1)
    d[k] = 0
    rest = np.linalg.norm(d)
    if rest > 1e-6 or abs(v) == 1:
        d *= 0 if abs(v) == 1 else (1 - v * v) ** 0.5 / rest
        d[k] = v
        f.dir = (s.beams[f.beam].pose[:3, :3].T @ s.beams[s.fixed].pose[:3, :3] @ d).tolist()
