"""The part on the printer's plate: its place there, the rings that turn it and the ways it comes to rest in. The web version has the
same in plate.ts, a change here belongs there too.

The frame of the plate has y up, the build direction, and its origin on the plate under the middle of the part. To the eye the plate stands
still and the part turns on it.
"""
from dataclasses import replace
import numpy as np
from drag import about, angle_gone, signed, stepped
from handles import ring

REST = 6                           # closer than this to a flat side or to an offered way the part comes to lie that way, degrees


def tilted(a, b):
    """The smallest turn that takes direction a to b."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:
        e = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
        e /= np.linalg.norm(e)
        return 2 * np.outer(e, e) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def axes_of(up):
    """Axes for a plate under a part that has not lain on one yet, as columns."""
    e = np.cross(up, np.eye(3)[np.argmin(np.abs(up))])
    e /= np.linalg.norm(e)
    return np.stack([np.cross(up, e), up, e], 1)


def stand(hull, M):
    """Where the origin of the plate with these axes lies under these points, and how much room they take on it."""
    q = hull @ M
    lo, hi = q.min(0), q.max(0)
    return M @ [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2], hi - lo


def rests(scene, ways):
    """The build directions in which it comes to rest, with what is said there: the offered ones, then on a flat side of a grip."""
    flats = []
    for b in scene.beams:
        x, y, z = b.frame()[:3, :3].T
        flats += [z, -z] + ({"clamp": [x, -x, y], "halves": [x, -x, y, -y], "set": [y], "glue": []}[b.grip.style] if b.round else [x, -x, y, -y])
    flats = [(-d, "On a flat side") for d in flats]                  # what is flat goes down
    return [(np.array(up), name) for up, name in ways] + flats


def hoop(size):
    """Radius of the rings round a part of this size, mm."""
    return 0.47 * float(np.linalg.norm(size))


def rings(size, eye, mm):
    """The rings that turn a part of this size, in the frame of the plate: about its two level axes. About the third one it would only turn on the
    plate, which changes nothing. drag of them is of (M, the ways it rests in, ray). mm: millimetres of a pixel at a point."""
    middle = np.array([0, size[1] / 2, 0])
    k, out = mm(middle), []
    for n, name, axis in ((0, "Turn about X", np.array([1.0, 0, 0])), (1, "Turn about Y", np.array([0, 0, -1.0]))):
        h = ring(f"turn{n}", name, middle, axis, eye, hoop(size) / k, k, lambda p, ray: (p, ray), n)
        out.append(replace(h, drag=lambda M, resting, ray, h=h, axis=axis: tilt(h.drag(ray)[0], middle, axis, M, resting, ray)))
    return out


def tilt(at, middle, axis, M, resting, ray):
    """Turns the part about an axis through its middle by a ring that is taken at a point. M: the axes of the plate now; ray: in its frame, as all the rays
    that follow. go() gives the axes of the plate then and what is said beside the hand."""
    gone = angle_gone(middle, axis, at, ray)

    def go(ray, alt, ctrl):
        by = gone(ray)
        if by is None:
            return None
        by = stepped(by, 15) if ctrl else by
        to = about(M, axis, by)                                      # each row is an axis of the joint seen from the plate
        if not alt:
            near = max(resting, key=lambda r: r[0] @ to[:, 1])
            if near[0] @ to[:, 1] > np.cos(np.radians(REST)):
                return tilted(to[:, 1], near[0]) @ to, near[1]
        return to, f"{signed(stepped(by, 1))}°"
    return go
