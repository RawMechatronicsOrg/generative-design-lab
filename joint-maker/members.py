"""Which voxels a surface may leave outside, and which it may not: a corner can be rounded off, a strut cannot be cut.

The voxels are taken as a lattice of points. Of the points outside the surface every one goes that can go without a change of how
the rest hangs together: nothing falls apart, no hole opens and none closes. The points that cannot go are missing in the surface, and
so are those far outside: a thin web can be eaten away from its edge and still hang together.
"""
import numpy as np
from scipy import ndimage

AROUND = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
far = lambda p, q: max(abs(a - b) for a, b in zip(p, q))
way = lambda p, q=(0, 0, 0): sum(abs(a - b) for a, b in zip(p, q))
bits = lambda these: sum(1 << a for a, p in enumerate(AROUND) if these(p))
# of the 26 points around one, as bits: those that touch each of them, those beside it, those with a side to the middle, and the 18 nearest
TOUCH = [bits(lambda q: far(p, q) == 1) for p in AROUND]
NEAR = bits(lambda p: way(p) < 3)
BESIDE = [bits(lambda q: way(p, q) == 1) & NEAR for p in AROUND]
SIDES = [1 << a for a, p in enumerate(AROUND) if way(p) == 1]


def flood(some, first, to):
    seen = todo = first
    while todo:
        a = (todo & -todo).bit_length() - 1
        todo &= todo - 1
        new = to[a] & some & ~seen
        seen, todo = seen | new, todo | new
    return seen


def simple(some):
    """Whether a point can go, given those of the 26 around it that are there: they hang together, and so does what is free beside it."""
    if not some or flood(some, some & -some, TOUCH) != some:
        return False
    free = ~some & NEAR
    sides = [s for s in SIDES if s & free]
    return bool(sides) and all(flood(free, sides[0], BESIDE) & s for s in sides)


def lattice(x):
    """Voxels as twice as many points along each axis: at 2 i + 1 their middles, and between them what lies between two, four or
    eight that are all there."""
    y = np.zeros([2 * n + 1 for n in x.shape], bool)
    y[1::2, 1::2, 1::2] = x
    for a in range(3):
        at = lambda s: tuple(s if b == a else slice(None) for b in range(3))
        y[at(slice(2, -1, 2))] = y[at(slice(1, -2, 2))] & y[at(slice(3, None, 2))]
    return y


def missing(there, depth, level, limit):
    """The points that are there and outside (depth > level) and that cannot go or are farther out than limit, with the other outside
    ones up to three steps from them: a strut comes back as wide as it was."""
    out = there & (depth > level)
    at = np.argwhere(out)
    at = at[np.argsort(-depth[out], kind="stable")]                # the farthest first
    step = np.array([there.shape[1] * there.shape[2], there.shape[2], 1])
    left, flat = bytearray(there.astype(np.uint8).tobytes()), (np.array(AROUND) @ step).tolist()
    todo, before, stay = (at @ step).tolist(), None, (depth > limit).ravel()
    while todo != before:
        before, todo = todo, []
        for p in before:
            if not stay[p] and simple(sum(1 << a for a, o in enumerate(flat) if left[p + o])):
                left[p] = 0
            else:
                todo.append(p)
    need = np.zeros(there.size, bool)
    need[todo] = True
    need = need.reshape(there.shape)
    return ndimage.binary_dilation(need, np.ones((3, 3, 3), bool), 3, mask=out) if todo else need
