"""The finished look: the grown body as a smooth spline surface, with round fillets where it meets the grips.

A coarse net of quads is laid over the grown body and taken as the control net of a Catmull-Clark surface, which is a
bicubic B-spline wherever four quads meet. The net is fitted so that the surface follows the body, held back by the
bending of the net. The spline surface then becomes a distance field again and is joined to the exact grips by a union
whose crease is a circular arc of the asked radius.
"""
import numpy as np
import open3d as o3d
import torch
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from skimage.measure import euler_number, marching_cubes
from fem import DEV
from skin import LIP, smin


def join(d, grip, r, wall):
    """The body d joined to the exact surface of a grip by an arc of radius r. The arc ends on the grip's face at the distance r
    from the body; past that the surface dives under the bare face, which is drawn exactly elsewhere."""
    r = max(r, 0.05 * wall)
    away = ((d - r) / (0.5 * r)).clamp(0, 1)
    return round_union(d, grip + wall * (0.015 + 0.16 * away), r)


def round_union(a, b, r):
    """Union of two distances whose crease is an arc of radius r."""
    u = torch.stack([(r - a).clamp_min(0), (r - b).clamp_min(0)])
    return torch.maximum(torch.full_like(a, r), torch.minimum(a, b)) - u.norm(dim=0)


MENDS = 3                                                            # rounds of putting torn members back


def torn(G, raw, grips, step, wall):
    """Where members that are in raw are pinched off in G, or less than half as thick, 1 there and 0 two walls away; None if there are
    none. Lost is a member where the middle of it is, the samples that lie as deep in raw as any beside them, and where what is left around
    that place falls apart, with the grips or but for them, or where a hole of the part or a joint of two pieces went with it, as with a
    short bar between two that hang together close by. A sharp edge that became round does neither. grips: their distances, they are always
    there."""
    deep = -torch.nn.functional.max_pool3d(-raw[None, None], 3, 1, 1)[0, 0]
    solid, stays = (raw < 0) | (grips < 0), (grips < 0) | (raw < 0) & (G < 0.5 * raw)
    lost = (solid & ~stays & (raw <= deep + 0.35 * step)).cpu().numpy()
    left, grown = ((grips < 0) | (G < 0)).cpu().numpy(), (stays & (grips >= 0)).cpu().numpy()
    solid, stays, around = solid.cpu().numpy(), stays.cpu().numpy(), np.ones((3, 3, 3), bool)
    apart = lambda left: (np.bincount(ndimage.label(left, around)[0].ravel())[1:] > 1).sum() > 1        # one sample is no piece
    joins = lambda left, back: euler_number(left | back, 3) < euler_number(left, 3)
    places, _ = ndimage.label(lost, around)
    for i, at in enumerate(ndimage.find_objects(places)):
        box = tuple(slice(max(s.start - 4, 0), s.stop + 4) for s in at)
        place, there = places[box] == i + 1, left[box]
        near = ndimage.binary_dilation(place, around, 3, mask=solid[box])
        if not (apart(near & stays[box]) or apart(near & grown[box]) or (place & ~there).any() and joins(there, near & ~there)):
            lost[box] &= ~place
    if not lost.any():
        return None
    away = ndimage.distance_transform_edt(~lost) * step / wall
    return torch.as_tensor(2 - away, dtype=torch.float32, device=raw.device).clamp(0, 1)


CORNERS = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def _sheets():
    """For every pattern of inside corners of a cell: which connected group each corner is in, and how many there are."""
    near = np.abs(CORNERS[:, None] - CORNERS[None]).sum(-1) == 1
    group, count = np.zeros((256, 8), int), np.zeros(256, int)
    for case in range(256):
        inside = [c for c in range(8) if case >> c & 1]
        seen = {}
        for c in inside:
            if c not in seen:
                stack = [c]
                while stack:
                    a = stack.pop()
                    if a not in seen:
                        seen[a] = count[case]
                        stack += [b for b in inside if near[a, b]]
                count[case] += 1
        for c, k in seen.items():
            group[case, c] = k
    return group, count


GROUP, COUNT = _sheets()


def untangled(F, s):
    """F without places where the surface touches itself: a side of a cell of which only two opposite corners are inside is passed by two sheets
    in one edge. There the outer corner that is nearer to the body goes in as well, which joins them."""
    F = F.copy()
    while True:
        done = True
        for u, w in ((0, 1), (1, 2), (0, 2)):
            G = np.moveaxis(F, (u, w), (0, 1))                       # a view: what is set here is set in F
            a, b, c, d = G[:-1, :-1], G[1:, 1:], G[1:, :-1], G[:-1, 1:]
            for p, q, x, y in ((a, b, c, d), (c, d, a, b)):
                on = (np.maximum(p, q) < 0) & (np.minimum(x, y) >= 0)
                if on.any():
                    done, first = False, x <= y
                    x[on & first] = -1e-3 * s
                    y[on & ~first] = -1e-3 * s
        if done:
            return F


def surface_net(F, lo, s):
    """Quads around the cells where F changes sign: vertices, quads. A dual of marching cubes, with even faces; a cell that two
    sheets of the surface pass gets a vertex for each."""
    n = np.array(F.shape) - 1
    v = np.stack([F[i:i + n[0], j:j + n[1], k:k + n[2]] for i, j, k in CORNERS], -1)
    case = ((v < 0) << np.arange(8)).sum(-1)
    live = (case > 0) & (case < 255)
    first, code, v = np.full(n, -1), case[live], v[live]
    first[live] = np.concatenate([[0], np.cumsum(COUNT[code])[:-1]]) if live.any() else 0
    total, count, start = np.zeros((COUNT[code].sum(), 3)), np.zeros(COUNT[code].sum()), first[live]
    for a in range(8):                                               # mean of the crossings on the twelve edges
        for b in range(8):
            d = CORNERS[b] - CORNERS[a]
            if np.abs(d).sum() == 1:
                x = (v[:, a] < 0) & (v[:, b] >= 0)
                at = start[x] + GROUP[code[x], a]
                np.add.at(total, at, CORNERS[a] + (v[x, a] / (v[x, a] - v[x, b]))[:, None] * d)
                np.add.at(count, at, 1)
    where = np.repeat(np.argwhere(live), COUNT[code], 0)
    p = lo + (where + total / count[:, None]) * s
    quads = []
    for axis in range(3):
        u, w = (axis + 1) % 3, (axis + 2) % 3
        a = np.moveaxis(F, (axis, u, w), (0, 1, 2))
        inside, out = a[:-1, 1:-1, 1:-1] < 0, a[1:, 1:-1, 1:-1] < 0
        for end, x in ((0, inside & ~out), (1, ~inside & out)):      # end: which end of the grid edge is inside
            k = np.argwhere(x)
            q = []
            for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):          # the four cells round the edge
                cell, corner = np.empty((len(k), 3), int), np.zeros(3, int)
                cell[:, axis], cell[:, u], cell[:, w] = k[:, 0], k[:, 1] + du, k[:, 2] + dw
                corner[axis], corner[u], corner[w] = end, 1 - du, 1 - dw
                c = tuple(cell.T)
                q.append(first[c] + GROUP[case[c], corner @ (4, 2, 1)])
            q = np.stack(q, 1)
            quads.append(q[:, ::-1] if end else q)
    return p, np.concatenate(quads)


def _edges(quads):
    e = np.sort(np.stack([quads, np.roll(quads, -1, 1)], -1).reshape(-1, 2), 1)
    e, of, times = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    return e, of.reshape(-1, 4), times


def refine(quads, n):
    """One Catmull-Clark step on a closed net of n points: matrix from old points to new ones, new quads."""
    e, of, _ = _edges(quads)
    f = len(quads)
    ones = lambda rows, cols, shape: sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape)
    face = ones(np.repeat(np.arange(f), 4), quads.ravel(), (f, n)) / 4
    ends = ones(np.repeat(np.arange(len(e)), 2), e.ravel(), (len(e), n)) / 2
    sides = ones(of.ravel(), np.repeat(np.arange(f), 4), (len(e), f)) / 2
    edge = (ends + sides @ face) / 2
    k = np.bincount(quads.ravel(), minlength=n).astype(float)       # valence
    around_f = ones(quads.ravel(), np.repeat(np.arange(f), 4), (n, f))
    around_e = ones(e.ravel(), np.repeat(np.arange(len(e)), 2), (n, len(e)))
    D = sparse.diags(1 / k)
    point = D @ (D @ around_f @ face + 2 * D @ around_e @ ends + sparse.diags(k - 3))
    a = np.arange(f) + n + len(e)
    new = np.concatenate([np.stack([quads[:, i], n + of[:, i], a, n + of[:, i - 1]], 1) for i in range(4)])
    return sparse.vstack([point, edge, face]).tocsr(), new


def _triangles(quads):
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


SPECK = 0.03                       # a piece of a surface with a smaller share of its points than this does not count


class _Target:
    """Distance to a triangle mesh and the nearest points on it."""

    def __init__(self, v, f):
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))

    def nearest(self, p):
        return self.scene.compute_closest_points(o3d.core.Tensor(p.astype(np.float32)))["points"].numpy()

    def distance(self, p):
        return self.scene.compute_signed_distance(o3d.core.Tensor(p.astype(np.float32)), nsamples=3).numpy()


def _kind(n, faces):
    """Of a closed surface: whether every edge joins two faces, how many pieces it has, and its Euler number, which tells the
    handles: a lost or a grown-together member changes it."""
    e = np.sort(np.stack([faces, np.roll(faces, -1, 1)], -1).reshape(-1, 2), 1)
    e, times = np.unique(e, axis=0, return_counts=True)
    return bool((times == 2).all()), _pieces(n, faces)[0], n - len(e) + len(faces)


def _pieces(n, faces):
    """For every one of n points the number of the piece of the surface it belongs to."""
    e = np.stack([faces, np.roll(faces, -1, 1)], -1).reshape(-1, 2)
    return sparse.csgraph.connected_components(sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)


def _large(points, faces):
    """A surface without its specks: lumps that sit on a grip or on a thread and hand next to nothing on, and little hollows. The net
    would need patches as small as they are."""
    if not len(faces):
        return points, faces
    n, of = _pieces(len(points), faces)
    stay = np.bincount(of, minlength=n)[of] >= SPECK * len(points)
    return points[stay], (np.cumsum(stay) - 1)[faces[stay[faces[:, 0]]]]


class Fair:
    """The grown body as a spline surface. skin: of the live shape; tol: how far it may leave the raw shape, mm. The patches
    are as large as that allows. Where every one of them loses a little of the shape, the first one that is near enough is taken: what
    that matters shows when it is solved."""

    def __init__(self, live, skin, tol, stiff=0.35, stop=lambda: None):
        m = live.m
        self.skin, h, wall = skin, m.h / 2, m.scene.wall
        twice = lambda a: a.repeat(2, 0).repeat(2, 1).repeat(2, 2)
        grown = twice(live.x & ~live.nd)
        # let into the grips by half a wall, so that the body crosses their faces cleanly
        grip = twice((m.lab == 2) | (m.bore > 0))
        solid = grown | ((ndimage.distance_transform_edt(~grown) * h <= 0.5 * wall + h) & grip)
        # slits and screw holes are cut exactly later on: the surface runs over them as if they were not there
        wide = ndimage.distance_transform_edt(~np.pad(solid, 6)) <= 3.2
        solid |= twice(m.gaps) & (ndimage.distance_transform_edt(wide) > 3.2)[6:-6, 6:-6, 6:-6]
        # the inside of a grip that is grown over on all sides is no hollow of the body
        empty, _ = ndimage.label(~np.pad(solid, 1))
        solid |= grip & (empty != empty[0, 0, 0])[1:-1, 1:-1, 1:-1]
        f = ndimage.gaussian_filter(np.pad(solid.astype(np.float32), 8), 1.7)
        v, t, _, _ = marching_cubes(0.5 - f, 0.0)
        v, t = _large(m.origin + (v - 8 + 0.5) * h, t)
        self.target = _Target(v, t)
        _, pieces, euler = _kind(len(v), t)
        lo, hi, few = v.min(0) - 1, v.max(0) + 1, v[:: max(len(v) // 20000, 1)]
        best = spare = None                                         # spare: it follows the body but for a speck, a loose end or a thread that breaks
        count = 0                                                   # points of the last net
        for s in max(6 * tol, 2.2 * m.h) * 0.82 ** np.arange(16):
            # thin places need small patches, but there is an end to it: later where the best so far is still far off
            if s < 0.5 * m.h or (best or spare) and count > (5000 if (best or spare)[0] < 2 * tol else 12000):
                break
            stop()
            for shift in (0.0, 0.37):
                ax = [np.arange(a - (1 + shift) * s, b + 2 * s, s) for a, b in zip(lo, hi)]
                F = untangled(self.target.distance(np.stack(np.meshgrid(*ax, indexing="ij"), -1).astype(np.float32)), s)
                net, quads = surface_net(F, np.array([a[0] for a in ax]), s)
                net, quads = _large(net, quads)
                closed, n, chi = _kind(len(net), quads) if len(quads) else (False, 0, 0)
                if not closed or n != pieces:                        # two sheets touch in one cell, or a piece is lost
                    continue
                self.net, self.quads, self.patch, count = net, quads, s, len(net)
                self._fit(stiff)
                away = np.abs(_Target(self.points, _triangles(self.faces)).distance(few))
                back = np.abs(self.target.distance(self.points))
                off = float(max(np.quantile(away, 0.99), np.quantile(back, 0.99)))
                # a member broke or a gap closed, and not just a speck of one; or a thin place got lost altogether
                found = off, self.net, self.quads, self.points, self.faces, s
                if away.max() > (2.5 if chi == euler else 1.5) * tol:
                    if (spare is None or off < spare[0]) and max(np.quantile(away, 1 - SPECK), np.quantile(back, 0.99)) <= tol:
                        spare = found
                elif best is None or off < best[0]:
                    best = found
                break
            if best and best[0] <= tol:
                break
        best = best or spare
        if best is None:
            raise ValueError("every smooth surface loses a part of the shape")
        self.off, self.net, self.quads, self.points, self.faces, self.patch = best
        self.most = 1.2 * max(wall, m.h)
        self.close = self.off <= tol

    def _fit(self, stiff):
        q, n = self.quads, len(self.net)
        M, parts = sparse.identity(n, format="csr"), n
        for _ in range(2):
            S, q = refine(q, parts)
            M, parts = S @ M, S.shape[0]
        e, _, _ = _edges(self.quads)
        w = sparse.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
        L = sparse.identity(n) - sparse.diags(1 / np.asarray(w.sum(1)).ravel()) @ w
        A = splu((M.T @ M + stiff * len(q) / n * (L.T @ L) + 1e-6 * sparse.identity(n)).tocsc())
        c = self.net
        for _ in range(6):
            p = M @ c
            c = A.solve(M.T @ self.target.nearest(p))
        S, q = refine(q, parts)
        self.points, self.faces, self.net = S @ (M @ c), q, c

    def field(self, fillet, cm3, raw):
        """On the skin's grid: the spline body with fillets to the grips, moved in or out to keep the volume. raw: the shape as it grew,
        there: where the spline has pinched a thin member off, that is what stays of it."""
        k = self.skin
        body = _Target(self.points, _triangles(self.faces))
        ax = [k.lo[a] + np.arange(k.shape[a]) * k.fine for a in range(3)]
        d = torch.as_tensor(body.distance(np.stack(np.meshgrid(*ax, indexing="ij"), -1).astype(np.float32)), device=DEV)

        def fit(keep):
            lo, hi = -self.most, self.most
            for _ in range(10):
                self.out = (lo + hi) / 2
                G = self._join(d - self.out, fillet, raw, keep)
                lo, hi = (lo, self.out) if k.volume(k.part(G)) > cm3 else (self.out, hi)
            return G
        G, keep = fit(None), None
        for _ in range(MENDS):                                     # what comes back takes volume from the rest, which may tear for it
            more = torn(G, raw, k.nd, k.fine, k.wall)
            if more is None:
                break
            keep = more if keep is None else torch.maximum(keep, more)
            G = fit(keep)
        return G

    def _join(self, d, r, raw, keep):
        k = self.skin
        a = join(d, k.nd, r, k.wall)
        if keep is not None:
            a = torch.lerp(a, smin(a, raw, 0.3 * k.wall), keep)
        return torch.maximum(-smin(-a, k.ko - 0.06 * k.wall, LIP * k.wall), k.box)
