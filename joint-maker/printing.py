"""How to lay the joint on the printer: what a build direction does to the layers and what supports it takes, and the ones to offer.

Layers part when they are pulled along the build direction n: the pull at a point is n.S.n of the stress S there. A direction
is judged by the hardest pull anywhere and by the mean pull over the layer that carries most of it, which is small when
the loaded layers are large. Supports fill the space under everything that hangs, down to the plate or to the part below.
"""
import numpy as np
import torch
from scipy.spatial import ConvexHull
import solids
from fem import DEV
from fields import local, scene_fields

SPREAD = 700                       # directions tried on the half sphere
FEW = 60_000                       # voxels a direction is judged on
LEAN = 50.0                        # degrees from vertical a surface may lean before it counts as hanging
TOP = 0.998                        # the hardest pull is this quantile: single voxels at a glued edge do not count
PATCH, THIN = 5, 0.15              # samples of the skin to a side of a patch of the surface; less of one is an edge that the grid rounds off
EQUAL = 1.05                       # ways are equally strong up to this ratio: another grid under the stresses changes them by as much
NEARLY = 1.2, 0.01                 # as few supports: up to this ratio, which is how good the estimate is, and this share of the part
SAVE = 0.03                        # every next step saves at least this share of the supports of the strongest way
FOOT = 0.05                        # least area a part stands on, in volume^(2/3): on a corner it would fall over
FLAT = 0.01                        # and least area of it that lies flat on the plate: with less the first layer hardly holds
NEAR, STAND = 22.0, 1.25           # a flat side stands in for directions so near to it, degrees, unless it is so many times weaker
BEND = 0.8                         # a way between the two ends is offered if it gives up less than this share of what they differ in
WARM = 2.5                         # the colours of the pull end at so many times the hardest one of the strongest way


def frame(up):
    """Rotation whose columns are x, y of the plate and the build direction, in world axes."""
    d = np.asarray(up, float) / np.linalg.norm(up)
    e = np.cross(np.eye(3)[np.argmin(np.abs(d))], d)
    e /= np.linalg.norm(e)
    return np.stack([e, np.cross(d, e), d], 1)


def pull(sig, forces, both, n):
    """The hardest pull along n (m, 3) at every point: (points, m). All loads act at once, each in the worst of its own directions there; one
    that presses the layers together takes from the others. sig: per force (3, 6, points)."""
    n = torch.as_tensor(n, dtype=torch.float32, device=DEV)
    c = torch.stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2, 2 * n[:, 0] * n[:, 1], 2 * n[:, 1] * n[:, 2], 2 * n[:, 2] * n[:, 0]])
    out = None
    for s, (_, axis, _, spread), two in zip(sig, forces, both):
        g = torch.einsum("kcp,cm->kpm", s, c)                       # pull for the force along x, y, z: linear in its direction
        a = torch.as_tensor(np.asarray(axis) / np.linalg.norm(axis), dtype=torch.float32, device=DEV)
        size = g.norm(dim=0)
        off = torch.arccos((torch.einsum("kpm,k->pm", g, a) / size.clamp_min(1e-20)).clamp(-1, 1))
        if two:
            off = torch.minimum(off, np.pi - off)
        h = size * torch.cos((off - np.radians(min(spread, 90.0))).clamp_min(0))          # the worst direction inside the cone
        out = h if out is None else out + h
    return out.clamp_min(0)


class Strain:
    """Stress of the solved part, ready to be asked about build directions (grid frame of the check)."""

    def __init__(self, check, solid):
        m = check.m
        near = torch.nn.functional.max_pool3d(torch.as_tensor(m.bore > 0, device=DEV)[None, None].float(), 3, 1, 1)[0, 0] > 0
        self.m, self.solid = m, torch.as_tensor(solid, device=DEV)
        self.use = self.solid & ~near                                # the glued edge of a bore is a singular line of the model
        self.p = m.p[self.solid]
        self.inner = self.use[self.solid]
        self.sig = [self._even(s) for s in m.stresses(solid)]
        self.forces = m.forces()
        self.both = [f.steady == 0 for f in m.scene.acting()]          # as often from the other side

    def _even(self, s):
        """Stress averaged over about a wall's thickness: a corner or the edge of a bore is a singular point of the model, and
        what a layer holds there depends on its surroundings anyway."""
        r = max(round(0.45 * self.m.scene.wall / self.m.h), 1)
        box = lambda f: torch.nn.functional.avg_pool3d(f[None, None], 2 * r + 1, 1, r)[0, 0]
        w = torch.zeros(self.solid.shape, device=DEV)
        w[self.solid] = self.inner.float()
        near, out = box(w).clamp_min(1e-6)[self.solid], torch.empty_like(s)
        for i in range(3):
            for j in range(6):
                f = torch.zeros_like(w)
                f[self.solid] = s[i, j] * self.inner
                out[i, j] = box(f)[self.solid] / near
        return out

    def judge(self, dirs):
        """dirs (m, 3) in world axes -> the hardest pull and the mean pull of the worst layer, MPa, per direction."""
        n = np.atleast_2d(dirs) @ self.m.world[:3, :3]
        idx = torch.nonzero(self.inner)[:, 0]
        every = max(len(idx) // FEW, 1)
        idx = idx[torch.randperm(len(idx), device=DEV, generator=torch.Generator(DEV).manual_seed(1))[:len(idx) // every]]
        p, sig, thick = self.p[idx], [s[:, :, idx] for s in self.sig], 2.5 * self.m.h
        out = []
        for i in range(0, len(n), 40):
            t = pull(sig, self.forces, self.both, n[i:i + 40])
            hard = t.kthvalue(int(TOP * len(t)), dim=0).values
            z = p @ torch.as_tensor(n[i:i + 40], dtype=torch.float32, device=DEV).T
            # across a flat side whole rows of voxels lie on the border of two layers: a little more, so that no rounding decides
            k = ((z - z.amin(0)) / thick + 0.02).long()
            rows = int(k.max()) + 1
            total = torch.zeros(rows, t.shape[1], device=DEV).scatter_add_(0, k, t)
            count = torch.zeros(rows, t.shape[1], device=DEV).scatter_add_(0, k, torch.ones_like(t))
            mean = torch.where(count > 0.05 * count.amax(0), total / count.clamp_min(1), 0)
            out.append(torch.stack([hard, mean.amax(0)], 1))
        return torch.cat(out).cpu().numpy()

    def field(self, up):
        """Pull between the layers on the grid, MPa, averaged over a voxel each way and carried that far outside the part."""
        n = np.asarray(up)[None] @ self.m.world[:3, :3]
        f, w = torch.zeros((2, *self.solid.shape), device=DEV)
        f[self.solid] = pull(self.sig, self.forces, self.both, n)[:, 0] * self.inner
        w[self.solid] = self.inner.float()
        for _ in range(2):                                          # twice a box is nearly a bell
            f, w = (torch.nn.functional.avg_pool3d(a[None, None], 3, 1, 1)[0, 0] for a in (f, w))
        return f / w.clamp_min(1e-6)

    def paint(self, points, up):
        """Pull between the layers at world points, MPa."""
        f, q = self.field(up), local(torch.as_tensor(points, dtype=torch.float32, device=DEV), self.m.world)
        u = ((q - torch.as_tensor(self.m.origin, dtype=torch.float32, device=DEV)) / self.m.h / torch.tensor(f.shape, device=DEV) * 2 - 1).flip(-1)
        return torch.nn.functional.grid_sample(f[None, None], u[None, None, None], align_corners=False, padding_mode="zeros").reshape(-1).cpu().numpy()


class Body:
    """What goes on the plate: the grown material with the grips, without the caps of grips in halves, which lie beside it.

    F: the whole of it on the samples of the skin; v, f: its surface, world; tips: that and the sharp corners of the grips, which a
    grid rounds off; cm3: its volume."""

    def __init__(self, scene, skin, F):
        self.skin, tips = skin, []
        ax = [torch.as_tensor(lo + skin.fine * np.arange(n), dtype=torch.float32, device=DEV) for lo, n in zip(skin.lo, skin.shape)]
        p = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1)
        for b, kept in zip(scene.beams, scene_fields(p, scene, skin.world)[2]):
            g = solids.grip(b)
            if b.grip.style == "halves":
                g, kept = g.trim_by_plane((-1, 0, 0), 0), torch.maximum(kept, local(p, np.linalg.inv(skin.world) @ b.frame())[..., 0])
            F = torch.minimum(F, kept)
            tips.append(solids.arrays(g.transform(b.frame()[:3]))[0])
        self.F, self.cm3 = F, skin.volume(F)
        self.v, _, self.f = skin.mesh(F)
        self.tips = torch.as_tensor(np.concatenate([self.v, *tips]), dtype=torch.float32, device=DEV)
        self._patches()

    def _patches(self):
        """The surface in small patches that look one way each: their middles and normals in the frame of the skin, in samples, and areas."""
        t = self._inside(torch.as_tensor(self.v, device=DEV))[torch.as_tensor(self.f, device=DEV)]
        n, mid = torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2, t.mean(1)
        look = (n / n.abs().amax(1, keepdim=True).clamp_min(1e-12)).round() + 1          # the nearest of 26 directions
        key = 0
        for a in (*(mid / PATCH).long().T, *look.long().T):
            key = key * (max(self.skin.shape) + 2) + a
        key = torch.unique(key, return_inverse=True)[1]
        add = lambda a: torch.zeros(int(key.max()) + 1, 3, device=DEV).index_add_(0, key, a)
        size = n.norm(dim=1, keepdim=True)
        mid, n = add(mid * size) / add(size.expand(-1, 3)), add(n)
        area = n.norm(dim=1)
        big = area > THIN * PATCH ** 2
        self.mid, self.area, self.n = mid[big], area[big], n[big] / area[big, None]

    def hull(self):
        """The points that it can stand on."""
        p = self.tips.cpu().numpy()
        return p[ConvexHull(p).vertices]

    def _inside(self, p):
        """World points in the frame of the skin, in samples."""
        return (local(p, self.skin.world) - torch.as_tensor(self.skin.lo, dtype=torch.float32, device=DEV)) / self.skin.fine

    def floor(self, up):
        """How far along each up (m, 3) the plate lies."""
        return torch.cat([(self.tips @ u.T).amin(0) for u in torch.as_tensor(up, dtype=torch.float32, device=DEV).split(100)])

    def lie(self, up):
        """On the plate each of these ways (m, 3): cm3 of support, and the area it stands on, cm2: all that looks down no higher than
        a wall's thickness above the plate."""
        way, k, down, far, foot, _ = self._hang(up)
        support = torch.zeros(len(up), device=DEV).index_add_(0, way, down * self.area[k] * far) * self.skin.fine ** 3 / 1e3
        return support.cpu().numpy(), foot.cpu().numpy()

    def one(self, up):
        """One way: cm3 of support, how much of the part lies flat on the plate, cm2, and the supports to be drawn: where each of them meets
        the part (world), how far it goes down and how wide it is, mm."""
        _, k, down, far, _, flat = self._hang(np.asarray(up)[None])
        T, fine = torch.as_tensor(self.skin.world, dtype=torch.float32, device=DEV), self.skin.fine
        top = (self.mid[k] * fine + torch.as_tensor(self.skin.lo, dtype=torch.float32, device=DEV)) @ T[:3, :3].T + T[:3, 3]
        return float((down * self.area[k] * far).sum()) * fine ** 3 / 1e3, float(flat[0]), torch.cat([top, far[:, None] * fine, (down * self.area[k]).sqrt()[:, None] * fine], 1).cpu().numpy()

    def _hang(self, up):
        """Of each way (m, 3) the patches that hang: number of the way, of the patch, how much it looks down and how far it is to what is below,
        in samples; and the area the part stands on, and what of it lies flat on the plate, cm2."""
        skin, up = self.skin, torch.as_tensor(up, dtype=torch.float32, device=DEV)
        fine, n = skin.fine, up @ torch.as_tensor(skin.world[:3, :3], dtype=torch.float32, device=DEV)
        high = n @ self.mid.T - (self.floor(up) / fine + n @ self._inside(torch.zeros(1, 3, device=DEV))[0])[:, None]
        down = -(n @ self.n.T)
        foot, flat = ((down * self.area * on).sum(1) * fine ** 2 / 100 for on in ((down > 0) & (high < skin.wall / fine), (down > 0.98) & (high < 1)))
        way, k = torch.nonzero((down > np.sin(np.radians(LEAN)) + 0.03) & (high > 0.6), as_tuple=True)      # lower ones lie on the plate
        # from every hanging patch down until something is met; the field says how far at least there is nothing
        end, last = high[way, k], torch.tensor(skin.shape, device=DEV) - 1
        far, ray = torch.full_like(end, 1.5).minimum(end), torch.arange(len(k), device=DEV)
        while len(ray):
            q = (self.mid[k[ray]] - n[way[ray]] * far[ray, None]).round().long()
            out = (far[ray] >= end[ray]) | ((q < 0) | (q > last)).any(1)
            far[ray[out]] = end[ray[out]]
            free = self.F[tuple(q.clamp_min(0).minimum(last).T)] / fine
            on = ~out & (free >= 0)
            ray = ray[on]
            far[ray] += free[on].clamp_min(0.7)
        return way, k, down[way, k], far, foot, flat


def directions(scene):
    """The six flat sides of both grips, then directions evenly over the half sphere."""
    k = np.arange(SPREAD) + 0.5
    z, ph = k / SPREAD, k * np.pi * (3 - 5 ** 0.5)
    even = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], 1)
    return np.concatenate([b.frame()[:3, :3].T for b in scene.beams] + [even])


def risk(strain, dirs):
    """How easily the layers part: the hardest pull between them times the mean pull of the worst loaded one, which is low when that layer is large."""
    return np.sqrt(np.maximum(strain.judge(dirs), 1e-9).prod(1))


class Bench:
    """Everything about printing one finished shape: made once, laid down in any way.

    ways: those to offer, from the strongest to the one with the fewest supports. most: cm3 of support in the way that takes the most;
    warm: the pull that is painted in the hottest colour, MPa, the same for all ways, so that they can be compared by eye."""

    def __init__(self, scene, skin, F, check):
        self.strain, self.body = Strain(check, check.solid), Body(scene, skin, F)
        lines = directions(scene)
        up, r = np.stack([lines, -lines], 1).reshape(-1, 3), risk(self.strain, lines).repeat(2)           # both ends of a line are as strong
        support, foot = self.body.lie(up)
        use, flat = foot > FOOT * self.body.cm3 ** (2 / 3), np.arange(len(up)) < 12
        use |= not use.any()
        self.most = float(support[use].max())
        side = use & flat
        use &= flat | ~((up @ up[side].T > np.cos(np.radians(NEAR))) & (r[side] < STAND * r[:, None])).any(1)
        up, r, support = up[use], r[use], support[use]
        k = steps(r / r.min(), support, self.body.cm3)
        self.ways = {key: up[k[n]] for key, n in offers(r[k] / r[k[0]], support[k]).items()}
        self.least = risk(self.strain, self.ways["strong"][None])[0]
        self.told = [{"key": key, "up": v.tolist(), **self.lie(v)} for key, v in self.ways.items()]
        self.warm = WARM * max(float(np.quantile(self.strain.paint(self.body.v, self.ways["strong"]), 0.97)), 1e-12)

    def up(self, scene):
        """The way that a scene asks for. One that this shape has none of is the strongest."""
        return np.array(scene.hand) / np.linalg.norm(scene.hand) if scene.lay == "hand" else self.ways.get(scene.lay, self.ways["strong"])

    def lie(self, up):
        """How the part lies this way: how many times weaker its layers are than in the strongest one, cm3 of support, and whether it lies flat."""
        support, flat, _ = self.body.one(up)
        return {"worse": max(float(risk(self.strain, up[None])[0] / self.least), 1.0), "support": support, "flat": flat > FLAT * self.body.cm3 ** (2 / 3)}


def offers(worse, support):
    """Which of the steps to offer, by their keys in the scene: both ends, and between them the one that has most of both, if there is such a one."""
    end = len(worse) - 1
    if not end:
        return {"strong": 0}
    weak, held = np.log(worse / worse[0]) / np.log(worse[end] / worse[0]), (support - support[end]) / (support[0] - support[end])
    k = int(np.argmin(np.hypot(weak, held)[1:end])) + 1 if end > 1 else 0
    return {"strong": 0, **({"even": k} if k and weak[k] + held[k] < BEND else {}), "few": end}


def steps(worse, support, cm3):
    """Which of the ways lead from the strongest to the one with the fewest supports: each is weaker than the one before and takes clearly
    fewer supports. cm3: of the part."""
    fewest = lambda weakest: int(np.lexsort((worse, support, worse > weakest))[0])
    few = support <= NEARLY[0] * support.min() + NEARLY[1] * cm3
    first, end = fewest(EQUAL), fewest(EQUAL * worse[few].min())
    out, least = [first], SAVE * support[first]
    for k in np.lexsort((support, worse)):
        if worse[k] < worse[end] and support[k] < support[out[-1]] - least:
            out.append(int(k))
    if len(out) > 1 and support[out[-1]] - support[end] < least:
        out.pop()                                                   # the last one goes a little further for as good as nothing
    return out if end == first else [*out, end]
