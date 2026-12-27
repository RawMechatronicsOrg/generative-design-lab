"""Voxels -> the surface of the grown material: smoothed, blended into the grips, cut by the exact bores and slits.

The window draws the grips itself, as exact solids. The grown surface therefore runs a little under the bare faces of a grip
and comes out of them only where material grew.
"""
import numpy as np
import torch
from scipy import ndimage
from skimage.measure import marching_cubes
from fem import DEV
from fields import scene_fields
from members import lattice, missing

# in walls of the thinner grip: fillet where grown material meets a grip, rounded edge where it meets a cut, and how far
# under the bare faces of a grip it runs
BLEND, LIP, INSET = 0.85, 0.7, 0.17
THIN = 0.15                        # a voxel's middle less deep in a surface than this, in voxels, is as good as outside
FAR = 1.0                          # and one farther outside than this is lost, however the rest hangs together
MENDS = 5                          # rounds of putting torn members back
POINTS = 0.9e6                     # samples at most; a long joint gets a coarser surface grid instead of a slower window


def smin(a, b, k):
    h = (k - (a - b).abs()).clamp_min(0) / k
    return torch.minimum(a, b) - h * h * k / 4


class Skin:
    def __init__(self, m, fine=None, points=POINTS):
        lo, hi = m.room.lo, m.room.hi
        self.wall = m.scene.wall
        fine = fine or min(m.h, self.wall) / 3                        # a wall takes three samples, however large the voxels
        self.world, self.origin, self.h, self.lab = m.world, m.origin, m.h, m.lab
        self.fine = f = max(fine, float((np.prod(hi - lo) / points) ** (1 / 3)))
        self.lo = lo - 1.63 * f                                       # no samples exactly on the faces of the room
        ax = [torch.as_tensor(np.arange(l, h + 2 * f, f), dtype=torch.float32, device=DEV) for l, h in zip(self.lo, hi)]
        p = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1)
        self.shape = p.shape[:3]
        _, _, kept, _, cut, bare = scene_fields(p, m.scene, m.world)
        self.nd = torch.minimum(*kept)
        self.ko, self.box = torch.minimum(cut, bare), m.room(p)
        self.kept_cm3 = self.volume(self.nd)
        self.kept = torch.as_tensor((m.lab == 2) | (m.bore > 0), device=DEV)
        used = np.argwhere(m.lab > 0)
        first, last = used.min(0), used.max(0) + 1
        self.inner = tuple(slice(int(i), int(j)) for i, j in zip(first, last))
        self.sigma, self.pad = 0.7 * m.h, 6
        r = int(np.ceil(3 * self.sigma / m.h))
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=DEV) * m.h / self.sigma) ** 2)
        self.k, self.r = k / k.sum(), r
        n = torch.as_tensor(last - first + 2 * self.pad, device=DEV)
        o = torch.as_tensor(m.origin + (first - self.pad) * m.h, dtype=torch.float32, device=DEV)
        self.u = ((p - o) / m.h / n * 2 - 1).flip(-1)[None]
        self.ema = None

    def volume(self, F):
        return float((0.5 - F / self.fine).clamp(0, 1).sum()) * self.fine ** 3 / 1e3

    def smooth(self, f):
        t = torch.nn.functional.pad(f[self.inner].float()[None, None], (self.pad,) * 6, mode="replicate")
        for a in range(3):
            sh, p = [1] * 5, [0, 0, 0]
            sh[2 + a], p[a] = -1, self.r
            t = torch.nn.functional.conv3d(t, self.k.reshape(sh), padding=p)
        return torch.nn.functional.grid_sample(t, self.u, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]

    def plain(self, f):
        """The voxels themselves on the samples, straight between their middles."""
        t = torch.nn.functional.pad(f[self.inner].float()[None, None], (self.pad,) * 6, mode="replicate")
        return torch.nn.functional.grid_sample(t, self.u, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]

    def torn(self, F, x):
        """Where members of the voxels x are missing in the surface F or hang on a thread, 1 there and 0 two walls away; None if none is."""
        there = lattice(x)
        at = np.argwhere(there)
        p = torch.as_tensor(self.origin + at * self.h / 2, dtype=torch.float32, device=DEV)
        depth = np.full(there.shape, -np.inf, np.float32)
        # a grip is always there, and what a slit or a hole cuts away cannot come back
        depth[there] = torch.where(self.sample(self.ko, p) < 0.5 * LIP * self.wall, -torch.inf, self.sample(self.part(F), p)).cpu().numpy()
        grips = np.zeros(there.shape, bool)
        grips[1::2, 1::2, 1::2] = self.lab == 2
        depth[ndimage.binary_dilation(grips, np.ones((3, 3, 3), bool))] = -np.inf
        q = np.argwhere(missing(there, depth, -THIN * self.h, FAR * self.h))
        q = np.round((self.origin + q * self.h / 2 - self.lo) / self.fine).astype(int)
        q = q[((q >= 0) & (q < self.shape)).all(1)]
        if not len(q):
            return None
        away = np.ones(tuple(self.shape), bool)
        away[tuple(q.T)] = False
        away = ndimage.distance_transform_edt(away) * self.fine / self.wall
        return torch.as_tensor(2 - away, dtype=torch.float32, device=DEV).clamp(0, 1)

    def grown(self, iso, core=None, keep=None):
        """Distance-like field of the grown material. full closes the dip of the smoothed skin beside a grip, but only
        where something grew, so it never thickens a bare grip. core: what stays of the voxels where keep is 1."""
        mm = self.sigma * 2.5066
        full, grown, near = (iso - self.ema[0]) * mm, (iso - self.ema[1]) * mm, (0.15 - self.ema[1]) * mm
        a = torch.minimum(torch.maximum(full, near), smin(grown, self.nd + INSET * self.wall, BLEND * self.wall))
        a = torch.maximum(a, self.box)
        if keep is not None:
            a = torch.lerp(a, smin(a, core, 0.3 * self.wall), keep)
        return torch.maximum(-smin(-a, self.ko, LIP * self.wall), self.box)

    def part(self, grown):
        return torch.minimum(grown, self.nd)

    def field(self, x, cm3, follow=1.0, whole=False):
        """The grown material that gives the part this volume. follow: how far the drawn shape moves to the voxels at once. whole: a
        thin member that the smoothing tore stays as the voxels have it."""
        voxels, x = x, torch.as_tensor(x, device=DEV)
        new = torch.stack([self.smooth(x | self.kept), self.smooth(x & ~self.kept)])
        self.ema = new if self.ema is None else self.ema + follow * (new - self.ema)

        def fit(*mend):
            lo, hi = 0.1, 0.9
            for _ in range(8):
                iso = (lo + hi) / 2
                lo, hi = (iso, hi) if self.volume(self.part(self.grown(iso, *mend))) > cm3 else (lo, iso)
            return self.grown(iso, *mend)
        F, keep = fit(), None
        for _ in range(MENDS if whole else 0):
            more = self.torn(F, voxels)
            if more is None or keep is not None and bool((more <= keep).all()):        # nothing more to put back
                break
            if keep is None:
                core = torch.maximum(torch.maximum(0.5 - self.plain(x | self.kept), 0.15 - self.plain(x & ~self.kept)) * self.h, self.box)
            keep = more if keep is None else torch.maximum(keep, more)
            F = fit(core, keep)
        return F

    def sample(self, F, p, outside="border"):
        n = torch.tensor([s - 1 for s in self.shape], device=DEV)
        u = ((p - torch.as_tensor(self.lo, dtype=torch.float32, device=DEV)) / self.fine / n * 2 - 1).flip(-1)
        return torch.nn.functional.grid_sample(F[None, None], u.reshape(1, 1, 1, -1, 3), align_corners=True, padding_mode=outside).reshape(p.shape[:-1])

    def mesh(self, F):
        """-> vertices, unit normals, triangles in the world frame."""
        v, f, _, _ = marching_cubes(F.cpu().numpy(), 0.0)
        p = torch.as_tensor((v * self.fine + self.lo).astype(np.float32), device=DEV)
        e = torch.eye(3, device=DEV) * self.fine
        n = torch.stack([self.sample(F, p + d) - self.sample(F, p - d) for d in e], -1)
        n = (n / n.norm(dim=1, keepdim=True).clamp_min(1e-9)).cpu().numpy()
        R = self.world[:3, :3]
        return ((v * self.fine + self.lo) @ R.T + self.world[:3, 3]).astype(np.float32), (n @ R.T).astype(np.float32), f.astype(np.int64)
