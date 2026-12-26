"""Linear elasticity on a voxel grid (torch, on the GPU if there is one): a matrix-free operator with a geometric multigrid
preconditioner. Checked against CalculiX.

The beams are rigid next to the plastic and hold it without slip: nodes of the bore of the fixed beam are held, those of the other one move
as one rigid body. Trilinear 8-node bricks (full integration), E 3.5 GPa, nu 0.36 (PLA, isotropic), units N, mm, MPa.
"""
import numpy as np
import torch

E0, NU = 3500.0, 0.36
XMIN = 1e-4 ** (1 / 3)                                               # density of a voxel that was taken away; its modulus goes with the cube
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
CORNERS = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]


def b_matrix(x, y, z, h):
    """Strain-displacement matrix (6, 24) of a cube of side h at local coordinates in -1..1; shear is engineering."""
    B = np.zeros((6, 24))
    for a, c in enumerate(CORNERS):
        s = [2 * v - 1 for v in c]
        dx = s[0] * (1 + s[1] * y) * (1 + s[2] * z) / 8 * 2 / h
        dy = s[1] * (1 + s[0] * x) * (1 + s[2] * z) / 8 * 2 / h
        dz = s[2] * (1 + s[0] * x) * (1 + s[1] * y) / 8 * 2 / h
        B[:, 3 * a:3 * a + 3] = [[dx, 0, 0], [0, dy, 0], [0, 0, dz], [dy, dx, 0], [0, dz, dy], [dz, 0, dx]]
    return B


def d_matrix(E=1.0, nu=NU):
    lam, mu = E * nu / (1 + nu) / (1 - 2 * nu), E / 2 / (1 + nu)
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[range(3), range(3)] += 2 * mu
    D[range(3, 6), range(3, 6)] = mu
    return D


def element_stiffness(h):
    g, K = 1 / np.sqrt(3), np.zeros((24, 24))
    for x in (-g, g):
        for y in (-g, g):
            for z in (-g, g):
                B = b_matrix(x, y, z, h)
                K += B.T @ d_matrix() @ B * (h / 2) ** 3
    return K


def corner(t, c):
    """View of a node field (..., nx+1, ny+1, nz+1) at corner c of every element."""
    return t[..., c[0]:t.shape[-3] - 1 + c[0], c[1]:t.shape[-2] - 1 + c[1], c[2]:t.shape[-1] - 1 + c[2]]


class Level:
    def __init__(self, E, fixed, h):
        """E: element modulus grid (tensor), fixed: node mask (tensor)."""
        self.E, self.h = E, h
        self.KE = torch.tensor(element_stiffness(h), dtype=E.dtype, device=E.device)
        self.shape = tuple(n + 1 for n in E.shape)
        d = torch.zeros((3,) + self.shape, dtype=E.dtype, device=E.device)
        kd = torch.diagonal(self.KE)
        for a, c in enumerate(CORNERS):
            for i in range(3):
                corner(d[i], c).add_(E * kd[3 * a + i])
        self.free = (d[0] > 0) & ~fixed
        self.dinv = torch.where(self.free, 1 / d.clamp_min(1e-30), torch.zeros_like(d))

    def raw(self, u):
        """A u without boundary conditions; u (R, 3, nodes)."""
        R = u.shape[0]
        ue = torch.stack([corner(u, c) for c in CORNERS], 1).flatten(1, 2)       # (R, 24, nx, ny, nz)
        sh = ue.shape[2:]
        fe = torch.matmul(self.KE, ue.reshape(R, 24, -1)).reshape(R, 24, *sh)
        fe.mul_(self.E)
        out = torch.zeros_like(u)
        for a, c in enumerate(CORNERS):
            corner(out, c).add_(fe[:, 3 * a:3 * a + 3])
        return out

    def A(self, u):
        return self.raw(u) * self.free

    def lmax(self, its=12):
        v = torch.randn((1, 3) + self.shape, dtype=self.E.dtype, device=self.E.device) * self.free
        for _ in range(its):
            w = self.dinv * self.A(v)
            n = w.norm()
            v = w / n
        return float(n)

    def smooth(self, x, b, deg=3):
        """Chebyshev polynomial smoother on D^-1 A, eigenvalues lmax/6..1.1 lmax."""
        hi, lo = 1.1 * self.lam, self.lam / 6
        th, de = (hi + lo) / 2, (hi - lo) / 2
        s = th / de
        rho = 1 / s
        r = b if x is None else b - self.A(x)
        d = self.dinv * r / th
        x = d.clone() if x is None else x + d
        for _ in range(deg - 1):
            r = r - self.A(d)
            rn = 1 / (2 * s - rho)
            d = rn * rho * d + 2 * rn / de * self.dinv * r
            x = x + d
            rho = rn
        return x


def restrict(r):
    """Transpose of trilinear prolongation, node grids 2n+1 -> n+1."""
    for ax in (-3, -2, -1):
        r = r.movedim(ax, -1)
        o = r[..., ::2].clone()
        o[..., 1:] += 0.5 * r[..., 1::2]
        o[..., :-1] += 0.5 * r[..., 1::2]
        r = o.movedim(-1, ax)
    return r


def prolong(x):
    for ax in (-3, -2, -1):
        x = x.movedim(ax, -1)
        o = torch.zeros(x.shape[:-1] + (2 * x.shape[-1] - 1,), dtype=x.dtype, device=x.device)
        o[..., ::2] = x
        o[..., 1::2] = 0.5 * (x[..., 1:] + x[..., :-1])
        x = o.movedim(-1, ax)
    return x


class Solver:
    coarsest = 8                                                 # stop coarsening once a side has this many cells

    @staticmethod
    def coarser(fixed):
        return fixed[::2, ::2, ::2]

    def __init__(self, E, fixed, h, dtype=torch.float32):
        """E: numpy/tensor element moduli (0 = nothing there); fixed: node mask with prescribed displacement."""
        E = torch.as_tensor(E, dtype=dtype, device=DEV)
        fixed = torch.as_tensor(fixed, device=DEV)
        self.L = [Level(E, fixed, h)]
        while min(E.shape) % 2 == 0 and all(s % 2 == 0 for s in E.shape) and min(E.shape) > self.coarsest:
            E = torch.nn.functional.avg_pool3d(E[None, None], 2)[0, 0]
            fixed = self.coarser(fixed)
            h *= 2
            self.L.append(Level(E, fixed, h))
        for l in self.L:
            l.lam = l.lmax()
        c = self.L[-1]                                           # coarsest level: dense Cholesky
        idx = torch.nonzero(c.free.expand(3, *c.shape).reshape(-1))[:, 0]
        n = len(idx)
        M = torch.zeros((n, n), dtype=torch.float64, device="cpu")
        for i0 in range(0, n, 256):
            e = torch.zeros((min(256, n - i0), 3 * int(np.prod(c.shape))), dtype=dtype, device=DEV)
            e[torch.arange(e.shape[0]), idx[i0:i0 + 256]] = 1
            M[:, i0:i0 + 256] = c.A(e.reshape(-1, 3, *c.shape)).reshape(e.shape[0], -1)[:, idx].T.double().cpu()
        M = (M + M.T) / 2 + torch.eye(n, dtype=torch.float64) * M.diagonal().mean() * 1e-9
        self.chol = torch.linalg.inv(M).to(dtype).to(DEV)
        self.cidx = idx

    def cycle(self, b, k=0):
        l = self.L[k]
        if k == len(self.L) - 1:
            x = torch.zeros_like(b).reshape(b.shape[0], -1)
            x[:, self.cidx] = b.reshape(b.shape[0], -1)[:, self.cidx] @ self.chol
            return x.reshape(b.shape)
        x = l.smooth(None, b)
        r = restrict(b - l.A(x)) * self.L[k + 1].free
        x = x + prolong(self.cycle(r, k + 1)) * l.free
        return l.smooth(x, b)


class Bores:
    """Six unit motions of the beam that moves. A subclass has the grid: origin, h."""

    def setup(self, bore, ref):
        """Node masks of the two bores (1 of the beam that moves, 2 of the one that is held) and the six unit motions of the first about ref."""
        n = tuple(s + 1 for s in bore.shape)
        nodes = {}
        for v in (1, 2):
            m = np.zeros(n, bool)
            for c in CORNERS:
                corner(m, c)[:] |= bore == v
            nodes[v] = torch.as_tensor(m, device=DEV)
        self.fixed = nodes[1] | nodes[2]
        xyz = np.stack(np.meshgrid(*[self.origin[a] + np.arange(n[a]) * self.h for a in range(3)], indexing="ij"))
        r = torch.as_tensor(xyz - np.asarray(ref)[:, None, None, None], dtype=torch.float32, device=DEV)
        T = torch.zeros((6, 3) + n, device=DEV)                  # unit motions: 3 shifts (mm), 3 rotations (rad)
        for i in range(3):
            T[i, i] = 1
        T[3, 1], T[3, 2] = -r[2], r[1]
        T[4, 0], T[4, 2] = r[2], -r[0]
        T[5, 0], T[5, 1] = -r[1], r[0]
        self.T = T * nodes[1]
        self.u = None

    def unit_energy(self, v):
        """v^T KE v per element for unit modulus, one field (3, nodes)."""
        ve = torch.stack([corner(v, c) for c in CORNERS], 0).flatten(0, 1)
        sh = ve.shape[1:]
        ve = ve.reshape(24, -1)
        return (ve * (self.s.L[0].KE @ ve)).sum(0).reshape(sh)


def cone(rmin, h):
    """A filter whose weight falls to nothing at rmin."""
    r = int(np.ceil(rmin / h))
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1] * h
    k = np.maximum(0.0, rmin - np.sqrt((g ** 2).sum(0)))
    return torch.tensor(k, dtype=torch.float32, device=DEV)[None, None]
