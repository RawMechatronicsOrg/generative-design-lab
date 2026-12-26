"""Live topology optimisation (BESO) of the joint between two beams; one step() is one frame of the window.

The free beam moves as a rigid body, the fixed one is held, the plastic is glued to both bores. The solver is that of
fem.py. When the task changes, the loop goes on from the present shape.

All loads act at the same time. A cone of force directions, evenly spread over a cap of half angle A, needs three load cases, not many
vectors: the model is linear, so the mean compliance over the cap is that of its axis with weight a = (1 + cos A + cos^2 A) / 3 plus
that of two directions square to it with weight (1 - a) / 2 each. The opposite cone gives the same numbers: a push deforms as a pull
does. Of several loads, whose directions do not depend on each other, the means m = (1 + cos A) / 2 add up to one case with weight 1,
and each keeps the scatter about its own mean: along its axis a - m^2 is left. Cones with their opposite ones have no mean.
"""
import numpy as np
import torch
from scipy import ndimage
import fem
from fem import DEV, E0, XMIN, Bores, cone
from fields import Room, local, scene_fields, slit
from scene import CELLS, finest

TOL = 0.01                         # share of a mode's energy the last solver iteration may still win
STEP = 0.08                        # share of the grown material one step may add, and remove beyond what it adds
THICK = 5.0                        # the load of a voxel is spread so far, mm for 25 mm beams: no member grows much thinner than half of it, however
#                                    small the voxels. Without that a twisted joint becomes a shell one voxel thick
JUMP = 1.25                        # a step that makes the joint this much softer than its volume explains cut a member: undo it
SETTLE = 60                        # steps after the last change before the loop rests anyway
LOOK = 60_000                      # voxels at most to look for grips and beams that run into each other
HOLE = 0.7                         # and how closely to look for a screw hole that runs into the other grip, mm


class Solver(fem.Solver):
    coarsest = 4                   # one more level keeps the dense solve small on long joints

    @staticmethod
    def coarser(fixed):
        """A coarse node is held if any fine node around it is: a small or skew bore may miss every coarse node, and
        a coarse level that nothing holds sends the iterations astray."""
        return torch.nn.functional.max_pool3d(fixed[None, None].float(), 3, 2, 1)[0, 0] > 0


class Cancelled(Exception):
    pass


class Apart(Exception):
    """What joins the grips on the coarse grid is thinner than can be drawn."""


class Blocked(Exception):
    """No joint can grow in this arrangement; the text says why."""


def cap_weights(angle):
    c = np.cos(np.radians(min(angle, 90.0)))
    a = (1 + c + c * c) / 3
    return np.array([a, (1 - a) / 2, (1 - a) / 2])


def triad(d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    e = np.cross(d, np.eye(3)[np.argmin(np.abs(d))])
    e /= np.linalg.norm(e)
    return np.array([d, e, np.cross(d, e)])


def cap_directions(d, angle, n=2000):
    """Unit vectors spread evenly over the cap."""
    t, k = triad(d), np.arange(n)
    ct = 1 - (1 - np.cos(np.radians(min(angle, 90.0)))) * (k + 0.5) / n
    st, ph = np.sqrt(1 - ct ** 2), k * np.pi * (3 - 5 ** 0.5)
    return np.stack([ct, st * np.cos(ph), st * np.sin(ph)], 1) @ t


class Problem(Bores):
    """The scene on voxels. h: their size, that of the scene unless given; budget: how many there may be at most, whatever h."""

    cancelled = None                                                # asked between solver iterations; true gives the solve up
    patience = 200                                                  # iterations at most

    def __init__(self, scene, h=None, budget=CELLS):
        free = scene.beams[scene.free]
        self.scene = scene
        self.world = scene.frame()                                 # grid frame -> world
        self.grid = np.linalg.inv(self.world)
        self.room = Room(scene, self.grid)
        self.h = h = max(h or scene.voxel, finest(scene, budget))
        close = max(0.7 * scene.wall, finest(scene, LOOK))          # large voxels step over what smaller ones run into
        if h > 1.4 * close:
            self.refuse(scene_fields(self.middles(close)[1], scene, self.world))
        self.origin, self.p = self.middles(h)
        p = self.p
        bores, ends, kept, holes, cut, bare = fields = scene_fields(p, scene, self.world)
        self.refuse(fields, p)
        lab, mark, sides = self.label(p, bores, ends, kept, cut, bare)
        self.lab, self.bore = lab.cpu().numpy().astype(np.uint8), mark.cpu().numpy()
        self.gaps = ((cut < 0) & (mark == 0)).cpu().numpy()          # slits, screw holes and the ways to them
        self.sides = [k.cpu().numpy() for k in sides]
        self.ref = self.grid[:3, :3] @ free.frame()[:3, 3] + self.grid[:3, 3]
        self.setup(self.bore, self.ref)

    def middles(self, h):
        """The low corner of a grid of voxels of this size over the room, and their middles, which lie at whole multiples of it."""
        first = np.floor(self.room.lo / h + 0.5)
        n = np.ceil(self.room.hi / h - first + 0.5 - 1e-6).astype(int)
        shape = tuple(int(-(-(k + 1) // 16) * 16) for k in n)       # empty padding for the multigrid
        low = (first - 0.5) * h
        c = [torch.as_tensor(low[a] + (np.arange(shape[a]) + 0.5) * h, dtype=torch.float32, device=DEV) for a in range(3)]
        return low, torch.stack(torch.meshgrid(*c, indexing="ij"), -1)

    def refuse(self, fields, p=None):
        """Blocked if a beam or a grip runs into the other grip deeper than play. p: the middles of the voxels that the fields are of. A screw
        hole is thinner than a voxel may be: where one may run into the other grip, the voxel is looked through."""
        bores, ends, kept, holes, *_ = fields
        glued, deep = [torch.maximum(b, e) for b, e in zip(bores, ends)], -0.3 * self.scene.wall
        for i in (0, 1):
            if float(torch.maximum(glued[i], kept[1 - i]).amin()) < deep or float(torch.maximum(*glued).amin()) < deep:
                raise Blocked("A beam runs through the other grip. Move the loaded beam away or slide that grip along.")
        into = lambda kept, holes: torch.minimum(torch.maximum(kept[0], holes[1]), torch.maximum(kept[1], holes[0]))
        depth = into(kept, holes)
        least = float(depth.amin())
        if p is not None and self.h > HOLE and least >= 0.5 * deep:
            n, near = int(np.ceil(self.h / HOLE)), p[depth < 0.87 * self.h + 0.5 * deep]
            c = (torch.arange(n, device=DEV) + 0.5) / n * self.h - self.h / 2
            inside = torch.stack(torch.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
            for some in near.split(max(2_000_000 // n ** 3, 1)) if len(near) else ():
                least = min(least, float(into(*scene_fields(some[:, None] + inside, self.scene, self.world)[2:4]).amin()))
        if least < 0.5 * deep:
            raise Blocked("The grips run into each other. Slide one along its beam or move the loaded beam away.")

    def label(self, p, bores, ends, kept, cut, bare):
        """Of voxels with their middles at p: 0 nothing, 1 room to grow in, 2 grip; 1 the free beam, 2 the fixed one; and which of them
        hold on to each beam: its grip, and what grows right at its bore. A wall thinner than a voxel falls between the middles here and
        there. What grows beside the beam stands for it then: a wall that is glued to a stiff beam only hands the load on."""
        s, h = self.scene, self.h
        lab = torch.where(torch.minimum(*kept) < 0, 2, torch.where((cut < 0) | (bare < 0) | (self.room(p) > 0), 0, 1))
        mark, near = torch.zeros_like(lab), [None, None]
        for i in (s.free, s.fixed):
            b = s.beams[i]
            T = self.grid @ b.frame()
            wide = h * np.abs(T[:3, :3]).sum(0)                      # what a layer of voxels takes along the axes of the grip
            if b.grip.style in ("clamp", "halves"):                 # a slit cuts whole voxels, however the grid lies to it
                lab[(slit(local(p, T), b, max(b.slit, wide[0]) / 2 - 1e-3) < 0) & (kept[1 - i] >= 0)] = 0
            # a beam is a row of voxels that hang together, however thin it is and however short its grip
            bore, end = bores[i] - max(0.87 * h - b.r, 0), ends[i] - max(wide[2] - b.grip.length + 2e-3, 0) / 2
            mark[(bore < 0) & (end < 0)] = 1 if i == s.free else 2
            lab[(bore < 0) & (end >= 0) & (end < wide[2])] = 0       # the end of a beam is not glued: nothing may lean on it
            near[i] = (bore < h) & (end < 0)
        lab[mark > 0] = 0
        for i, b in enumerate(s.beams):                             # a cap comes off, so nothing may grow on to its voxels
            if b.grip.style == "halves":
                cap = (lab == 2) & (kept[i] < 0) & (kept[1 - i] >= 0) & (local(p, self.grid @ b.frame())[..., 0] > 0)
                lab[(torch.nn.functional.max_pool3d(cap[None, None].float(), 3, 1, 1)[0, 0] > 0) & (lab == 1)] = 0
        return lab, mark, [torch.where(lab == 2, k < 0, n) & (lab > 0) for k, n in zip(kept, near)]

    def solve(self, E, tol):
        """The free beam's 6x6 stiffness for these moduli, from its six modes of motion.

        A long lever loads the joint in its softest mode, which plain shifts and turns hide behind far stiffer ones. So the
        fields kept from step to step belong to the principal modes, and each mode converges by its own energy.
        """
        s = Solver(E, self.fixed, self.h)
        A = s.L[0]
        mix = lambda f, M: torch.einsum("i...,ij->j...", f, torch.as_tensor(M, dtype=f.dtype, device=DEV))
        cold = self.u is None
        if cold:
            self.basis = np.diag([1, 1, 1, 0.02, 0.02, 0.02])       # turns in units of 50 mm of arc
            self.u = mix(self.T, self.basis)
        self.its = 0
        for _ in range(2 if cold else 1):
            u = self.relax(s, torch.where(self.fixed, mix(self.T, self.basis), self.u), tol)
            Au, U = A.raw(u).double().flatten(1), u.double().flatten(1)
            e, V = np.linalg.eigh((U @ Au.T).cpu().numpy())
            self.u, self.basis = mix(u, V), self.basis @ V
        self.s, self.modes = s, e
        back = np.linalg.inv(self.basis)
        self.K = back.T @ np.diag(e) @ back
        return self.K

    def follow(self, other, T):
        """Begin the next solve with the motions of another arrangement, which is half of the way there after a small move. T: this grid -> its grid."""
        if other.u is None:
            return
        T = torch.as_tensor(T, dtype=torch.float32, device=DEV)
        ax = [torch.as_tensor(self.origin[a] + np.arange(n + 1) * self.h, dtype=torch.float32, device=DEV) for a, n in enumerate(self.lab.shape)]
        p = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1) @ T[:3, :3].T + T[:3, 3]
        at = ((p - torch.as_tensor(other.origin, dtype=torch.float32, device=DEV)) / other.h / torch.tensor(other.lab.shape, device=DEV) * 2 - 1).flip(-1)
        u = torch.nn.functional.grid_sample(other.u, at.expand(len(other.u), -1, -1, -1, -1), align_corners=True, padding_mode="border")
        self.u = torch.einsum("ji,mj...->mi...", T[:3, :3], u)
        self.basis = np.kron(np.eye(2), T[:3, :3].T.cpu().numpy()) @ other.basis

    def relax(self, s, u, tol):
        """Conjugate gradients with the multigrid of fem.py, until no mode wins more than tol of its energy."""
        A, dot = s.L[0], lambda a, b: (a.double() * b.double()).flatten(1).sum(1)
        each = lambda v: v.to(u.dtype)[:, None, None, None, None]
        full = A.raw(u)
        energy, r = dot(u, full), -full * A.free
        z = s.cycle(r)
        p, rz = z, dot(r, z)
        for _ in range(self.patience):
            if self.cancelled and self.cancelled():
                raise Cancelled
            Ap = A.A(p)
            a = rz / dot(p, Ap).clamp_min(1e-300)
            u, last, r = u + each(a) * p, r, r - each(a) * Ap
            self.its += 1
            gain = a * rz
            energy = energy - gain
            self.converged = bool((gain < tol * energy).all())
            if self.converged:
                break
            z = s.cycle(r)
            p, rz = z + each(dot(r - last, z) / rz) * p, dot(r, z)
        return u

    def fields(self, loads):
        """Motions of the free beam under loads (n, 6) and the displacement fields."""
        q = np.linalg.solve(self.K, np.asarray(loads, float).T).T
        m = np.linalg.solve(self.basis, q.T).T
        return q, torch.einsum("cq,q...->c...", torch.as_tensor(m, dtype=torch.float32, device=DEV), self.u)

    def joined(self, solid):
        """Voxels connected to a grip, or None when the two grips are not connected with each other."""
        lbl, _ = ndimage.label(solid)
        a, b = (np.unique(lbl[s & solid]) for s in self.sides)
        both = np.intersect1d(a[a > 0], b[b > 0])
        return np.isin(lbl, np.union1d(a[a > 0], b[b > 0])) if len(both) else None

    def forces(self):
        """Per acting force: its point, axis (grid frame), newtons and spread. A torque has no point, and N mm in place of newtons."""
        T = self.grid @ self.scene.beams[self.scene.free].pose
        return [(None if f.twist else T[:3, :3] @ f.at + T[:3, 3], T[:3, :3] @ f.dir, 1000 * f.newtons if f.twist else f.newtons, f.spread) for f in self.scene.acting()]

    def wrench(self, point, v):
        """Force v (N) at a point, or without a point torque v (N mm) -> six loads at the middle of the free grip."""
        v = np.asarray(v, float)
        return np.concatenate([np.zeros(3), v] if point is None else [v, np.cross(point - self.ref, v)])

    def cases(self):
        """All load cases (n, 6) and their weights: the mean of all loads together, and what each scatters about its own mean. None when the
        loads cancel out."""
        all_, L, w = list(zip(self.forces(), self.scene.acting())), [], []
        one = len(all_) == 1                                       # alone it needs no mean of its own, that lies along its axis too
        if not one and self.scene.carrying() and any(f.steady for _, f in all_):
            L, w = [sum(self.wrench(p, f.steady * F * triad(axis)[0]) for (p, axis, F, _), f in all_)], [1.0]
        for (point, axis, F, spread), f in all_:
            a, *b = cap_weights(spread)
            for d, k in zip(triad(axis), (a if one else a - f.steady ** 2, *b)):
                if k > 1e-6:
                    L.append(self.wrench(point, F * d))
                    w.append(k)
        return np.array(L), np.array(w)

    def stresses(self, solid):
        """Stress in the given voxels for a unit of each force along x, y, z of the grid: per force (3, 6, n), MPa, in the
        order xx yy zz xy yz zx. Needs a solve before it."""
        B = torch.as_tensor(fem.d_matrix(E0) @ fem.b_matrix(0, 0, 0, self.h), dtype=torch.float32, device=DEV)
        cells = torch.as_tensor(solid, device=DEV)
        out = []
        for point, _, F, _ in self.forces():
            per = []
            for v in np.eye(3):
                u = self.fields(self.wrench(point, F * v)[None])[1][0]
                ue = torch.stack([fem.corner(u, c)[:, cells] for c in fem.CORNERS], 0).flatten(0, 1)
                per.append(B @ ue)
            out.append(torch.stack(per))
        return out

    def report(self, K):
        """Per force: how far its point moves along the force, um: mean over the cone, the softest direction (world). Per torque: how far the
        beam turns with it, thousandths of a radian. Only ratios of these are used."""
        out = []
        for point, axis, F, spread in self.forces():
            L = np.array([self.wrench(point, v) for v in np.eye(3)])
            A = L @ np.linalg.solve(K, L.T)
            v = cap_directions(axis, spread)
            c = 1e3 * F * np.einsum("ij,jk,ik->i", v, A, v)
            out.append({"mean": float(c.mean()), "worst": float(c.max()), "dir": (self.world[:3, :3] @ v[c.argmax()]).tolist()})
        return out


class Live:
    def __init__(self, scene, before=None):
        self.m = m = Problem(scene)
        self.occ, self.nd = m.joined(m.lab > 0), m.lab == 2           # a corner of the room that no grip can reach is none
        if self.occ is None:
            raise Blocked("There is no room for material between the grips. Slide one along its beam or turn it.")
        self.des = self.occ & ~self.nd
        self.vox = m.h ** 3 / 1e3
        self.k = cone(max(1.5 * m.h, THICK * scene.unit), m.h)
        self.o = torch.as_tensor(self.occ, device=DEV)
        self.den = self.conv(self.o.float()).clamp_min(1e-9)
        self.K = None
        self.set_material(scene.material)
        if before is None or not self.adopt(before):
            self.grow()

    def conv(self, f):
        return torch.nn.functional.conv3d(f[None, None], self.k, padding=self.k.shape[-1] // 2)[0, 0]

    def set_material(self, cm3):
        self.target = int(np.clip(round(cm3 / self.vox), 1, self.des.sum()))

    def grow(self):
        """Start from the full room."""
        self.x, self.m.u, self.prev = self.occ.copy(), None, None
        self.wake()

    def adopt(self, other):
        """Go on from the shape another arrangement holds; False if it does not join the grips here."""
        a, b = self.m, other.m
        T = np.linalg.inv(b.world) @ a.world                       # where this grid's points lie on the other grid
        c = a.p.reshape(-1, 3).cpu().numpy() @ T[:3, :3].T + T[:3, 3]
        at = ((c - b.origin) / b.h - 0.5).T.reshape((3,) + a.lab.shape)
        old = ndimage.map_coordinates(other.x.astype(np.float32), at, order=1, mode="constant") >= 0.5
        x = a.joined(self.nd | (self.des & old))
        if x is None:
            return False
        self.x, self.prev = x, None
        a.follow(b, T)
        self.wake()
        return True

    def wake(self):
        self.steps = self.quiet = 0
        self.starved = self.short = False                          # less material would cut the joint apart; it is still on its way to the amount
        self.pace, self.last = STEP, None

    @property
    def resting(self):
        return self.quiet >= 3 or self.steps > SETTLE * (2 if self.short else 1)

    def step(self):
        m, x = self.m, self.x
        K = m.solve(np.where(x, E0, np.where(self.occ, E0 * XMIN ** 3, 0.0)), TOL).copy()
        L, w = m.cases()
        q = np.linalg.solve(K, L.T).T
        work = float((w * (q * L).sum(1)).sum())
        self.steps += 1
        # bending stiffness goes with the cube of a thickness, so less material may soften the joint that much by itself
        if self.last and work > JUMP * self.last[1] * max(1.0, self.last[2] / max(self.grown, 1)) ** 3:
            self.x, self.pace = self.last[0], self.pace / 2
            self.starved = self.pace < STEP / 10
            self.quiet = 3 if self.starved else 0
            self.last = None
            return
        self.K, self.last = K, (x, work, self.grown)
        if self.resting:                                           # on a shape that has been solved, not on a proposal
            return
        s = 0
        for load, wi in zip(L, w):                                  # one field at a time: memory
            s = s + wi * m.unit_energy(m.fields(load[None])[1][0])
        al = self.conv(s / work * torch.as_tensor(np.where(x, 1.0, XMIN ** 2), dtype=torch.float32, device=DEV) * self.o) / self.den
        self.prev = al = al if self.prev is None else 0.5 * (al + self.prev)
        self.short = abs(self.grown - self.target) > max(int(self.pace * self.grown), 8)
        new = self.nd.copy()
        new[self.des] = self.exchange(al.cpu().numpy()[self.des], x[self.des])
        new = m.joined(new)
        if new is None:
            self.pace /= 2
            self.starved = self.pace < STEP / 10
            self.quiet = 3 if self.starved else 0
            return
        moved = float((new ^ x).sum() / new.sum())
        self.quiet = self.quiet + 1 if moved < 0.002 and self.grown <= self.target and not self.short else 0
        self.x = new

    def exchange(self, rank, solid):
        """The next grown voxels: the best ones by rank, but with only a small part of them new in one step."""
        now, few = int(solid.sum()), max(int(self.pace * solid.sum()), 8)
        k = max(self.target, now - few) if now > self.target else min(self.target, now + few)
        new = rank >= np.partition(rank, len(rank) - k)[len(rank) - k]
        add = np.flatnonzero(new & ~solid)
        few = max(few, k - now)
        if len(add) > few:
            new = solid.copy()
            new[add[np.argpartition(-rank[add], few - 1)[:few]]] = True
            old = np.flatnonzero(solid)
            drop = now + few - k
            if drop > 0:
                new[old[np.argpartition(rank[old], drop - 1)[:drop]]] = False
        return new

    @property
    def grown(self):
        return int(self.x.sum() - self.nd.sum())

    @property
    def grown_cm3(self):
        return self.grown * self.vox


class Check:
    """The drawn part solved on a fine grid, 3.5 voxels to the thinner wall: one voxel misjudges it by up to 25 %. Never coarser
    than the grid it grew on."""

    def __init__(self, scene, cancelled=None):
        self.m = Problem(scene, min(scene.wall / 3.5, max(scene.voxel, finest(scene))), budget=700_000)
        self.m.cancelled, self.m.patience = cancelled, 40            # 20 do for a sound part; a thread of plastic would take a minute

    def report(self, skin, F):
        """The numbers, or None if the solver did not get there. Raises Apart if the drawn part does not join the grips."""
        m = self.m
        self.solid = x = (m.lab == 2) | ((m.lab > 0) & (skin.sample(F, m.p) < 0).cpu().numpy())
        if m.joined(x) is None:
            raise Apart
        K = m.solve(np.where(x, E0, 0.0), 2e-3)
        return m.report(K) if m.converged else None
