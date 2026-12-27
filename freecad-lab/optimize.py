"""Grow a stiff connector between the cups of lab.FCStd, with CalculiX doing every load calculation.

    <FreeCAD>/bin/python optimize.py lab.FCStd [--out DIR]

Method: BESO (bi-directional evolutionary structural optimisation) on voxels.
  1. Design space = convex hull of all cups. The holes and the dowels' paths stay empty, the cups stay solid.
  2. Each iteration writes the voxels as 8-node bricks (C3D8) and runs CalculiX: one load step per loaded dowel.
     A dowel is a rigid body tied to its cup; its force (the red arrow in the ray, or the ray's Force vector in
     older files) acts at the arrow's tip, `lever` mm out from the cup mouth.
  3. CalculiX returns the strain energy of every brick and how far each loaded dowel tip moves. Bricks that do
     little work are removed, useful ones come back, `step` % of the material per iteration. A brick's work is
     averaged over a ball of radius `min_member` mm (the filter), so members thinner than about 2/3 of it do not
     form. Settings.goal says when to stop removing:
       stiffest  at `volume` cm3; then the shape keeps adjusting until its stiffness stops changing.
       lightest  when a dowel tip moves more than `max_move` mm. Then material goes back in, and the step is
                 halved each time the tip moves cross the limit; after four halvings the run ends. The result
                 is the lightest shape seen that met the limit.
     A step that would cut a loaded dowel loose is not taken. With goal stiffest that means `volume` is too little
     to hold every dowel: the run stops and keeps the shape of the iteration before. With goal lightest material
     goes back in and the step is halved.
Writes into DIR (default: <file>_out next to the FreeCAD file):
  iter_XXX.stl    the shape CalculiX solved in each iteration (for the live view)
  progress.json   numbers of every iteration, and of the final shape
  final.stl       the result, with exact cups and holes
  voxels.npz      the final voxels
Create a file named STOP in DIR to finish early with the current shape (with goal lightest: the lightest shape
so far that met max_move).

    <FreeCAD>/bin/python optimize.py lab.FCStd --surface
rebuilds only final.stl from voxels.npz, e.g. after changing `fillet` (no CalculiX run).
"""
import FreeCAD as App          # first: importing it later wipes this module's names
import json, os, shutil, subprocess, sys, time
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

E_PLA, NU = 3500.0, 0.36     # MPa
SOFT = 1e-4                  # stiffness of an empty brick relative to PLA
RMIN = 2.5                   # filter radius in voxels for files without Settings.min_member
BAND = 3                     # empty bricks kept around the solid in each solve
CROSSINGS = 4                # goal lightest: halve the step this often (5 % -> 0.3 %), then stop


# ---------------------------------------------------------------- reading the FreeCAD file
def read_lab(path):
    doc = App.openDocument(path)
    doc.recompute()
    sheet = doc.getObject("Settings")
    s = {k: float(sheet.get(k)) for k in ("bore", "wall", "bottom", "height", "distance", "lever", "volume", "voxel")}
    for k, default in (("fillet", 3.0), ("step", 5.0), ("max_iterations", 150), ("max_move", 0.5),
                       ("goal", "stiffest"), ("min_member", RMIN * s["voxel"])):
        try:
            s[k] = sheet.get(k)
        except ValueError:                                     # files made before this setting existed
            s[k] = default
        s[k] = str(s[k]).strip().lower() if k == "goal" else float(s[k])
    if s["goal"] not in ("stiffest", "lightest"):
        sys.exit(f"goal is '{s['goal']}': write stiffest or lightest.")
    rays = []
    for o in doc.Objects:
        if o.TypeId != "App::Part" or not hasattr(o, "Fixed"):
            continue
        pl = o.Placement
        axis = pl.Rotation.multVec(App.Vector(0, 0, 1))
        base = pl.multVec(App.Vector(0, 0, s["distance"]))
        rays.append({"name": o.Label, "fixed": bool(o.Fixed), "force": ray_force(o),
                     "axis": list(axis), "base": list(base), "centre": list(pl.Base)})
    App.closeDocument(doc.Name)
    if not any(r["fixed"] for r in rays):
        sys.exit("No ray has Fixed = true: hold at least one dowel still.")
    for r in rays:
        if not r["fixed"] and not any(r["force"]):
            sys.exit(f"{r['name']}: it has no force. Set Fixed, or copy a Force arrow from another ray into it "
                     f"and give it Newtons, or it ends up hanging on nothing.")
    return s, rays


def ray_force(ray):
    """Force on a ray's dowel tip, N, world axes. It comes from the red arrow inside the ray (direction from the
    arrow's placement, size from its Newtons); files made before the arrows carry a Force vector on the ray."""
    for o in ray.Group:
        if hasattr(o, "Newtons"):
            world = ray.Placement.multiply(o.Placement)       # the arrow sits in the ray, the ray in the world
            return list(world.Rotation.multVec(App.Vector(0, 0, 1)) * o.Newtons)
    return list(getattr(ray, "Force", (0, 0, 0)))


# ---------------------------------------------------------------- geometry of the cups
class Cup:
    def __init__(self, ray, s):
        self.b = np.array(ray["base"])
        self.a = np.array(ray["axis"]) / np.linalg.norm(ray["axis"])
        self.ro = s["bore"] / 2 + s["wall"]
        self.rb = s["bore"] / 2
        self.H, self.t = s["height"], s["bottom"]
        self.tip = self.b + self.a * (self.H + s["lever"])     # where the force acts

    def _sa(self, p):
        d = p - self.b
        ax = d @ self.a
        rad = np.linalg.norm(d - ax[..., None] * self.a, axis=-1)
        return ax, rad

    def inside_cup(self, p):            # cup wall and bottom
        ax, rad = self._sa(p)
        return (ax >= 0) & (ax <= self.H) & (rad <= self.ro) & ~((ax >= self.t) & (rad <= self.rb))

    def in_path(self, p):               # the hole and the dowel's way in
        ax, rad = self._sa(p)
        return (ax >= self.t) & (rad <= self.rb)

    def sdf_outer(self, p, edge=0.5):
        """Outside of the cup, its edges rounded by `edge` mm."""
        ax, rad = self._sa(p)
        return _sdf_cyl(rad - self.ro + edge, np.abs(ax - self.H / 2) - self.H / 2 + edge) - edge

    def sdf_path(self, p):
        ax, rad = self._sa(p)
        return _sdf_cyl(rad - self.rb, self.t - ax)

    def rim_points(self, n=32):
        u = np.cross(self.a, [1, 0, 0] if abs(self.a[0]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        v = np.cross(self.a, u)
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = self.ro * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)
        return np.vstack([self.b + ring, self.b + self.a * self.H + ring])


def _sdf_cyl(dr, dz):
    return np.minimum(np.maximum(dr, dz), 0) + np.hypot(np.maximum(dr, 0), np.maximum(dz, 0))


def smooth_min(a, b, k):
    """Union of two signed distances with a fillet of about k mm where they meet."""
    t = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - t * t * k / 4


def build_grid(s, rays, cups):
    """Voxel labels: 0 outside, 1 design space, 2 cup. cupid: index of the cup (-1 elsewhere)."""
    h = s["voxel"]
    pts = np.vstack([c.rim_points() for c in cups] + [np.array([r["centre"] for r in rays])])
    hull = ConvexHull(pts)
    lo, hi = pts.min(0) - 2 * h, pts.max(0) + 2 * h
    shape = np.ceil((hi - lo) / h).astype(int)
    idx = np.indices(shape).reshape(3, -1).T
    p = lo + (idx + 0.5) * h
    inside = np.all(p @ hull.equations[:, :3].T + hull.equations[:, 3] <= 1e-9, axis=1)
    lab = np.where(inside, 1, 0)
    cupid = np.full(len(p), -1)
    for i, c in enumerate(cups):
        lab[c.in_path(p)] = 0
    for i, c in enumerate(cups):
        m = c.inside_cup(p)
        lab[m], cupid[m] = 2, i
    return lab.reshape(shape), cupid.reshape(shape), lo, h


# ---------------------------------------------------------------- the CalculiX model
class Model:
    def __init__(self, occ, cupid, origin, h, cups, rays):
        idx = np.argwhere(occ)
        self.eidx = idx
        nx, ny, nz = occ.shape
        corners = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
        cn = (idx[:, None, :] + corners[None]).reshape(-1, 3)
        lin = (cn[:, 0] * (ny + 1) + cn[:, 1]) * (nz + 1) + cn[:, 2]
        uniq, inv = np.unique(lin, return_inverse=True)
        self.conn = inv.reshape(-1, 8) + 1
        nodes = np.stack([uniq // ((ny + 1) * (nz + 1)), (uniq // (nz + 1)) % (ny + 1), uniq % (nz + 1)], 1)
        self.xyz = origin + nodes * h
        ecup = cupid[tuple(idx.T)]
        self.cup_nodes = [np.unique(self.conn[ecup == i].ravel()) for i in range(len(cups))]
        nn = len(self.xyz)
        self.ref = [nn + 2 * i + 1 for i in range(len(cups))]       # dowel tip
        self.rot = [nn + 2 * i + 2 for i in range(len(cups))]       # its rotation
        self.cups, self.rays = cups, rays
        self.loaded = [i for i, r in enumerate(rays) if not r["fixed"]]

    def write(self, path, solid):
        out = ["*NODE"]
        out += [f"{i + 1},{x:.4f},{y:.4f},{z:.4f}" for i, (x, y, z) in enumerate(self.xyz)]
        for i, c in enumerate(self.cups):
            out += [f"{self.ref[i]},{c.tip[0]:.4f},{c.tip[1]:.4f},{c.tip[2]:.4f}",
                    f"{self.rot[i]},{c.tip[0]:.4f},{c.tip[1]:.4f},{c.tip[2]:.4f}"]
        out.append("*ELEMENT, TYPE=C3D8, ELSET=EALL")
        out += [f"{e + 1}," + ",".join(map(str, c)) for e, c in enumerate(self.conn)]
        out += _set("*ELSET, ELSET=SOLID", np.nonzero(solid)[0] + 1)
        out += ["*MATERIAL, NAME=PLA", "*ELASTIC", f"{E_PLA}, {NU}", "*SOLID SECTION, ELSET=SOLID, MATERIAL=PLA"]
        if (~solid).any():
            out += _set("*ELSET, ELSET=EMPTY", np.nonzero(~solid)[0] + 1)
            out += ["*MATERIAL, NAME=EMPTY", "*ELASTIC", f"{E_PLA * SOFT}, {NU}",
                    "*SOLID SECTION, ELSET=EMPTY, MATERIAL=EMPTY"]
        for i in range(len(self.cups)):
            out += _set(f"*NSET, NSET=CUP{i}", self.cup_nodes[i])
            out.append(f"*RIGID BODY, NSET=CUP{i}, REF NODE={self.ref[i]}, ROT NODE={self.rot[i]}")
        out += _set("*NSET, NSET=TIPS", self.ref)
        out.append("*BOUNDARY")
        for i, r in enumerate(self.rays):
            if r["fixed"]:
                out += [f"{self.ref[i]}, 1, 3", f"{self.rot[i]}, 1, 3"]
        for i in self.loaded:
            out += ["*STEP", "*STATIC", "*CLOAD, OP=NEW"]
            out += [f"{self.ref[i]}, {d + 1}, {f:.6g}" for d, f in enumerate(self.rays[i]["force"]) if f]
            out += ["*EL PRINT, ELSET=EALL", "ELSE", "*NODE PRINT, NSET=TIPS", "U", "*END STEP"]
        open(path, "w").write("\n".join(out) + "\n")

    def solve(self, job, ccx):
        n = str(os.cpu_count() or 4)
        env = dict(os.environ, OMP_NUM_THREADS=n, CCX_NPROC_EQUATION_SOLVER=n)
        r = subprocess.run([ccx, "-i", os.path.basename(job)], cwd=os.path.dirname(job), env=env,
                           capture_output=True, text=True)
        if r.returncode != 0 or "*ERROR" in r.stdout:
            raise RuntimeError("CalculiX failed:\n" + r.stdout[-3000:] + r.stderr[-2000:])
        return self.read(job + ".dat")

    def read(self, path):
        """-> strain energy per element per step (nstep, nel), tip movement of the loaded dowel per step (mm)."""
        energy, tips, cur, mode = [], [], None, None
        for line in open(path):
            w = line.split()
            if "energy" in line and "for set" in line:
                cur, mode = np.zeros(len(self.conn)), "e"
                energy.append(cur)
            elif "displacements" in line and "for set" in line:
                cur, mode = {}, "u"
                tips.append(cur)
            elif w and w[0].isdigit():
                if mode == "e":
                    cur[int(w[0]) - 1] = float(w[1])
                else:
                    cur[int(w[0])] = np.array([float(v) for v in w[1:4]])
        move = [float(np.linalg.norm(t[self.ref[i]])) for t, i in zip(tips, self.loaded)]
        return np.array(energy), move


def _set(head, ids):
    ids = list(ids)
    return [head] + [",".join(map(str, ids[i:i + 16])) for i in range(0, len(ids), 16)]


def find_ccx():
    for c in (os.environ.get("CCX"), os.path.join(os.path.dirname(sys.executable), "ccx.exe"),
              os.path.join(os.path.dirname(sys.executable), "ccx"), shutil.which("ccx")):
        if c and os.path.isfile(c):
            return c
    sys.exit("CalculiX (ccx) not found: set CCX to its path.")


# ---------------------------------------------------------------- surfaces
def surface_stl(field, org, spacing, path, smooth):
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D, vtkWindowedSincPolyDataFilter, vtkPolyDataNormals
    from vtkmodules.vtkIOGeometry import vtkSTLWriter
    img = vtkImageData()
    img.SetDimensions(*field.shape)
    img.SetSpacing(*spacing)
    img.SetOrigin(*org)
    img.GetPointData().SetScalars(numpy_to_vtk(field.ravel(order="F"), deep=True))
    stage = vtkFlyingEdges3D()
    stage.SetInputData(img)
    stage.SetValue(0, 0.5)
    if smooth:
        sm = vtkWindowedSincPolyDataFilter()
        sm.SetInputConnection(stage.GetOutputPort())
        sm.SetNumberOfIterations(25)
        sm.SetPassBand(0.03)
        sm.NormalizeCoordinatesOn()
        stage = sm
    nm = vtkPolyDataNormals()
    nm.SetInputConnection(stage.GetOutputPort())
    nm.ConsistencyOn()
    nm.AutoOrientNormalsOn()
    w = vtkSTLWriter()
    w.SetInputConnection(nm.GetOutputPort())
    w.SetFileName(path)
    w.SetFileTypeToBinary()
    w.Write()
    from vtkmodules.vtkFiltersCore import vtkMassProperties
    mp = vtkMassProperties()
    mp.SetInputConnection(nm.GetOutputPort())
    return mp.GetVolume()


def keep_volume(f, cells):
    """Blurring thins narrow members: scale the field so that `cells` of it lie above 0.5."""
    k = f.size - int(cells)
    level = np.partition(f.ravel(), k)[k]
    return np.clip(f * (0.5 / level), 0, 1)


def quick_stl(grid, origin, h, path, pad=2, up=2):
    """Fast smooth preview of a voxel state."""
    f = ndimage.gaussian_filter(np.pad(grid.astype(np.float32), pad), 0.9)
    fine = ndimage.zoom(f, up, order=3)
    spacing = (np.array(f.shape) - 1) * h / (np.array(fine.shape) - 1)
    fine = keep_volume(fine, grid.sum() * h ** 3 / spacing.prod())
    surface_stl(fine, origin + (0.5 - pad) * h, spacing, path, smooth=True)


def final_stl(grid, cupgrid, origin, h, cups, path, fillet, blur=1.0, fine=0.3):
    """Smoothed body from the voxels, joined to the exact cups with a fillet, minus the exact holes.
    Works on signed distances (negative inside), so the joins can be rounded. `blur` (voxels) smooths away the
    voxel steps; more makes a smoother surface and softer edges."""
    pad = int(np.ceil(fillet / h + 3 * blur)) + 1
    body = grid & ~cupgrid
    body |= cupgrid & ndimage.binary_dilation(body)            # let the body reach into the cup walls
    f = ndimage.gaussian_filter(np.pad(body.astype(np.float32), pad), blur)
    n_in = np.array(f.shape)
    n_out = np.round((n_in - 1) * h / fine).astype(int) + 1
    f = ndimage.zoom(f, n_out / n_in, order=3, output=np.float32)
    n_out = np.array(f.shape)
    sp = (n_in - 1) * h / (n_out - 1)
    inside = keep_volume(f, body.sum() * h ** 3 / sp.prod()) > 0.5
    del f
    d = ndimage.distance_transform_edt(~inside, sampling=sp).astype(np.float32)
    d -= ndimage.distance_transform_edt(inside, sampling=sp).astype(np.float32)
    del inside
    d = ndimage.gaussian_filter(d, 0.5 / sp)                   # smooth the voxel steps of the distance
    org = origin + (0.5 - pad) * h
    for i0 in range(0, n_out[0], 24):                          # slabs, to keep memory low
        i1 = min(i0 + 24, n_out[0])
        g = np.indices((i1 - i0, n_out[1], n_out[2]), dtype=np.float32)
        p = np.stack([org[0] + (g[0] + i0) * sp[0], org[1] + g[1] * sp[1], org[2] + g[2] * sp[2]], -1)
        cup = np.min([c.sdf_outer(p) for c in cups], axis=0)
        hole = np.min([c.sdf_path(p) for c in cups], axis=0)
        slab = smooth_min(d[i0:i1], cup, fillet)
        d[i0:i1] = -smooth_min(-slab, hole, 0.8)               # cut the holes, rounding their mouths
    surface_stl(0.5 - d, org, sp, path, smooth=False)
    import Mesh
    m = Mesh.Mesh(path)                                        # drop slivers the iso surface can leave
    m.removeComponents(100)
    m.removeNonManifolds()
    m.write(path)
    return m.Volume


# ---------------------------------------------------------------- BESO
def filter_field(a, mask, rmin):
    r = int(np.ceil(rmin))
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    k = np.maximum(0.0, rmin - np.sqrt((g ** 2).sum(0)))
    num = ndimage.convolve(a * mask, k, mode="constant")
    den = ndimage.convolve(mask.astype(float), k, mode="constant")
    return np.where(mask, num / np.maximum(den, 1e-12), 0.0)


def beso_update(alpha, n, eidx, des, nd, occ, cupid, rays):
    """The next shape: the cups plus the `n` removable bricks with the highest sensitivity `alpha`.
    -> shape, mask of what hangs on a fixed cup, names of the dowels that would come loose."""
    keep = np.zeros(des.sum(), bool)
    keep[np.argsort(-alpha[des])[:n]] = True
    new = np.zeros(occ.shape, bool)
    new[tuple(eidx.T)] = nd
    new[tuple(eidx[des].T)] = keep
    lbl, _ = ndimage.label(new)            # bricks that share a face; an edge or corner alone is a hinge
    held =np.unique([lbl[cupid == i].max() for i, r in enumerate(rays) if r["fixed"]])
    lost = [r["name"] for i, r in enumerate(rays) if not np.isin(lbl[cupid == i].max(), held)]
    return new, np.isin(lbl, held), lost


def optimise(lab_path, out):
    s, rays = read_lab(lab_path)
    cups = [Cup(r, s) for r in rays]
    lab, cupid, origin, h = build_grid(s, rays, cups)
    ccx = find_ccx()
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        if f.startswith("iter_") or f in ("final.stl", "progress.json", "voxels.npz", "STOP"):
            os.remove(os.path.join(out, f))
    occ, cupgrid = lab > 0, lab == 2
    eidx = np.argwhere(occ)
    nd = cupgrid[tuple(eidx.T)]
    des = ~nd                                                  # bricks the optimisation may remove
    vox = h ** 3 / 1000
    v0 = float(len(eidx) * vox)
    lightest = s["goal"] == "lightest"
    target = None if lightest else int(round(s["volume"] / vox)) - int(nd.sum())
    print(f"{len(rays)} dowels, {sum(r['fixed'] for r in rays)} fixed; voxel {h} mm; design space "
          f"{des.sum() * vox:.1f} cm3, cups {nd.sum() * vox:.1f} cm3; filter (min_member) {s['min_member']:g} mm; goal " +
          (f"lightest with tips moving less than {s['max_move']} mm" if lightest else
           f"stiffest at {s['volume']} cm3"), flush=True)
    if target is not None and target <= 0:
        sys.exit(f"volume {s['volume']} cm3 is less than the cups alone ({nd.sum() * vox:.1f} cm3).")
    x = np.ones(len(eidx), bool)
    hist, prev = [], None
    rate, crossings, best, before, note = s["step"] / 100, 0, None, None, None
    for it in range(int(s["max_iterations"])):
        t0 = time.time()
        grid = np.zeros(occ.shape, bool)
        grid[tuple(eidx.T)] = x
        band = ndimage.binary_dilation(grid, iterations=BAND) & occ | cupgrid
        m = Model(band, cupid, origin, h, cups, rays)
        solid = grid[tuple(m.eidx.T)]
        job = os.path.join(out, "job")
        m.write(job + ".inp", solid)
        e, move = m.solve(job, ccx)
        C = e.sum(1)
        now, vol = int(x[des].sum()), float(x.sum() * vox)    # the shape CalculiX just solved
        ok = max(move) <= s["max_move"]

        # how many removable bricks to keep next, and how far along the run is
        if lightest:
            if it == 0 and not ok:
                sys.exit(f"Even the full design space lets a dowel tip move {max(move):.3f} mm, more than "
                         f"max_move {s['max_move']} mm: allow more, or use thicker cups or lighter forces.")
            if ok and (best is None or vol < best["volume"]):
                best = {"volume": vol, "iteration": it, "grid": grid.copy(), "move": move}
            if not ok and hist[-1]["tip_move_mm_max"] <= s["max_move"]:
                rate, crossings = rate / 2, crossings + 1      # crossed the limit: smaller steps from now on
            nxt = int(now * (1 - rate)) if ok else int(now * (1 + rate)) + 1
            nxt = min(max(nxt, 1), int(des.sum()))
            stage = "removing material" if crossings == 0 else "settling at max_move"
            pct = min(60, 80 * (1 - vol / v0)) if crossings == 0 else 60 + 40 * crossings / CROSSINGS
            done = ok and crossings >= CROSSINGS
        else:
            nxt = max(target, int(now * (1 - rate))) if now > target else target
            stage = "removing material" if now > target else "settling"
            settled = 0
            for r in reversed(hist):
                if r["volume_cm3"] > s["volume"] + 0.05:
                    break
                settled += 1
            pct = 85 * min(max((v0 - vol) / max(v0 - s["volume"], 1e-9), 0), 1) + 15 * min(settled / 10, 1)
            c = [sum(r["compliance_Nmm"]) for r in hist[-9:]] + [float(C.sum())]
            done = now <= target and len(c) == 10 and abs(sum(c[:5]) - sum(c[5:])) / sum(c[5:]) < 5e-3

        quick_stl(grid, origin, h, os.path.join(out, f"iter_{it:03d}.stl"))
        rec = {"iteration": it, "volume_cm3": round(vol, 2), "bricks": len(m.conn),
               "tip_move_mm": [round(v, 4) for v in move], "tip_move_mm_max": round(max(move), 4),
               "compliance_Nmm": [round(float(c), 5) for c in C], "stage": stage, "percent": round(pct),
               "seconds": round(time.time() - t0, 1)}
        hist.append(rec)
        info = {"goal": s["goal"], "loaded": [rays[i]["name"] for i in m.loaded], "start_cm3": round(v0, 2),
                "target_cm3": None if lightest else s["volume"], "max_move_mm": s["max_move"], "history": hist}
        json.dump(info, open(os.path.join(out, "progress.json"), "w"), indent=1)
        print(f"iter {it:3d}  {rec['volume_cm3']:6.2f} cm3  tip move {rec['tip_move_mm']} mm  "
              f"{rec['bricks']} bricks  {rec['seconds']} s  {stage}", flush=True)
        if os.path.exists(os.path.join(out, "STOP")):
            print("stopped by STOP file", flush=True)
            break
        if done:
            print("converged", flush=True)
            break

        # BESO update: keep the `nxt` removable bricks that do the most work
        a = np.zeros(occ.shape)
        a[tuple(m.eidx.T)] = (e / C[:, None]).sum(0) / np.where(solid, 1.0, SOFT ** (1 / 3))   # BESO, penalty 3
        alpha = filter_field(a, occ, s["min_member"] / h)[tuple(eidx.T)]
        if prev is not None:
            alpha = 0.5 * (alpha + prev)
        prev = alpha
        new, held, lost = beso_update(alpha, nxt, eidx, des, nd, occ, cupid, rays)
        if lost and not lightest:                              # `volume` is too little to hold every dowel
            note = (f"{', '.join(lost)} would come loose below {vol:.1f} cm3, so the run stopped and kept the "
                    f"shape before, {before['volume']:.1f} cm3. Allow more volume.")
            print(note, flush=True)
            break
        if lost:                                               # too far: put material back, smaller steps
            rate, crossings = rate / 2, crossings + 1
            print(f"{', '.join(lost)} would come loose: putting material back, smaller steps", flush=True)
            new, held, lost = beso_update(alpha, min(int(now * (1 + rate)) + 1, int(des.sum())), eidx, des, nd,
                                          occ, cupid, rays)
            if lost:                                           # still loose: solve the same shape again
                continue
        before = {"volume": vol, "iteration": it, "grid": grid.copy(), "move": move}
        x = (new & (held | cupgrid))[tuple(eidx.T)]

    keep = best if lightest else before if note else None      # lightest: the lightest shape that met max_move
    if keep is None:
        final = {"iteration": it, "volume_cm3": round(vol, 2), "tip_move_mm": [round(v, 4) for v in move]}
    else:
        grid = keep["grid"]
        final = {"iteration": keep["iteration"], "volume_cm3": round(keep["volume"], 2),
                 "tip_move_mm": [round(v, 4) for v in keep["move"]]}
    if note:
        final["note"] = note
    info["final"] = final
    json.dump(info, open(os.path.join(out, "progress.json"), "w"), indent=1)
    print(f"final shape: iteration {final['iteration']}, {final['volume_cm3']} cm3 of voxels, "
          f"tip move {final['tip_move_mm']} mm", flush=True)
    np.savez_compressed(os.path.join(out, "voxels.npz"), grid=grid, cupgrid=cupgrid, origin=origin, h=h)
    surface(lab_path, out, s, cups)


def surface(lab_path, out, s=None, cups=None):
    if s is None:
        s, rays = read_lab(lab_path)
        cups = [Cup(r, s) for r in rays]
    v = np.load(os.path.join(out, "voxels.npz"))
    h = float(v["h"])
    blur = max(1.0, s["min_member"] / 4 / h)                   # chunky members take a smoother surface
    vol = final_stl(v["grid"], v["cupgrid"], v["origin"], h, cups, os.path.join(out, "final.stl"), s["fillet"],
                    blur) / 1000
    print(f"final.stl: {vol:.1f} cm3, {vol * 1.24:.0f} g of solid PLA", flush=True)


if __name__ == "__main__":
    lab_path = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "lab.FCStd")
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.splitext(lab_path)[0] + "_out"
    if "--surface" in sys.argv:
        surface(lab_path, os.path.abspath(out))
    else:
        optimise(lab_path, os.path.abspath(out))
