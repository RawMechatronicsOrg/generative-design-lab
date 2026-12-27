"""Numbers of this program for the tests of its web version.

python fixtures.py FOLDER [NAME ...]    writes FOLDER/<file>.json; without names, everything. One function per part, each
returning {file name: data}.
"""
import json
import os
import sys


def elastic():
    """elastic.json, for elastic.test.ts and live.test.ts: voxels of six joints, the stiffness of their full rooms, a whole growth;
    on the coarsest one also the energies and stresses of the grown shape, and the growth going on after the beam was moved."""
    import base64
    import copy
    from functools import partial
    import numpy as np
    import torch
    import engine
    from engine import Live, Problem, TOL, XMIN
    from fem import E0
    from scene import Beam, Force, Grip, Scene, arrange, orbiter, rotation

    def runs(a):
        """Runs of equal values: a capital letter for the value, how many of them to the base 36."""
        a = np.asarray(a).astype(int).ravel()
        start = np.concatenate([[0], np.flatnonzero(np.diff(a)) + 1])
        return "".join(chr(65 + v) + np.base_repr(n, 36).lower() for v, n in zip(a[start], np.diff(np.concatenate([start, [len(a)]]))))

    def half(a):
        a = np.asarray(a, float)
        return {"top": float(np.abs(a).max()), "half": base64.b64encode((a / np.abs(a).max()).astype("<f2").tobytes()).decode()}

    short = lambda a: [float(f"{v:.7g}") for v in np.asarray(a).ravel()]

    def careful(m, E):
        """The stiffness in double precision: a long lever loses digits in the single one that the loop works with."""
        single, engine.Solver = engine.Solver, partial(engine.Solver, dtype=torch.float64)
        m.T, m.u = m.T.double(), None
        try:
            return m.solve(E, 1e-10)
        finally:
            engine.Solver, m.T = single, m.T.float()

    def grown(live):
        """The growth to its end, and its shape solved again with care."""
        m, steps = live.m, []
        while not live.resting:
            live.step()
            steps.append(m.its)
        L, w = m.cases()
        x = live.last[0] if live.last else live.x
        K = careful(m, np.where(x, E0, np.where(live.occ, E0 * XMIN ** 3, 0.0)))
        q = np.linalg.solve(K, L.T).T
        return x, {"solid": runs(x), "K": short(K), "work": float((w * (q * L).sum(1)).sum()), "voxels": int(x.sum() - live.nd.sum()), "iterations": steps, "report": m.report(K)}

    fast = orbiter()
    fast.voxel = 3.4
    skew = Scene([Beam(True, 25.0, grip=Grip(0, 60, 0, "halves", 3.5, "M5")), Beam(False, 25.0, grip=Grip(0, 60))], [Force(0, [0, 0, 0], [0, 1, 0], 20.0, "cone", 30.0)])
    arrange(skew, "cross", 25.0, 35.0)
    skew.voxel = 3.1
    long = Scene([Beam(True, 12.0, grip=Grip(0, 34, 0, "clamp", 2.0, "M3")), Beam(True, 12.0, grip=Grip(0, 34, 0, "set", 2.0, "M3"))], [])
    arrange(long, "parallel", 60.0)
    long.material, long.voxel = 10.0, 1.32
    out = {}
    for name, scene in {"fast": fast, "orbiter": orbiter(), "skew": skew, "long": long, "twist": _scene("twist"), "cone": _scene("cone")}.items():
        live = Live(scene)
        m = live.m
        full = np.where(live.occ, E0, 0.0)
        m.solve(full, TOL)
        its = m.its
        K = careful(m, full)
        live.grow()
        x, end = grown(live)
        d = out[name] = {
            "scene": json.loads(scene.to_json()), "h": m.h, "origin": m.origin.tolist(), "shape": list(m.lab.shape), "ref": m.ref.tolist(),
            "world": m.world.ravel().tolist(),
            "cells": runs(m.lab + 3 * m.bore + 9 * (m.sides[0] + 2 * m.sides[1])),
            "full": {"K": short(K), "iterations": its}, "grown": end}
        if name == "fast":
            L, w = m.cases()
            m.u = m.u.float()                                       # fields, energies and stresses take single precision
            m.s.L[0].KE = m.s.L[0].KE.float()
            d["energy"] = half(sum(k * m.unit_energy(m.fields(load[None])[1][0]) for load, k in zip(L, w)).cpu().numpy()[live.occ] * E0)
            some = np.zeros(x.shape, bool)
            some.ravel()[np.flatnonzero(x)[::97]] = True
            d["stress"] = {"every": 97, **half(m.stresses(some)[0].cpu().numpy())}
            moved = copy.deepcopy(scene)
            T = moved.beams[0].pose
            T[:3, :3], T[:3, 3] = rotation(0, 12, 0) @ T[:3, :3], T[:3, 3] + [4.0, -5.0, 3.0]
            other = Live(moved, live)
            d["moved"] = {"scene": json.loads(moved.to_json()), "adopted": int(other.x.sum()), **grown(other)[1]}
            del d["moved"]["solid"]
        if name == "skew":
            m = Problem(scene, scene.wall / 3.5, budget=60_000)
            d["fine"] = {"h": m.h, "shape": list(m.lab.shape), "report": m.report(careful(m, np.where(m.lab > 0, E0, 0.0)))}
    return {"elastic": out}


def geometry():
    """geometry.json, for scene, solids, fields, voxels and skin.test.ts: sizes and volumes of grips, layouts, distances at points,
    voxels of whole scenes, what blocks a joint, and the drawn surface of grown shapes."""
    return {"geometry": _digits({"sizes": _sizes(), "suggested": _suggested(), "usual": _usual(), "layouts": _layouts(), "distances": _distances(), "voxels": _voxels(),
                                 "blocked": _blocked(), "surfaces": _surfaces()})}


def _digits(d):
    """Nine significant digits are enough."""
    if isinstance(d, dict):
        return {k: _digits(v) for k, v in d.items()}
    return [_digits(v) for v in d] if isinstance(d, (list, tuple)) else float(f"{d:.9g}") if isinstance(d, float) else d


def _packed(a):
    """The bytes of an array, deflated, in base64."""
    import base64, zlib
    import numpy as np
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()


def _steps(a, step):
    """Numbers as whole multiples of a step, 16 bits each, packed."""
    import numpy as np
    k = np.round(np.asarray(a, float) / step)
    assert np.abs(k).max() < 32768
    return _packed(k.astype("<i2"))


def _spread(n, half):
    """n points spread evenly over a box around 0; the tests make the same ones."""
    import numpy as np
    return ((0.5 + np.arange(n)[:, None] * 1.2207440846057596 ** -np.arange(1.0, 4)) % 1 * 2 - 1) * half


def _beam(round_, size, style, **grip):
    from scene import Beam, Grip, suggest
    b = Beam(round_, float(size))
    b.grip = Grip(**{**suggest(b), "style": style, **grip})
    b.hold()
    return b


def _plain(b, posed=False):
    return {"round": b.round, "size": b.size, "lo": b.lo, "hi": b.hi, "grip": dict(vars(b.grip)), **({"pose": b.pose.ravel().round(9).tolist()} if posed else {})}


def _scene(name):
    from scene import Force, Scene, arrange, orbiter
    if name == "orbiter":
        return orbiter()
    if name in ("twist", "cone"):                                    # loads that act together
        return _together(name)
    a, b, layout, gap, angle, more = {
        "cross": (_beam(False, 25, "halves"), _beam(True, 30, "clamp"), "cross", 3, 25, {}),
        "tee": (_beam(True, 20, "set"), _beam(False, 20, "set"), "tee", 2, 15, {"voxel": 2.6}),
        "inline": (_beam(True, 25, "glue"), _beam(True, 16, "glue"), "inline", 4, 0, {"fixed": 0}),
        "small": (_beam(True, 6, "clamp"), _beam(False, 6, "clamp"), "cross", 3, 0, {}),
        "corner": (_beam(False, 40, "clamp", bolt="M6"), _beam(True, 32, "halves"), "corner", 5, -20, {"voxel": 2.7}),
        "parallel": (_beam(False, 20, "halves"), _beam(False, 50, "halves", wall=3.0), "parallel", 6, 0, {}),
    }[name]
    cone = ("cone", 40.0) if name == "tee" else ()
    s = Scene([a, b], [Force(1 - more.get("fixed", 1), [0, 0, 0], [0, 1.0, 0], 20.0, *cone)], **more)
    arrange(s, layout, gap, angle)
    s.usual()
    for name, value in more.items():
        setattr(s, name, value)
    return s


def _together(name):
    """The example with a torque beside its force, and a small joint with a cone and a torque."""
    from scene import Force, Scene, arrange, orbiter, twist_at
    s = orbiter()
    if name == "cone":
        s = Scene([_beam(True, 16, "clamp"), _beam(False, 20, "glue")], [Force(0, [0, 0, 0], [0, 1.0, 0], 20.0, "cone", 25.0)])
        arrange(s, "cross", 3, 20)
    s.forces.append(Force(s.free, twist_at(s.beams[s.free]), [0, 0, 1], 3.0, "twist"))
    if name == "cone":
        s.usual()
    return s


def _sizes():
    import solids
    out = []
    for style in ("clamp", "halves", "set", "glue"):
        for round_ in (True, False):
            for size, more in ((6, {}), (16, {"bolt": "M3", "wall": 6.0}), (25, {}), (25, {"bolt": "M8", "length": 30.0}), (40, {"bolt": "M6", "pitch": 9.0}), (90, {})):
                b = _beam(round_, size, style, **more)
                g, s = solids.grip(b), solids.screws(b)
                out.append({"beam": _plain(b), **{n: round(float(getattr(b, n)), 9) for n in ("r", "outer", "slit", "jaw", "base", "screw", "boss", "reach")}, "pitch": float(b.pitch()),
                            "screws": b.screws().tolist(), "lengths": [float(v) for v in b.lengths()], "volume": g.volume(), "screwVolume": s.volume() if s else 0.0,
                            "box": [round(v, 4) for v in g.bounding_box()], "genus": g.genus()})
    return out


def _suggested():
    """Of every size the desktop window offers."""
    import numpy as np
    from scene import Beam, suggest
    return [list(suggest(Beam(True, d)).values()) for d in np.arange(4, 120.5, 0.5).tolist()]


def _usual():
    """Of beams of two sizes, in one layout after another."""
    import itertools
    from scene import Force, LAYOUTS, Scene, arrange, finest
    out = []
    for n, sizes in enumerate(itertools.product((6, 8, 16, 20, 25, 50, 100), repeat=2)):
        s, layout = Scene([_beam(True, sizes[0], "clamp"), _beam(False, sizes[1], "clamp")], [Force(0, [0, 0, 0], [0, 1.0, 0])]), list(LAYOUTS)[n % 5]
        arrange(s, layout, 3)
        s.usual()
        out.append({"sizes": sizes, "layout": layout, "material": s.material, "reach": s.reach, "voxel": s.voxel, "newtons": s.forces[0].newtons, "finest": finest(s)})
    return out


def _layouts():
    from scene import Force, Scene, arrange
    out, kinds = [], (("clamp", True, 25, "clamp", False, 25, 1), ("halves", True, 12, "set", False, 40, 0), ("glue", False, 60, "halves", True, 20, 1))
    for n, layout in enumerate(("cross", "tee", "corner", "parallel", "inline")):
        for i, (angle, gap) in enumerate(((0.0, 3.0), (35.0, 0.0), (-60.0, 11.5))):
            sa, ra, da, sb, rb, db, fixed = kinds[(i + n) % 3]
            s = Scene([_beam(ra, da, sa), _beam(rb, db, sb)], [Force(1 - fixed, [0, 0, 0], [0, 1.0, 0])], fixed=fixed)
            before = [_plain(b) for b in s.beams]
            arrange(s, layout, gap, angle)
            out.append({"layout": layout, "gap": gap, "angle": angle, "fixed": fixed, "before": before, "beams": [_plain(b, True) for b in s.beams],
                        "at": s.forces[0].at, "dir": s.forces[0].dir, "corners": [b.corners()[k].round(9).tolist() for b in s.beams for k in (0, 3, 6)]})
    return out


def _distances():
    """bore, body, cuts and bare of one grip at points of its frame."""
    import numpy as np, torch
    from fields import grip
    out = []
    for style in ("clamp", "halves", "set", "glue"):
        for round_, size in ((True, 25), (False, 50)) if style in ("clamp", "set") else ((True, 80), (False, 12)):
            b = _beam(round_, size, style)
            half = np.array([1.4 * max(b.outer, b.jaw, b.base), 1.3 * b.reach, 0.7 * b.grip.length + b.r])
            d = torch.stack(grip(torch.as_tensor(_spread(300, half)), b), -1).numpy()
            step = float(np.abs(d).max() / 32000)
            out.append({"beam": _plain(b), "half": half.tolist(), "step": step, "values": _steps(d, step)})
    return out


def _code(m, p):
    """What Problem says of each voxel, at other points than their middles: lab + 4 bore + 16 gaps + 32 sides."""
    import numpy as np
    from fields import scene_fields
    bores, ends, kept, _, cut, bare = scene_fields(p, m.scene, m.world)
    lab, mark, (one, two) = m.label(p, bores, ends, kept, cut, bare)
    return (lab + 4 * mark + 16 * ((cut < 0) & (mark == 0)) + 32 * one + 64 * two).cpu().numpy().astype(np.uint8)


def _voxels():
    import itertools
    import numpy as np, torch
    from engine import Problem
    from fields import Room, scene_fields
    out = []
    for name in ("orbiter", "cross", "tee", "inline", "small", "corner", "parallel", "small check", "orbiter coarse", "cross coarse", "inline coarse", "twist", "cone"):
        s = _scene(name.split()[0])
        if name.endswith("coarse"):                                  # voxels far larger than the walls
            s.voxel = 6.0
            for b, wall in zip(s.beams, (1.5, 3.5)):
                b.grip.wall = wall
        how = {"h": s.wall / 3.5, "budget": 60_000} if name.endswith("check") else {}
        m = Problem(s, **how)
        code = (m.lab + 4 * m.bore + 16 * m.gaps + 32 * m.sides[0] + 64 * m.sides[1]).astype(np.uint8)
        # voxels whose middle lies on a border: single precision decides them by chance
        middle = torch.stack(torch.meshgrid(*[torch.as_tensor(m.origin[a] + (np.arange(k) + 0.5) * m.h) for a, k in enumerate(m.lab.shape)], indexing="ij"), -1)
        border = np.zeros(code.shape, bool)
        for d in itertools.product((-1, 1), repeat=3):
            border |= _code(m, middle + 1e-4 * torch.tensor(d, dtype=torch.float64)) != code
        centre, half = (m.room.lo + m.room.hi) / 2, (m.room.hi - m.room.lo) / 2 + 2
        p = torch.as_tensor(_spread(160, half) + centre)
        _, _, kept, _, cut, bare = scene_fields(p, s, m.world)
        d = torch.stack([torch.minimum(*kept), torch.minimum(cut, bare), Room(s, m.grid)(p)], -1).numpy()
        step = float(np.abs(d).max() / 32000)
        whole, (L, w) = m.joined(m.lab > 0), m.cases()
        out.append({"name": name, "scene": json.loads(s.to_json()), **how, "is": {"h": m.h, "origin": m.origin.tolist(), "shape": list(m.lab.shape), "ref": m.ref.tolist(),
                    "world": m.world.ravel().tolist()}, "code": _packed(code), "border": _packed(np.packbits(border)), "borders": int(border.sum()), "room": int((m.lab == 1).sum()), "kept": int((m.lab == 2).sum()),
                    "joined": int(whole.sum()), "loads": L.tolist(), "weights": w.tolist(),
                    "centre": centre.tolist(), "half": half.tolist(), "step": step, "values": _steps(d, step)})
    return out


def _blocked():
    """The free beam moved step by step towards the held one and away: what stops the joint, or null."""
    from engine import Blocked, Problem

    def trouble(s):
        try:
            m = Problem(s)
            return None if m.joined(m.lab > 0) is not None else "no-room"
        except Blocked as e:
            return "beam-in-grip" if "through" in str(e) else "grips-collide"
    out = []
    for name in ("orbiter", "cross", "small", "tee", "parallel"):
        s = _scene(name)
        free = s.beams[s.free]
        way, start = s.beams[s.fixed].frame()[:3, 3] - free.frame()[:3, 3], free.pose.copy()
        found = []
        s.voxel *= 1 + len(out) % 2                                   # large voxels find the same
        for t in (-0.5, 0.05, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0):
            free.pose = start.copy()
            free.pose[:3, 3] += t * way
            found.append([t, trouble(s)])
        free.pose = start
        out.append({"scene": json.loads(s.to_json()), "way": way.tolist(), "found": found})
    from scene import Force, Scene, arrange
    s = Scene([_beam(True, 12, "glue"), _beam(False, 25, "halves")], [Force(0, [0, 0, 0], [0, 1.0, 0])])
    arrange(s, "cross", 3)
    s.beams[1].grip.turn = -90.0                                     # the cap, which takes no material, faces the other grip
    out.append({"scene": json.loads(s.to_json()), "way": [0, 0, 0], "found": [[0, trouble(s)]]})
    return out


def _surfaces():
    """Grown shapes: their voxels, and points of the drawn surface."""
    import numpy as np
    from engine import Live
    from skin import Skin
    out = []
    for name, steps, fine in (("orbiter", 45, 2), ("orbiter", 10, 2), ("cross", 30, 2), ("small", 30, 3)):
        s = _scene(name)
        live = Live(s)
        for _ in range(steps):
            live.step()
        k = Skin(live.m, live.m.h / fine, 250_000 if fine == 2 else 9e5)
        cm3 = k.kept_cm3 + live.grown_cm3
        F = k.field(live.x, cm3)
        v, n, f = k.mesh(F)
        few = np.random.default_rng(1).choice(len(v), 250, replace=False)
        out.append({"scene": json.loads(s.to_json()), "fine": fine, "x": _packed(np.packbits(live.x)), "voxels": int(live.x.sum()), "cm3": cm3, "kept": k.kept_cm3,
                    "volume": k.volume(k.part(F)), "grown": k.volume(F), "step": k.fine, "lo": k.lo.tolist(), "shape": list(k.shape), "vertices": len(v), "triangles": len(f),
                    "points": _steps(v[few], 1 / 64), "normals": _steps(n[few], 1 / 32000)})
    return out


def finish():
    """finish.json, for fair, print and stl.test.ts: grown shapes, their smooth surface with fillets, the fine check, how hard every
    way to print pulls at the layers and what supports it takes, which ones are offered, and the volumes of the bodies in the file."""
    from types import SimpleNamespace
    import numpy as np
    from engine import E0, Live, Problem
    import fair, printing, solids
    from skin import Skin
    short = lambda a: [[float(f"{v:.4g}") for v in row] for row in a]
    out = []
    for name in ("orbiter", "halves", "set", "glue", "twist", "cone"):
        s = _finished(name)
        live = Live(s)
        while not live.resting:
            live.step()
        skin = Skin(live.m)
        cm3 = skin.kept_cm3 + live.grown_cm3
        F = fair.Fair(live, skin, s.smooth * s.wall)
        G = F.field(s.fillet * s.wall, cm3, skin.field(live.x, cm3, whole=True), live.x)
        v, _, _ = skin.mesh(G)
        few = np.random.default_rng(1).choice(len(v), 300, replace=False)
        # a check as coarse as that of the CPU in the browser, on whose every voxel the directions are judged
        m = Problem(s, s.wall / 3.5, budget=60_000)
        solid = (m.lab == 2) | ((m.lab > 0) & (skin.sample(skin.part(G), m.p) < 0).cpu().numpy())
        m.solve(np.where(solid, E0, 0.0), 2e-4)
        bench = printing.Bench(s, skin, G, SimpleNamespace(m=m, solid=solid))
        strain, body, up = bench.strain, bench.body, bench.told[0]["up"]
        dirs = printing.directions(s)[::15]
        spots = body.v[np.random.default_rng(2).choice(len(body.v), 200, replace=False)]
        # the file: the largest body of the exact union, and the caps of grips in halves
        fine = Skin(live.m, fine=s.wall / 7, points=6e6)
        F.skin = fine
        w, _, f = fine.mesh(F.field(s.fillet * s.wall, cm3, fine.field(live.x, cm3, whole=True), live.x))
        part, caps = solids.from_arrays(w, f), []
        for b in s.beams:
            g = solids.grip(b)
            if b.grip.style == "halves":
                caps.append(g.trim_by_plane((1, 0, 0), 0).volume() / 1e3)
                g = g.trim_by_plane((-1, 0, 0), 0)
            part += g.transform(b.frame()[:3])
        out.append({"name": name, "scene": json.loads(s.to_json()), "x": _packed(np.packbits(live.x)), "cm3": cm3, "grown": live.grown_cm3,
                    "fair": {"off": F.off, "patch": float(F.patch), "points": len(F.net), "grown": skin.volume(G)}, "surface": _steps(v[few], 1 / 64),
                    "check": {"h": m.h, "shape": list(m.lab.shape), "solid": _packed(np.packbits(solid))}, "dirs": dirs.round(6).tolist(), "pulls": short(strain.judge(dirs)),
                    "lie": short(np.stack(body.lie(np.concatenate([dirs, -dirs])), 1)),
                    "flat": short([[body.one(u)[1] for u in np.concatenate([np.concatenate([b.frame()[:3, :3].T, -b.frame()[:3, :3].T]) for b in s.beams])]])[0],
                    "ways": bench.told, "warm": bench.warm, "most": bench.most,
                    "choice": _choice(len(out)), "spots": _steps(spots, 1 / 64), "paint": short([strain.paint(np.round(spots * 64) / 64, up)])[0],
                    "volumes": [max(p.volume() for p in part.decompose()) / 1e3, *caps]})
    return {"finish": _digits(out)}


def _choice(seed):
    """Made-up ways to lay a part down, some of them equal, the steps that lead from the strongest to the fewest supports, and those that are offered."""
    import numpy as np
    from printing import offers, steps
    rng = np.random.default_rng(seed)
    worse = np.sort(np.r_[1, 1 + rng.exponential(1.0, 79)]).round(2)
    support = np.maximum(rng.uniform(0, 60, 80) / worse ** rng.uniform(0, 3) - rng.uniform(0, 4), 0).round(1)
    k = rng.permutation(80)
    worse, support, all_ = worse[k], support[k], steps(worse[k], support[k], 100.0)
    return {"worse": worse.tolist(), "support": support.tolist(), "cm3": 100.0, "steps": all_, "offers": offers(worse[all_], support[all_])}


def _finished(name):
    from scene import Force, Scene, arrange, orbiter
    if name == "orbiter":
        return orbiter()
    if name in ("twist", "cone"):
        return _together(name)
    a, b, layout, gap, angle, kind, more = {
        "halves": (_beam(False, 25, "halves"), _beam(True, 30, "clamp"), "cross", 3, 25, ("cone", 30.0), {"voxel": 3.1}),
        "set": (_beam(True, 20, "set"), _beam(False, 20, "set"), "tee", 2, 15, ("both", 40.0), {"voxel": 2.6}),
        "glue": (_beam(True, 25, "glue"), _beam(True, 16, "glue"), "inline", 14, 10, ("both", 0.0), {"fixed": 0, "voxel": 1.95}),
    }[name]
    s = Scene([a, b], [Force(1 - more.get("fixed", 1), [0, 0, 0], [0, 1.0, 0], 20.0, *kind)], fixed=more.get("fixed", 1))
    arrange(s, layout, gap, angle)
    s.usual()
    s.voxel = more["voxel"]
    return s


if __name__ == "__main__":
    folder, names = sys.argv[1], sys.argv[2:]
    here = sys.modules[__name__]
    parts = [n for n, f in list(vars(here).items()) if callable(f) and getattr(f, "__module__", None) == __name__ and not n.startswith("_")]
    os.makedirs(folder, exist_ok=True)
    for part in names or parts:
        for name, data in getattr(here, part)().items():
            path = os.path.join(folder, name + ".json")
            with open(path, "w", newline="\n") as f:
                json.dump(data, f, separators=(",", ":"))
            print(path, os.path.getsize(path) // 1024, "KB")
