"""The solver process. The window sends the scene, this side answers with the shape of every step.

In:  {"scene": Scene, "rev": n} the task changed · {"grow": True, "rev": n} start from the full room · {"lay": bool} whether
     anyone looks at the part on the plate · {"export": path} write the STL as it lies there · None: quit.
Out: {"ready": True} · {"blocked": text} · {"error": traceback} · {"failed": text}, the shape stays; with "raw" it could not be
     smoothed · {"exported": paths} · a frame: points, normals, triangles of the grown material, the voxels it is made
     of ("cells", see parts.cubes) and the numbers · {"numbers",
     "sure"} checked on a fine grid · {"apart"} the material is too thin to join the grips · {"part": {...}} the part for the plate:
     points, triangles, the corners of its "hull", the "ways" to lay it that are offered, what the colours of the pull go up to ("warm", MPa) and the most supports
     any way takes ("most", cm3); None: that failed · {"print": {...}} how it lies the way the scene asks for, "up": the pull between the
     layers at its points, its supports to be drawn ("pillars"), and as "hand" the numbers of the way it was turned to by hand.
Answers about a shape carry the rev of the task they belong to.
"""
from dataclasses import replace
import traceback
import numpy as np

IDLE = 0.3                         # seconds without a change before the fine check: a hand on the mouse goes first
SOFTER = 2                         # a smooth part this many times softer than the raw shape is not the same part
THREAD = 10                        # and this many times softer than the raw shape on the coarse grid, it hangs on a thread
ROUGH = "This shape could not be smoothed, so it stays as it grew. More material or a smaller voxel helps"


def run(pipe):
    try:
        import engine
        from printing import Bench
        from skin import Skin
        pipe.send({"ready": True})
        _loop(pipe, engine, Skin, Bench)
    except (EOFError, BrokenPipeError):
        pass                                                       # the window is gone
    except Exception:
        pipe.send({"error": traceback.format_exc(), "fatal": True})


def _loop(pipe, engine, Skin, Bench):
    scene = live = skin = F = raw = None                           # F: the surface that is shown, raw: as it grew
    shown = form = look = None                                     # what the grid, the shape and its surface were made for
    drawn, unchecked, numbers, last = 0, False, None, {}
    fitted = faired = None                                         # the spline of the finished surface; whether F is it ("raw": it cannot be)
    check = bench = None                                           # the shape on the fine grid; the workbench for printing it; False if that failed
    rev, printed, asked, told = 0, None, False, None               # number of the task; the one last laid on the plate; whether to; the part last sent
    while True:
        news = {}
        busy = live is not None and (not live.resting or drawn or check is not None and asked and printed != rev)
        wait = 0 if busy else IDLE if unchecked or live is not None and scene.fair and not faired else None
        while pipe.poll(wait):
            m = pipe.recv()
            if m is None:
                return
            news.update(m)
            wait = 0
        try:
            if "scene" in news:
                scene, rev = news["scene"], news["rev"]
                key = _geometry(scene)
                same, form = scene.form() == form, scene.form()
                want = scene.fair, scene.smooth, scene.fillet
                if not same or want != look:
                    check = bench = faired = None                  # they belong to another shape
                if same and want != look and live is not None:     # the smooth surface stays until there is another one
                    drawn, unchecked = max(drawn, int(not scene.fair)), True
                if not same or want[:2] != (look or want)[:2]:
                    fitted = None                                  # the fillet alone does not change the spline
                look = want
                if key != shown or live is None:
                    shown = key
                    live = engine.Live(scene, live)
                    skin, F, check, bench = Skin(live.m), None, None, None
                else:
                    live.m.scene = scene
                    if not same:
                        live.set_material(scene.material)
                        live.wake()
            if "lay" in news:
                asked, printed, told = news["lay"], None, None
            if live is None and news.get("grow") and scene is not None:
                live = engine.Live(scene)                          # after an error: from the beginning
                skin, F = Skin(live.m), None
            if live is None:
                continue
            if news.get("grow"):
                rev, check, bench, faired, fitted = news["rev"], None, None, None, None
                live.grow()
                skin.ema = None
            if "export" in news:
                try:
                    if not live.resting or bench is None:          # it changed while the name was being typed
                        raise RuntimeError("the shape has changed. Try again once it is ready")
                    _export(pipe, live, Skin, news["export"], bench and bench.up(scene), faired)
                except Exception as e:                             # a locked file or a full card: the shape stays
                    pipe.send({"failed": f"The STL was not saved: {e}"})
            if not scene.carrying():
                live.quiet = 3                                     # no load, or they cancel out: nothing to optimise for, but show it
                unchecked = False
                if "grow" in news or "scene" in news and (not same or F is None):
                    drawn, numbers = 1, []
            if not live.resting:
                live.step()
                drawn, unchecked, check, bench, faired, fitted = 6, True, None, None, None, None
                numbers = live.m.report(live.K)
            elif not drawn and not news and F is not None:
                if scene.fair and not faired:
                    try:
                        fitted = fitted or _fair(pipe, engine, live, skin)
                        G = fitted.field(scene.fillet * scene.wall, skin.kept_cm3 + live.grown_cm3, raw, live.x)
                        out = {**last, **_shape(skin, G), "cm3": skin.volume(skin.part(G)), "smooth": True, "rev": rev}
                        F, faired = G, fitted                      # only now everything is of the finished shape
                        pipe.send(out)
                    except engine.Cancelled:
                        pass
                    except Exception:                              # a thin part is lost at every size of the patches
                        faired = "raw"
                        pipe.send({"failed": ROUGH, "rev": rev, "raw": True})
                elif unchecked:
                    unchecked = False
                    try:
                        fine = engine.Check(scene, cancelled=pipe.poll)
                        smooth = scene.fair and faired not in (None, "raw")
                        found, lost = _judge(engine, fine, skin, F, raw if smooth else None, numbers)
                        if lost:
                            faired, F = "raw", raw
                            pipe.send({"failed": ROUGH, "rev": rev, "raw": True})
                            pipe.send({**last, **_shape(skin, F), "rev": rev})
                        if any(n["mean"] > THREAD * m["mean"] for n, m in zip(found or [], numbers)):
                            raise engine.Apart
                        check = fine
                        good = fine.m.h <= 0.4 * scene.wall        # a thin wall on a large joint stays coarse even here
                        pipe.send({"numbers": found or numbers, "sure": bool(found and good), "rev": rev})
                    except engine.Cancelled:                       # the hand is back on the mouse
                        unchecked = True
                    except engine.Apart:
                        pipe.send({"apart": True, "rev": rev})
                    except engine.Blocked:                         # only the fine grid sees that the grips or beams touch
                        raise
                    except Exception:                              # the coarse numbers stay, marked as such
                        check = False
                        pipe.send({"numbers": numbers, "sure": False, "rev": rev})
                elif check is not None and asked and printed != rev:
                    printed = rev
                    try:
                        if bench is None:
                            bench = Bench(scene, skin, F, check)
                    except Exception:
                        bench = False
                    if told is not bench:
                        told = bench
                        pipe.send({"part": bench and {"points": bench.body.v, "triangles": bench.body.f, "hull": bench.body.hull(), "ways": bench.told,
                                                      "warm": bench.warm, "most": bench.most} or None, "rev": rev})
                    if bench:
                        up = bench.up(scene)
                        pipe.send({"print": {"up": up.tolist(), "pull": bench.strain.paint(bench.body.v, up), "pillars": bench.body.one(up)[2],
                                             "hand": scene.hand and bench.lie(bench.up(replace(scene, lay="hand")))}, "rev": rev})
                continue
            if not drawn:
                continue
            drawn -= 1
            cm3 = skin.kept_cm3 + live.grown_cm3
            F = raw = skin.field(live.x, cm3, follow=0.5, whole=live.resting and not drawn)
            last = {"cm3": cm3, "kept": skin.kept_cm3, "grown": live.grown_cm3, "resting": live.resting, "starved": live.starved,
                    "numbers": numbers, "smooth": False,
                    "cells": {"grown": live.x & (live.m.lab == 1), "h": live.m.h, "origin": live.m.origin, "world": live.m.world}}
            pipe.send({**last, **_shape(skin, F), "rev": rev})
        except engine.Blocked as e:
            live, unchecked, drawn = None, False, 0
            pipe.send({"blocked": str(e), "rev": rev})
        except (EOFError, BrokenPipeError):
            raise
        except Exception:
            live, unchecked, drawn = None, False, 0
            pipe.send({"error": traceback.format_exc(), "rev": rev})


def _geometry(s):
    """Everything that changes the grid; forces and the amount of material do not."""
    return (s.fixed, s.voxel, *((b.round, b.size, b.lo, b.hi, b.pose.tobytes(), repr(b.grip)) for b in s.beams))


def _shape(skin, F):
    v, n, f = skin.mesh(F)
    return {"points": v, "normals": n, "triangles": f}


def _judge(engine, fine, skin, F, raw, coarse):
    """The numbers of the part on the fine grid, and whether its smooth surface has lost a member that is too thin to follow: then
    they are those of the raw shape. raw: that shape, None if F is it; coarse: its numbers on the grid it grew on."""
    solve = lambda surface: fine.report(skin, skin.part(surface))
    softer = lambda a, b: any(n["mean"] > SOFTER * m["mean"] for n, m in zip(a or [], b or []))
    if raw is None:
        return solve(F), False
    try:
        found = solve(F)
    except engine.Apart:
        return solve(raw), True
    if not softer(found, coarse):
        return found, False
    try:                                                           # the coarse grid flatters thin members: ask the same grid about both
        rough = solve(raw)
        if softer(found, rough):
            return rough, True
    except engine.Apart:
        pass
    return solve(F), False                                         # what is printed is judged by what was solved last


def _fair(pipe, engine, live, skin):
    from fair import Fair

    def stop():
        if pipe.poll():
            raise engine.Cancelled
    s = live.m.scene
    return Fair(live, skin, s.smooth * s.wall, stop=stop)


def _export(pipe, live, Skin, path, up, faired):
    """The part as one body, ready on the plate; caps of grips in halves beside it, cut face down, in files of their own. up: the build
    direction, False if none is known."""
    import solids
    scene = live.m.scene
    skin = Skin(live.m, fine=scene.wall / 7, points=8e6)
    cm3 = skin.kept_cm3 + live.grown_cm3
    F = skin.field(live.x, cm3, whole=True)
    if scene.fair and faired != "raw":
        coarse, faired.skin = faired.skin, skin
        try:
            F = faired.field(scene.fillet * scene.wall, cm3, F, live.x)
        finally:
            faired.skin = coarse
    v, _, f = skin.mesh(F)
    part, caps = solids.from_arrays(v, f), []
    for b in scene.beams:
        g = solids.grip(b)
        if b.grip.style == "halves":
            caps.append(g.trim_by_plane((1, 0, 0), 0).rotate((0, -90, 0)))
            g = g.trim_by_plane((-1, 0, 0), 0)
        part += g.transform(b.frame()[:3])
    pieces = sorted(part.decompose(), key=lambda m: -m.volume())
    if pieces[0].volume() < 0.95 * part.volume():
        raise RuntimeError("the material is too thin to join the grips. Add some")
    part = pieces[0]                                               # crumbs aside
    if up is not False:
        from printing import frame
        part = part.transform(np.c_[frame(up).T, np.zeros(3)])
        low = part.bounding_box()
        part = part.translate((-(low[0] + low[3]) / 2, -(low[1] + low[4]) / 2, -low[2]))
        caps = [c.translate((0, 0, -c.bounding_box()[2])) for c in caps]
    stem = path[:-4] if path.lower().endswith(".stl") else path
    names = [path] + [f"{stem}_cap_{i}.stl" for i in range(1, len(caps) + 1)]
    for m, name in zip([part] + caps, names):
        solids.write_stl(m, name)
    pipe.send({"exported": names})
