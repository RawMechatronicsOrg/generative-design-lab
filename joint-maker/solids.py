"""Exact solids in a grip's frame, for the window and for the STL: the grip itself and its screws."""
import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, Mesh, OpType

ROUND = 96                         # segments of a full circle


def _rect(x0, x1, y0, y1):
    return CrossSection([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])


def _x(radius, x0, x1, y, z, n=ROUND):
    """Prism along x; with six sides it has a corner towards +y."""
    return Manifold.cylinder(x1 - x0, radius, radius, n).rotate((0, 0, 90)).rotate((0, 90, 0)).translate((x0, y, z))


def _y(radius, y0, y1, x, z, n=ROUND):
    return Manifold.cylinder(y1 - y0, radius, radius, n).rotate((-90, 0, 0)).translate((x, y0, z))


def profile(beam):
    """Cross-section of the grip."""
    r, o, s, style = beam.r, beam.outer, beam.slit / 2, beam.grip.style
    if beam.round:
        sleeve, bore = CrossSection.circle(o, ROUND), CrossSection.circle(r, ROUND)
    else:
        c = min(0.57 * beam.grip.wall, 3.0)                         # rounded outer corners
        sleeve, bore = _rect(-o, o, -o, o).offset(-c, JoinType.Round, 2, ROUND).offset(c, JoinType.Round, 2, ROUND), _rect(-r, r, -r, r)
    if style == "clamp":
        return sleeve + _rect(-beam.jaw, beam.jaw, 0, beam.reach) - bore - _rect(-s, s, r - 0.3, beam.reach + 1)
    if style == "halves":
        return sleeve + _rect(-beam.base, beam.jaw, -beam.reach, beam.reach) - bore - _rect(-s, s, -beam.reach - 1, beam.reach + 1)
    if style == "set":
        return sleeve + _rect(-beam.boss, beam.boss, 0, beam.reach) - bore
    return sleeve - bore


def grip(beam):
    L, k, style, j = beam.grip.length, beam.screw_, beam.grip.style, beam.jaw
    body, far, y = Manifold.extrude(profile(beam), L).translate((0, 0, -L / 2)), beam.outer + beam.base + 5, beam.screw
    cuts = []
    for z in map(float, beam.screws()):
        if style == "clamp":
            cuts += [_x(k.hole, -far, far, y, z, 48), _x(k.key, j, far, y, z), _x(k.key, -far, -j, y, z), _x(k.nut / np.cos(np.pi / 6), j - k.nut_h, far, y, z, 6)]
        elif style == "halves":
            for w in (y, -y):
                cuts += [_x(k.hole, 0, far, w, z, 48), _x(k.key, j, far, w, z), _x(k.insert, -beam.slit / 2 - k.insert_l, 0, w, z, 48)]
        elif style == "set":
            cuts += [_y(k.hole, 0, beam.reach + 1, 0, z, 48), _y(k.insert, beam.reach - k.insert_l, beam.reach + 1, 0, z, 48)]
    return body - Manifold.batch_boolean(cuts, OpType.Add) if cuts else body


def screws(beam):
    """Screws with their nuts or inserts, or None."""
    k, style, j, y, out = beam.screw_, beam.grip.style, beam.jaw, beam.screw, []
    for z in map(float, beam.screws()):
        if style == "clamp":
            out += [_x(k.head, -j - k.head_h, -j, y, z, 48), _x(k.d / 2, -j, j + 0.3 * k.d, y, z, 32), _x(1.12 * k.nut, j - k.nut_h + 0.1, j - 0.1, y, z, 6)]
        elif style == "halves":
            for w in (y, -y):
                out += [_x(k.head, j, j + k.head_h, w, z, 48), _x(k.d / 2, -beam.slit / 2 - k.insert_l + 1, j, w, z, 32)]
        elif style == "set":
            out += [_y(k.d / 2, beam.r - 0.1, beam.reach + 0.25 * k.d, 0, z, 32), _y(k.insert - 0.05, beam.reach - k.insert_l + 0.1, beam.reach + 0.05, 0, z, 32)]
    return Manifold.batch_boolean(out, OpType.Add) if out else None


def beam(b):
    c = CrossSection.circle(b.size / 2, ROUND) if b.round else _rect(-b.size / 2, b.size / 2, -b.size / 2, b.size / 2)
    return Manifold.extrude(c, b.hi - b.lo).translate((0, 0, b.lo))


def arrays(solid):
    m = solid.to_mesh()
    return np.asarray(m.vert_properties)[:, :3].astype(np.float32), np.asarray(m.tri_verts).astype(np.int64)


def from_arrays(v, f):
    return Manifold(Mesh(vert_properties=np.asarray(v, np.float32), tri_verts=np.asarray(f, np.uint32)))


def write_stl(solid, path):
    v, f = arrays(solid)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    rec = np.zeros(len(f), np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    rec["n"], rec["v"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), t.reshape(-1, 9)
    with open(path, "wb") as out:
        out.write(b"joint".ljust(80) + np.uint32(len(f)).tobytes() + rec.tobytes())
