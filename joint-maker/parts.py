"""What the 3D view is put together from: VTK's pieces, exact solids with their edges, the grown material, the arrows of a force and of a
torque, the cone."""
import numpy as np
from manifold3d import CrossSection, Manifold
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkFiltersCore import vtkFeatureEdges, vtkPolyDataNormals
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
import solids

EDGE, LIT = (0.13, 0.15, 0.17), (0.75, 0.38, 0.0)                    # edges of a solid, and of the one under the mouse


def polydata(v, f, normals=None):
    out, pts, cells = vtkPolyData(), vtkPoints(), vtkCellArray()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(v, np.float32), deep=True))
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(f) + 1, 3, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(f, np.int64).ravel(), deep=True))
    out.SetPoints(pts)
    out.SetPolys(cells)
    if normals is not None:
        out.GetPointData().SetNormals(numpy_to_vtk(np.ascontiguousarray(normals, np.float32), deep=True))
    return out


def sharp(data, angle=30):
    """With normals that break where two faces meet at more than this, degrees."""
    n = vtkPolyDataNormals()
    n.SetInputData(data)
    n.SetFeatureAngle(angle)
    n.Update()
    return n.GetOutput()


def matrix(T):
    m = vtkMatrix4x4()
    m.DeepCopy(np.asarray(T, float).ravel())
    return m


def along(d):
    """A rotation that takes z to d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    e = np.cross(d, np.eye(3)[np.argmin(np.abs(d))])
    e /= np.linalg.norm(e)
    return np.stack([np.cross(e, d), e, d], 1)


def actor(renderer, colour, opacity=1.0, flat=False):
    a = vtkActor()
    a.SetMapper(vtkPolyDataMapper())
    a.GetMapper().ScalarVisibilityOff()
    p = a.GetProperty()
    p.SetColor(*colour)
    p.SetOpacity(opacity)
    p.SetSpecular(0.15)
    p.SetSpecularPower(20)
    if flat:
        p.LightingOff()
    renderer.AddActor(a)
    return a


class Solid:
    """An exact solid: faces with sharp edges and the edges as thin lines."""

    def __init__(self, renderer, colour, lines=True):
        self.faces, self.lines, self.key = actor(renderer, colour), actor(renderer, EDGE, flat=True) if lines else None, None
        self.faces.GetProperty().SetAmbientColor(1.0, 0.62, 0.2)

    def shape(self, key, make):
        if key == self.key:
            return
        self.key = key
        data = polydata(*solids.arrays(make()))
        self.faces.GetMapper().SetInputData(sharp(data))
        if self.lines:
            e = vtkFeatureEdges()
            e.SetInputData(data)
            e.SetFeatureAngle(30)
            e.BoundaryEdgesOff()
            e.NonManifoldEdgesOff()
            e.ColoringOff()
            e.Update()
            self.lines.GetMapper().SetInputData(e.GetOutput())

    def place(self, T):
        for a in (self.faces, self.lines):
            if a:
                a.SetUserMatrix(matrix(T))

    def show(self, on):
        for a in (self.faces, self.lines):
            if a:
                a.SetVisibility(bool(on))

    def light(self, on):
        """Stand out: warmer, with thick edges."""
        self.faces.GetProperty().SetAmbient(0.16 if on else 0.0)
        if self.lines:
            self.lines.GetProperty().SetColor(*(LIT if on else EDGE))
            self.lines.GetProperty().SetLineWidth(3.0 if on else 1.0)


def holds_of(s):
    """Where the grips are: their frames, half their length and how far they reach around."""
    return [(b.frame(), b.grip.length / 2, b.outer) for b in s.beams]


class Skin:
    """The grown material. Until the next shape is there it goes along with the hand, each of its points with the grip it is nearer to."""

    def __init__(self, renderer, colour):
        self.actor, self.known, self.then, self.moves = actor(renderer, colour), False, None, None
        self.actor.VisibilityOff()
        self.locator = vtkStaticCellLocator()                        # finds where a line meets it: it is too fine to try every triangle

    def show(self, frame, holds):
        """holds: where the grips were when this shape was made, or None."""
        self.known = frame is not None
        if self.known:
            self.made, self.then, self.share, self.moves = (frame["points"], frame["normals"]), holds, None, None
            self.data = polydata(frame["points"], frame["triangles"], frame["normals"])
            self.now = [vtk_to_numpy(a) for a in (self.data.GetPoints().GetData(), self.data.GetPointData().GetNormals())]       # VTK's own memory
            self.actor.GetMapper().SetInputData(self.data)
            self.locator.SetDataSet(self.data)

    def stretch(self, holds):
        """holds: where the grips are now; None: the shape stands as it was made."""
        moves = holds and self.then and [a[0] @ np.linalg.inv(b[0]) - np.eye(4) for a, b in zip(holds, self.then)]
        if not moves or max(np.abs(m).max() for m in moves) < 1e-6:
            moves = None
        if not self.known or moves is None and self.moves is None or moves and self.moves and all(map(np.array_equal, moves, self.moves)):
            return
        self.moves = moves
        for made, now, turned in zip(self.made, self.now, (False, True)):
            now[:] = made
            for m, w in zip(moves or (), self._shares() if moves else ()):
                if m.any():
                    now += w * (made @ np.float32(m[:3, :3].T) + (0 if turned else np.float32(m[:3, 3])))
        for a in (self.data.GetPoints().GetData(), self.data.GetPoints(), self.data.GetPointData().GetNormals(), self.data):
            a.Modified()

    def _shares(self):
        """How far each point goes with either grip, from how far it is from both: worked out once for a shape."""
        if self.share is None:
            p, off = self.made[0], []
            for T, half, radius in self.then:
                d, a = p - np.float32(T[:3, 3]), np.float32(T[:3, 2])
                off.append(np.maximum(np.linalg.norm(d - np.outer(np.clip(d @ a, -half, half), a), axis=1) - radius, 0) + 1e-3)
            t = np.clip((off[0] / (off[0] + off[1]) - 0.12) / 0.76, 0, 1)
            w = np.float32(t * t * (3 - 2 * t))[:, None]
            self.share = 1 - w, w
        return self.share


GAP = 0.07                                                           # between two cubes, of their side
CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]) - 0.5
SIDES = [((-1, 0, 0), (0, 4, 7, 3)), ((1, 0, 0), (1, 2, 6, 5)), ((0, -1, 0), (0, 1, 5, 4)), ((0, 1, 0), (3, 7, 6, 2)), ((0, 0, -1), (0, 3, 2, 1)), ((0, 0, 1), (4, 5, 6, 7))]


def cubes(cells):
    """The voxels the grown material is made of, as a frame of the solver has them, drawn one by one: points, normals and triangles, world.
    Those with a neighbour on every side are not seen and left out."""
    g, h, T = cells["grown"], cells["h"], cells["world"]
    p = np.pad(g, 1)
    inner = np.logical_and.reduce([np.roll(p, d, a) for a in range(3) for d in (1, -1)])[1:-1, 1:-1, 1:-1]
    mid = cells["origin"] + (np.argwhere(g & ~inner) + 0.5) * h
    v = np.stack([mid[:, None] + CORNERS[list(at)] * h * (1 - GAP) for _, at in SIDES], 1).reshape(-1, 3)
    n = np.tile(np.repeat([way for way, _ in SIDES], 4, 0), (len(mid), 1))
    f = (np.array([[0, 1, 2], [0, 2, 3]]) + 4 * np.arange(6 * len(mid))[:, None, None]).reshape(-1, 3)
    return {"points": (v @ T[:3, :3].T + T[:3, 3]).astype(np.float32), "normals": (n @ T[:3, :3].T).astype(np.float32), "triangles": f}


def arrow(length, thick):
    head = min(5 * thick, length * 0.6)
    return Manifold.cylinder(length - head, thick, thick, 20) + Manifold.cylinder(head, 2.6 * thick, 0, 28).translate((0, 0, length - head))


def bent(radius, sweep, thick):
    """An arrow bent round z, from x on, millimetres and degrees. Its head lies on the chord of its own length."""
    long = np.degrees(5 * thick / radius)
    rod = Manifold.revolve(CrossSection.circle(thick, 20).translate((radius, 0)), 120, max(sweep - long, 3))
    return rod + Manifold.cylinder(5 * thick, 2.6 * thick, 0, 28).translate((0, 0, -2.5 * thick)).rotate((-90, 0, 0)).translate((radius, 0, 0)).rotate((0, 0, sweep - long / 2))


def cap(radius, angle):
    """Solid cone with a round bottom, apex at the origin, around +z."""
    if angle <= 0:
        return Manifold()
    ball = Manifold.sphere(radius, 64)
    if angle > 89.5:
        return ball.trim_by_plane((0, 0, 1), 0)
    r = 1.5 * radius
    if angle < 45:
        return ball ^ Manifold.cylinder(r, 0.01, r * np.tan(np.radians(angle)), 64)
    outside = Manifold.cylinder(r / np.tan(np.radians(angle)), 0.01, r, 64)
    return (ball ^ outside) + (ball.trim_by_plane((0, 0, 1), r / np.tan(np.radians(angle)) - 1e-3) if r / np.tan(np.radians(angle)) < radius else Manifold())
