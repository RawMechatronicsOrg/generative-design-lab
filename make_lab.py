"""Build the starting FreeCAD document: dowels meeting at one point, each ending in a cup.

Open it in FreeCAD as a macro (Macro > Macros... > make_lab.py > Execute): it writes lab.FCStd next to itself
and shows it.

Each ray is an App::Part named RayN with its origin at the meeting point, so rotating it with
Edit > Transform swings the cup around that point. Its properties (group "Lab"):
    Fixed  - this dowel is held still
    Force  - force on this dowel, N, in world axes, applied `lever` mm out along the dowel
Sizes shared by all cups live in the spreadsheet "Settings".
"""
import os
import FreeCAD as App
import Part  # noqa: F401  (loads the Part workbench types)

SETTINGS = [  # alias, value, unit note
    ("bore", 12.2, "mm, hole for a 12 mm dowel"),
    ("wall", 3.0, "mm, cup wall"),
    ("bottom", 3.0, "mm, cup bottom"),
    ("height", 15.0, "mm, cup height"),
    ("distance", 25.0, "mm, meeting point to cup bottom"),
    ("lever", 60.0, "mm, where the force acts, from the cup mouth"),
    ("fillet", 3.0, "mm, rounding where the body meets a cup"),
    ("volume", 18.0, "cm3, whole part after optimisation"),
    ("voxel", 1.5, "mm, grid of the optimisation (1.0 = finer, several times slower)"),
    ("step", 5.0, "%, material removed per iteration (bigger = fewer iterations, rougher result)"),
    ("max_iterations", 150, "stop here even if the shape still changes"),
]

# direction (azimuth, elevation in degrees), fixed, force N
RAYS = [
    ((0, -90), True, (0, 0, 0)),
    ((0, 20), False, (0, 0, -20)),
    ((125, -10), False, (0, 0, -20)),
    ((235, 45), False, (0, 0, -20)),
]

WOOD, CUP, POST = (0.80, 0.62, 0.40), (0.95, 0.55, 0.15), (0.45, 0.55, 0.65)


def direction(az, el):
    import math
    a, e = math.radians(az), math.radians(el)
    return App.Vector(math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))


def add_ray(doc, n, d, fixed, force):
    ray = doc.addObject("App::Part", f"Ray{n}")
    ray.addProperty("App::PropertyBool", "Fixed", "Lab", "This dowel is held still").Fixed = fixed
    ray.addProperty("App::PropertyVector", "Force", "Lab", "Force on the dowel, N, world axes").Force = App.Vector(*force)
    ray.Placement = App.Placement(App.Vector(), App.Rotation(App.Vector(0, 0, 1), d))

    outer = doc.addObject("Part::Cylinder", f"Outer{n}")
    outer.setExpression("Radius", "Settings.bore / 2 + Settings.wall")
    outer.setExpression("Height", "Settings.height")
    outer.setExpression(".Placement.Base.z", "Settings.distance")
    bore = doc.addObject("Part::Cylinder", f"Bore{n}")
    bore.setExpression("Radius", "Settings.bore / 2")
    bore.setExpression("Height", "Settings.height - Settings.bottom + 1")
    bore.setExpression(".Placement.Base.z", "Settings.distance + Settings.bottom")
    cup = doc.addObject("Part::Cut", f"Cup{n}")
    cup.Base, cup.Tool = outer, bore
    dowel = doc.addObject("Part::Cylinder", f"Dowel{n}")
    dowel.setExpression("Radius", "Settings.bore / 2 - 0.1")
    dowel.setExpression("Height", "Settings.height - Settings.bottom + Settings.lever")
    dowel.setExpression(".Placement.Base.z", "Settings.distance + Settings.bottom")
    for o in (outer, bore, cup, dowel):
        ray.addObject(o)
    if App.GuiUp:
        outer.ViewObject.Visibility = bore.ViewObject.Visibility = False
        cup.ViewObject.ShapeColor = POST if fixed else CUP
        dowel.ViewObject.ShapeColor = WOOD
        dowel.ViewObject.Transparency = 60
    return ray


def build(path):
    doc = App.newDocument("GenerativeLab")
    s = doc.addObject("Spreadsheet::Sheet", "Settings")
    for i, (alias, value, note) in enumerate(SETTINGS, start=1):
        s.set(f"A{i}", alias)
        s.set(f"B{i}", str(value))
        s.set(f"C{i}", note)
        s.setAlias(f"B{i}", alias)
    doc.recompute()
    for n, ((az, el), fixed, force) in enumerate(RAYS, start=1):
        add_ray(doc, n, direction(az, el), fixed, force)
    doc.recompute()
    if App.GuiUp:
        import FreeCADGui as Gui
        Gui.ActiveDocument.ActiveView.viewIsometric()
        Gui.SendMsgToActiveView("ViewFit")
    doc.saveAs(path)
    print("wrote", path)


build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab.FCStd"))
if os.environ.get("GDLAB_QUIT") and App.GuiUp:
    import FreeCADGui as Gui
    Gui.getMainWindow().close()
