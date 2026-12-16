"""Build the starting FreeCAD document: dowels meeting at one point, each ending in a cup.

Open it in FreeCAD as a macro (Macro > Macros... > make_lab.py > Execute): it writes lab.FCStd next to itself
and shows it.

The default layout is a tree branch: Ray1 is the trunk, held still and pointing straight down, and three loaded
dowels spread upwards at different angles. Each takes 20 N in its own direction: Ray2 is pulled down and outwards,
Ray3 is pushed sideways, which twists it around the trunk, and Ray4 is lifted and pushed sideways.

Each ray is an App::Part named RayN with its origin at the meeting point, so rotating it with
Edit > Transform swings the cup around that point. Its property `Fixed` (group "Lab") holds the dowel still.
A loaded ray holds a red arrow, ForceN, whose tip sits where the force acts, `lever` mm out from the cup mouth.
The arrow points in the direction of the force: turn it with Edit > Transform, which pivots at the tip.
Its property `Newtons` (group "Lab") is the size of the force. The arrow is part of its ray, so it turns
with the ray. Sizes shared by all cups live in the spreadsheet "Settings".
"""
import math
import os
import FreeCAD as App
import Part

SETTINGS = [  # alias, value, note shown in column C and in the Help dialog
    ("bore", 12.2, "mm. Diameter of the hole. 12.2 gives a 12 mm dowel a snug fit."),
    ("wall", 3.0, "mm. Thickness of the cup wall around the dowel."),
    ("bottom", 3.0, "mm. Thickness of the cup bottom, at the end of the dowel."),
    ("height", 15.0, "mm. Length of the cup: how deep the dowel goes in."),
    ("distance", 25.0, "mm. From the meeting point of all dowels to the bottom of each cup."),
    ("lever", 60.0, "mm. From the cup mouth to where the force acts (the tip of the red arrow)."),
    ("fillet", 3.0, "mm. Rounding where the grown body meets a cup."),
    ("goal", "stiffest", "stiffest = the stiffest part of size `volume`. "
                         "lightest = the lightest part whose dowel tips move less than `max_move`."),
    ("volume", 44.0, "cm3. Size of the whole part, cups included. Used when goal is stiffest."),
    ("max_move", 0.5, "mm. How far a dowel tip may move under its force. Used when goal is lightest."),
    ("voxel", 1.5, "mm. Size of the cubes the part is built from. 1.0 = finer, several times slower."),
    ("min_member", 11.0, "mm. Radius of the optimiser's filter: no member comes out much thinner than "
                        "about 2/3 of it. Bigger = chunkier members, smaller = a finer lattice."),
    ("step", 5.0, "%. Material removed per iteration. Bigger = fewer iterations, rougher result."),
    ("max_iterations", 150, "Stop here even if the shape still changes."),
]

# direction of the dowel (azimuth, elevation in degrees), fixed, force in N (world axes)
RAYS = [
    ((0, -90), True, None),                   # the trunk, held still
    ((15, 30), False, (9.7, 2.6, -17.3)),     # pulled down and outwards
    ((140, 55), False, (-12.9, -15.3, 0)),    # pushed sideways: twists the branch around the trunk
    ((250, 20), False, (11.8, 1.9, 16.0)),    # lifted and pushed sideways, square to the dowel
]

WOOD, CUP, POST, RED = (0.80, 0.62, 0.40), (0.95, 0.55, 0.15), (0.45, 0.55, 0.65), (0.85, 0.08, 0.08)
ARROW_LENGTH, HEAD_LENGTH = 40.0, 10.0      # mm, only for the picture: the size of the force is `Newtons`


def direction(az, el):
    a, e = math.radians(az), math.radians(el)
    return App.Vector(math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))


def arrow_shape():
    """An arrow along +Z with its tip at the origin, so that Edit > Transform turns it around the tip."""
    head = Part.makeCone(3.5, 0, HEAD_LENGTH, App.Vector(0, 0, -HEAD_LENGTH))
    shaft = Part.makeCylinder(1.2, ARROW_LENGTH - HEAD_LENGTH, App.Vector(0, 0, -ARROW_LENGTH))
    return shaft.fuse(head).removeSplitter()


def add_arrow(doc, ray, n, force):
    arrow = doc.addObject("Part::Feature", f"Force{n}")
    arrow.Shape = arrow_shape()
    arrow.addProperty("App::PropertyFloat", "Newtons", "Lab",
                      "Size of the force, N. The arrow shows its direction: turn it with Edit > Transform"
                      ).Newtons = force.Length
    world = App.Rotation(App.Vector(0, 0, 1), force)        # the arrow's direction in world axes
    arrow.Placement = App.Placement(App.Vector(), ray.Placement.Rotation.inverted().multiply(world))
    arrow.setExpression(".Placement.Base.z", "Settings.distance + Settings.height + Settings.lever")
    ray.addObject(arrow)
    if App.GuiUp:
        arrow.ViewObject.ShapeColor = RED
    return arrow


def add_ray(doc, n, d, fixed, force):
    ray = doc.addObject("App::Part", f"Ray{n}")
    ray.addProperty("App::PropertyBool", "Fixed", "Lab", "This dowel is held still").Fixed = fixed
    ray.Placement = App.Placement(App.Vector(), App.Rotation(App.Vector(0, 0, 1), d))
    ray.Origin.Label = f"Origin{n}"             # the same names in every language of FreeCAD
    for feature in ray.Origin.OriginFeatures:
        feature.Label = f"{feature.Role}{n}" if feature.Role != "Origin" else f"Centre{n}"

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
    if not fixed:
        add_arrow(doc, ray, n, App.Vector(*force))
    if App.GuiUp:
        outer.ViewObject.Visibility = bore.ViewObject.Visibility = False
        cup.ViewObject.ShapeColor = POST if fixed else CUP
        dowel.ViewObject.ShapeColor = WOOD
        dowel.ViewObject.Transparency = 60
    return ray


def build(path):
    doc = App.newDocument("GenerativeLab")
    s = doc.addObject("Spreadsheet::Sheet", "Settings")
    s.setColumnWidth("C", 640)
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
        view = Gui.ActiveDocument.ActiveView
        view.setAnimationEnabled(False)          # else the file is saved before the camera has turned
        view.viewIsometric()
        view.fitAll()
    doc.saveAs(path)
    print("wrote", path)


build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab.FCStd"))
if os.environ.get("GDLAB_QUIT") and App.GuiUp:
    import FreeCADGui as Gui
    App.closeDocument("GenerativeLab")         # saved already: close it without the "save changes?" question
    Gui.getMainWindow().close()
