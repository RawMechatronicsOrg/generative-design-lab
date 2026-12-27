# Joint Maker

Two beams stand to each other any way you like, each carries a grip, and a force acts on the loaded one. The material between the grips grows
and rearranges itself while all of this is being moved. Out comes an STL to print.

**[Try it in the browser](https://rawmechatronics.com/tools/joint-maker/)**: the web version does the same, with nothing to install, and opens
the same files. This is the desktop program it was made from (Python, Qt, VTK, torch).

![A round tube across a square bar, and what has grown between their grips](docs/joint.png)

## Start

It needs Python 3.10 or newer.

```
cd joint-maker
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python main.py
```

On Linux the third line is `source .venv/bin/activate`. The fourth one is for an NVIDIA card; leave it out to work on the processor, which is
slower with small voxels but gives the same shapes. Once it is installed, `joint-maker.cmd` starts it on Windows with a double click. It was
made and tried on Windows 10 with an RTX 5060 Ti; on Linux it has not been tried yet.

## How it is used

A gesture means one thing everywhere, there are no tools to switch.

| Where | Drag | Click, or right click |
|---|---|---|
| loaded beam | a force comes out there, towards the hand; a second one is added on its card | its card and its gizmo |
| fixed beam | turns the view | its card and its gizmo |
| grip | the middle slides it along the beam, an end changes its length | its card and its gizmo |
| handle | does what it shows | |
| force | aims it | its card and its gizmo |
| grown material, empty place | turns the view | closes the card |

- The **gizmo** comes up in the middle of the grip once a beam or a grip is clicked, as in any 3D program: arrows move, rings turn, the ball
  moves freely, X is red, Y green and Z blue, along the fixed beam. A grip has an arrow along its beam and a ring about it. Cubes on the thing
  itself change its sizes. What a handle does and the value it has come to are said beside the mouse; the same values can be typed on the
  card. Everything goes with the hand without steps and comes to rest on a round number when it is let go; until the next shape has grown the
  material goes along with the grips. Esc gives up what is being dragged.
- A **force** is an arrow of one length whatever its strength: the shape depends on where the forces point, and on their strengths only against
  each other. Dragging it aims it: it goes with the hand round its foot, on the side towards the eye once the hand has been out past its
  length. Clicked, it has an arrow that moves it along the beam and rings that turn it; its strength is on the card. It acts on the axis of the
  beam: beside it, it would twist the beam as well, which nobody sees.
- A **torque** about the loaded beam's own axis is added on the card of that beam and wound up by dragging its arrow round the beam, through
  zero it turns the other way. All forces and torques act at the same time.
- **Material**, the bar under the view, is the main knob: slider, typed value, or Shift and the wheel anywhere in the view. Under it are
  **Voxel**, the size of the blocks the shape grows from (small ones give finer members and take longer), and **Rounding**, the radius where
  the material meets the grips; at 0 the shape is shown as it grew. **Cubes** beside Voxel shows the cubes the shape is worked out on, live,
  instead of its surface; what is printed is the surface.
- The **numbers** in the corner are the plastic: of the whole part, and of it the grips and the material between them.
- A **card** is a small panel at the right edge with the values of one thing. A change acts at once, closing keeps it, Undo takes it
  back. When a beam gets another size, the material and the voxels keep their proportion to the beams, and the loaded beam makes way if the
  two would come too close.
- **New** makes a joint from nothing: layout, shape and size of both beams, everything on one card and live in the view. Material, voxels
  and force are the usual ones until they are changed. Opening a file, the example and New are steps of undo too.
- The program starts with the joint it was closed with, saved or not. It waits in `%LOCALAPPDATA%\Joint Maker\joint.json`; a second window
  that is open at the same time keeps its own in `joint-2.json`, and so on, and the next start takes the one that was changed last. The
  example is under More.
- **Get STL** shows the part alone on the printer's plate and saves the file. The card lists the ways to lay it with how well the layers hold
  and what supports it takes: the strongest layers, the fewest supports, one in between if it gives up little of both, and by hand. By hand
  the part is turned by the two rings round it; the numbers, the colours of the pull and the supports follow while it turns. It comes to rest
  near a flat side and near an offered way (Alt: it does not). Caps of a grip in two halves go into files of their own, `name_cap_1.stl` and
  so on, cut face down. While nothing can be saved, the card says why.
- The middle button moves the view, the wheel zooms. A force snaps to the axes of the fixed beam within 6° (Alt: it does not), a grip holds
  on at every 90° within 6°. With Ctrl everything goes by steps, turns by 15°.
- By keyboard alone: Tab goes through the top bar, the names in the view, the bar under it and the card, Enter opens a card, Esc closes it,
  arrows turn the view and plus and minus zoom while a name or the view has the focus. In Get STL the part takes the place of the names.
  Ctrl+N, O, S, Shift+S, Z, Y, and Ctrl+E for Get STL.

## Grips

| Kind | How it holds | Fasteners |
|---|---|---|
| Clamp | closes its slit | screw and a nut in a pocket |
| Two halves | the beam goes in from the side, the cap is screwed on from both sides | screws in heat-set inserts |
| Set screws | the screws press on the beam | screws in heat-set inserts |
| Glued | glue or a press fit | none |

Beams are round or square, 4 to 120 mm; walls 1 to 20 mm; screws M3, M4, M5, M6, M8. A grip follows the size of its beam until its own
values are changed. Usual are a wall of 0.14 of the beam, length 2.8 of it, M3 up to 14 mm, M4 up to 22, M5 up to 45, M6 up to 70, M8 above.
Inserts and heads have typical sizes (`SCREWS` in `scene.py`); check them against your own inserts.

## Smooth surface

Once the growing settles, the raw shape is replaced by a smooth one, unless Rounding is 0.

- A net of quads is laid over the grown body and used as the control net of a Catmull-Clark surface, which is a bicubic B-spline wherever
  four patches meet. The net is fitted so that the surface follows the raw shape, held back by the bending of the net.
- The patches are as large as keeps the surface within 0.6 of the thinner wall from the raw shape (99 % of it, both ways). A shape that would
  lose a member is not taken: the patches get smaller, and if that does not help the raw shape stays and the window says so.
- No bar or strut of voxels is cut by a surface, neither by the raw one, which is the blurred voxels, nor by the smooth one, nor in the STL.
  Voxels outside a surface are taken away one by one as long as the part hangs together as before (`members.py`). Where that cannot be
  done, or where one lies more than its own size outside, the surface has lost a member or a web, and it comes back as it grew. The volume stays the same.
- Where it meets the grips there is a fillet, an arc of the radius that Rounding says, 1.4 of the thinner wall to begin with. Slits and holes
  are cut exactly afterwards, and the volume is kept by moving the surface.
- The check of the stiffness, the way to lay the part and the STL use the smooth shape.

## How to lay it on the printer

![The part on the plate: where the load pulls its layers apart, and its supports](docs/get-stl.png)

Layers hold on to each other worse than the plastic itself, so it matters how the part lies, and what hangs over needs supports. The two do
not always speak against each other, so every way is shown with both. For 700 directions and the flat sides of the grips the stresses tell how
hard the load pulls the layers apart (n·S·n):

- the hardest pull in the part (quantile 0.998 of the stress averaged over a wall's thickness, so that the edges of the glued bores do
  not lie);
- the mean pull over the layer that is loaded most, which is small when a large layer is pulled.

The direction with the smallest product of the two is the strongest. All loads count at once, each by the worst direction inside its cone, and
one that presses the layers together takes from the others. "Show where layers are pulled apart" paints the part by that pull, with the same
scale for every way, so that they can be compared by eye.

Supports are estimated for both ends of every direction: under each surface that faces down and leans more than 50° from vertical, the space
down to the part below it or to the plate. A slicer may need more or less, the estimate is there to compare. The strongest way is as strong as
any and takes the fewest supports of those, the last one takes the fewest of all without giving away strength for nothing, and the one in
between is offered when it gives up less than 0.8 of what the two differ in, both shares added. A flat side of a grip stands in for directions
near to it unless that costs much strength, and a way in which the part would stand on next to nothing is not offered. Where hardly any of the
part lies flat on the plate the card asks for a brim.

## How it is worked out

- The loaded beam moves as a rigid body, the fixed one is held, the plastic is glued to both. Only the part and its grips bend.
- BESO loop: solve, take away the laziest voxels, bring back useful ones. A step changes at most 8 % of what has grown. A step that made
  the joint softer than the loss of material explains is undone, so that thin members do not tear.
- All loads act at the same time. A cone of directions is three load cases with weights, not hundreds of vectors. The opposite cone gives
  the same numbers: in a linear model pushing and pulling are the same. Of several loads the mean ones add up to one case, and each keeps
  the scatter of its own directions about its mean. Loads that cancel each other out leave nothing to grow for, the window says so.
- Material may leave the hull of the two grips by 0.4 of the beams, 10 mm for 25 mm. With 3 mm a joint in line was 1.5 times softer; more than
  10 mm makes hardly any joint stiffer. The load of a voxel is spread over 5 mm (for 25 mm beams), so that no member gets much thinner than
  half of that: without it a twisted joint becomes a shell one voxel thick, which can be neither smoothed nor printed.
- The solver is in `fem.py`: conjugate gradients with a geometric multigrid, nothing is put together as a matrix. After a move of a beam it goes on from the last solution, which takes less than half the time. The fields kept from step to step belong to the joint's own motions and each converges by its
  own energy: a long lever loads the softest motion, which a common tolerance does not see.
- Voxels are 0.1 of the beams to begin with, 2.5 mm for 25 mm, but not larger than the thinner wall. The room is never cut into more than
  220 000 of them: a joint too large for the asked size gets the finest that fit it, which is also where the slider begins. A wall thinner
  than a voxel is kept as one whole, softer voxel.
- The fillets and the arrows follow from the wall and the beams, so 6 mm and 60 mm are worked out alike.
- When the shape has settled the drawn part is solved again with 3.5 voxels to the wall. That tells whether the material really joins the
  grips and whether the smooth surface has kept every member, and gives the stresses that decide how strong the layers are.
- Nothing grows where it would be in the way: in a slit and a beam's radius behind it, on the way to the screws, in the place of a cap,
  and on the way a beam takes out of its halves.

## What was checked

The solver and the solids:

- exact solids of the grips against the distances the solver uses: 32 combinations of kind, shape and size 6, 12, 25, 60 mm, volumes
  within 1.7 % (rounded corners);
- layouts: 400 combinations of sizes, kinds, layouts and tilts from −60 to 60°, no beam or grip runs into another, the gap is kept;
- extreme sizes: beams 4 to 120 mm, walls 1 to 20 mm, M3, M5, M8, all kinds (384 combinations): every grip is one piece, halves come apart;
- smooth surface: six joints from 8 to 60 mm, within the asked distance, the volume within 0.2 cm³;
- pull between layers: the force through a section between the grips equals the load (20.0 N of 20);
- a skew joint on the same voxels in CalculiX 2.23 has the same energy, ratio 0.99997.

The window:

- scenarios that drive the real window with mouse and key events: every handle of both beams, both grips and the force, each undone in one step;
  a force pulled towards all six axes; every value of every card; Voxel and Rounding by slider, key and typed, 0 among them; blocked
  arrangements, files of older versions and files that are no joints, a start after closing and after a crash, the keyboard alone;
- the part turned by hand on the plate: the numbers keep up with the hand, the file lies as it is shown;
- a move of the mouse while a handle is dragged takes about 13 ms with the picture, 25 to 40 where a grip or a beam gets another size; 2 of
  them are for the material that goes along;
- saved STL files read back: flat on the plate, the volume the window shows.

## Files

| File | What |
|---|---|
| `main.py`, `window.py` | start; the window: top bar, the bar under the view, undo, files, the link to the solver |
| `view.py`, `parts.py`, `labels.py` | the 3D view and the mouse; what it is put together from; numbers, names and words in it |
| `handles.py`, `glyphs.py`, `drag.py`, `twist.py` | the gizmo of a thing; how it looks; what a drag does; the arrow of a torque |
| `plate.py` | the part on the plate: how it is turned by hand and where it comes to rest |
| `cards.py`, `look.py` | the cards; colours, widgets and drawn pictures |
| `scene.py` | beams, grips, screws, forces, layouts: everything that is saved |
| `worker.py` | the solver process |
| `fem.py`, `engine.py` | elasticity on voxels; BESO |
| `fields.py`, `skin.py` | distances to the grips; the surface |
| `members.py` | which voxels a surface may leave outside: a corner, but no strut |
| `fair.py` | the smooth surface and its fillets |
| `printing.py` | how to lay the part on the printer |
| `solids.py` | exact solids of grips and screws, writing STL |
| `fixtures.py` | numbers for the tests of the web version |

## What is not here

- Tightening of the screws, slip in a grip, bending of the beams themselves.
- A safety factor: the pull between layers compares positions, it does not say when the part breaks. PLA counts as solid and equal in all
  directions. No part from here has been printed.
- STEP: the smooth shape is saved as a mesh, like everything else.
- A check that the beams do not cross outside the joint.
- Handles along the line of sight: a beam or a grip that is seen nearly from its end has none that work along it, a pixel would be many
  millimetres. Turn the view a little, or type the value.

## License

MIT, see [LICENSE](../LICENSE).
