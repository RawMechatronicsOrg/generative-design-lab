# Generative Design Lab

Grow a 3D-printable connector for wooden dowels. Point the dowels any way you like in FreeCAD, run one macro,
and watch the part grow, one CalculiX calculation per step.

![From the full design space to the finished connector](docs/growth.png)

**New: [Joint Maker](joint-maker/)** grows a joint between two beams while you move them, with a program of its own in
the folder `joint-maker`. [Try it in the browser](https://rawmechatronics.com/tools/joint-maker/), nothing to install.

[![Joint Maker](joint-maker/docs/joint.png)](joint-maker/)

The rest of this page is about the FreeCAD lab for dowels. It runs on FreeCAD alone: it brings Python, numpy, scipy, VTK and the CalculiX solver (`ccx`).
Tested with FreeCAD 26.3 on Windows.

## Use it

1. Open `lab.FCStd`. Four 12 mm dowels meet at one point, and each ends in a cup. They start as a tree branch:
   `Ray1` is the trunk, held still and pointing down, and three branches spread upwards. Each branch takes 20 N
   in its own direction: `Ray2` is pulled down and outwards, `Ray3` is pushed sideways, which twists it around
   the trunk, and `Ray4` is lifted and pushed sideways.
2. Point the dowels. Select a `Ray` in the tree, choose **Edit → Transform** and drag the rings. Every ray turns
   around the meeting point. To add a dowel, copy and paste a `Ray`.
3. Set the loads. A `Ray` has the property `Fixed` in the **Lab** group: this dowel is held still, and at least
   one must be. Every other ray holds a red arrow, `Force2` and so on. Its tip is where the force acts, `lever` mm
   out from the cup mouth, and it points the way the force pushes. Turn it with **Edit → Transform**; it pivots
   at its tip. Its property `Newtons` is the size of the force. The arrow belongs to its ray, so it turns with
   the ray: after turning a ray, check where its arrow points.
4. Change the settings in the `Settings` spreadsheet if you want to. Column C says what each one does, and this
   picture shows them (the **Help** button shows it too):

   ![What the settings mean](docs/settings.png)

   `goal` chooses what to optimise:
   - `stiffest`: the stiffest part of `volume` cm3.
   - `lightest`: the lightest part whose loaded dowel tips each move less than `max_move` mm under their force.

   `min_member` sets how chunky the part is: no member comes out much thinner than about 2/3 of it. The default
   11 mm gives a solid, chunky part, members about 12 mm thick and none under 6 mm; 3.75 mm (the earlier
   default) gives a fine lattice of 4 to 6 mm members.
5. Run the macro: **Macro → Macros…**, set the macro folder to this repository, then execute
   `GenerativeLab.FCMacro`. The mesh `Result` updates after every iteration, and the progress bar in the status
   bar shows the iteration number. Next to it are three buttons, which stay after the run:
   - **Stop** finishes early and still builds the part from the current shape.
   - **Reset** removes the `Result` and shows the cups again, back to the start geometry.
   - **Help** shows the picture above and one line about each setting.

The part is saved as `lab_out/final.stl`, with exact cups and holes. A picture of every iteration, with its
number written in the corner, goes to `lab_out/frames/`. To make a timelapse:

```
ffmpeg -framerate 12 -i lab_out/frames/iter_%03d.png -pix_fmt yuv420p timelapse.mp4
```

To change only the `fillet` after a run, rebuild the surface without running CalculiX again:

```
<FreeCAD>/bin/python optimize.py lab.FCStd --surface
```

## Files

| File | What it does |
|---|---|
| `joint-maker/` | Joint Maker, with a description of its own |
| `lab.FCStd` | the starting setup: dowels, cups, `Settings` |
| `GenerativeLab.FCMacro` | saves the document, starts `optimize.py` and shows each iteration |
| `optimize.py` | the optimisation. Runs without the GUI too: `<FreeCAD>/bin/python optimize.py lab.FCStd` |
| `make_lab.py` | builds `lab.FCStd` from scratch (run it as a macro) |

## How it works

1. The design space is the convex hull of all cups. The cups stay solid, and the holes and the paths of the
   dowels stay empty.
2. The space is cut into cubes (voxels). Each cube becomes one brick element for CalculiX.
3. CalculiX runs one load case per loaded dowel. Each dowel is a rigid body glued into its cup, and its force
   acts at the tip of its arrow. CalculiX also reports how far that tip moves.
4. Cubes that carry little strain energy are removed and useful ones come back, `step` % of the material per
   iteration (the BESO method).
   - `stiffest`: until the part reaches `volume`. Then it keeps adjusting until its stiffness changes by less
     than 0.5 % over 10 iterations.
   - `lightest`: until a dowel tip moves more than `max_move`. Then material goes back in, and the step is halved
     every time the tip moves cross the limit. After four halvings it stops and keeps the lightest shape that met
     the limit.

   If a step would cut a loaded dowel loose, it is not taken. With `stiffest` that means `volume` is too little
   for these dowels: the run stops, keeps the shape of the iteration before and says so in the Report view. With
   `lightest` material goes back in and the step is halved. Either way it stops at `max_iterations`.
5. The final surface is built from signed distances: the smoothed body (the bigger `min_member`, the smoother) is
   joined to the exact cups with a rounded fillet (`fillet`, 3 mm), and the exact holes are cut last.

![Joins without and with the fillet](docs/fillet.png)

What it optimises: stiffness, never strength. With `stiffest` the loads only say which directions must be
stiff; doubling every force gives the same shape. With `lightest` the size of the forces matters: doubling them
doubles every tip move, so the part needs more material to stay under `max_move`. The tip moves are measured on
the voxel shape; the smoothed `final.stl` differs a little.

The BESO loop is about 70 lines in `optimize.py` (`optimise`, `filter_field`), written for this lab so it can
be read in one sitting. [fandaL/beso](https://github.com/fandaL/beso) is a full open-source BESO for CalculiX
with more options, such as stress limits and casting filters. Fed the same model, it grew nearly the same part,
about 5 % less stiff, in 34 minutes instead of 9.

With the default tree branch (goal `stiffest`, 44 cm3, `min_member` 11 mm) the run took 29 iterations and about
7 minutes; `final.stl` is 44.2 cm3, about 55 g of PLA, and the dowel tips move 0.08 to 0.10 mm. With the earlier
defaults (every branch pulled straight down, members from 3.75 mm) 18 cm3 took 61 iterations and 9 minutes,
tips 0.30 to 0.36 mm; 15 cm3 took 65 iterations, tips 0.49 to 0.66 mm; at 12 cm3 it stopped at 14.5 cm3,
because less would have cut a dowel loose; goal `lightest` (`max_move` 0.5 mm) took 78 iterations and ended at
15.8 cm3, tips 0.41 to 0.49 mm. A run takes 7 to 25 minutes on a 16-thread CPU, depending on what else it is
doing; most of that time is CalculiX. A voxel of 1.0 mm gives finer members but takes several times longer.

## Limits

- Linear elastic only. PLA is treated as solid and the same in every direction (E = 3.5 GPa). Real prints are
  weaker across the layers, and the result says nothing about when the part breaks.
- The numbers compare shapes with each other. Test a printed part before you trust it.

## License

MIT, see [LICENSE](LICENSE).
