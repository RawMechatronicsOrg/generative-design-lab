# Generative Design Lab

Grow a 3D-printable connector for wooden dowels. Point the dowels any way you like in FreeCAD, run one macro,
and watch the part grow, one CalculiX calculation per step.

![From the full design space to the finished connector](docs/growth.png)

Everything here runs on FreeCAD alone: it brings Python, numpy, scipy, VTK and the CalculiX solver (`ccx`).
Tested with FreeCAD 26.3 on Windows.

## Use it

1. Open `lab.FCStd`. Four 12 mm dowels meet at one point, and each ends in a cup.
2. Point the dowels. Select a `Ray` in the tree, choose **Edit → Transform** and drag the rings. Every ray turns
   around the meeting point. To add a dowel, copy and paste a `Ray`.
3. Set the loads. Each `Ray` has two properties in the **Lab** group:
   - `Fixed`: this dowel is held still. At least one dowel must be fixed.
   - `Force`: the force on this dowel in newtons, in world axes. It acts `lever` mm out along the dowel.
4. Change the settings in the `Settings` spreadsheet if you want to: bore, wall, cup height, fillet, target
   volume, voxel size, `step` (% of material removed per iteration) and `max_iterations`.
5. Run the macro: **Macro → Macros…**, set the macro folder to this repository, then execute
   `GenerativeLab.FCMacro`. The mesh `Result` updates after every iteration, and the progress bar in the status
   bar shows the iteration number. The **Stop** button next to it finishes early and still builds the part from
   the current shape.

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
| `lab.FCStd` | the starting setup: dowels, cups, `Settings` |
| `GenerativeLab.FCMacro` | saves the document, starts `optimize.py` and shows each iteration |
| `optimize.py` | the optimisation. Runs without the GUI too: `<FreeCAD>/bin/python optimize.py lab.FCStd` |
| `make_lab.py` | builds `lab.FCStd` from scratch (run it as a macro) |

## How it works

1. The design space is the convex hull of all cups. The cups stay solid, and the holes and the paths of the
   dowels stay empty.
2. The space is cut into cubes (voxels). Each cube becomes one brick element for CalculiX.
3. CalculiX runs one load case per loaded dowel. Each dowel is a rigid body glued into its cup.
4. Cubes that carry little strain energy are removed and useful ones come back, `step` % of the material per
   iteration (the BESO method), until the part reaches the target volume. Then it keeps adjusting until its
   stiffness changes by less than 0.5 % over 10 iterations, or until `max_iterations`.
5. The final surface is built from signed distances: the smoothed body is joined to the exact cups with a
   rounded fillet (`fillet`, 3 mm), and the exact holes are cut last.

![Joins without and with the fillet](docs/fillet.png)

What it optimises: the stiffest shape for the volume you allow. The loads only say which directions must be
stiff; doubling every force gives the same shape. It does not check strength.

The BESO loop is about 70 lines in `optimize.py` (`optimise`, `filter_field`), written for this lab so it can
be read in one sitting. [fandaL/beso](https://github.com/fandaL/beso) is a full open-source BESO for CalculiX
with more options, such as stress limits and casting filters. Fed the same model, it grew nearly the same part,
about 5 % less stiff, in 34 minutes instead of 9.

With the default settings a run takes about 60 iterations, around 9 minutes on a 16-thread CPU. Most of that
time is CalculiX. A voxel of 1.0 mm gives finer members but takes several times longer.

## Limits

- Linear elastic only. PLA is treated as solid and the same in every direction (E = 3.5 GPa). Real prints are
  weaker across the layers, and the result says nothing about when the part breaks.
- The numbers compare shapes with each other. Test a printed part before you trust it.
