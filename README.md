# Generative Design Lab

A collection of scripts and small programs for generative design: you say what has to be held and where the forces
act, and the computer grows the part between. Everything here is meant for 3D printing and ends in an STL.

Each tool lives in a folder of its own, with its own description, and works without the others.

| Folder | What it grows | Runs on |
|---|---|---|
| [`joint-maker`](joint-maker/) | a joint between two beams, live, while you move them | Python with Qt, VTK and torch, or [in the browser](https://rawmechatronics.com/tools/joint-maker/) |
| [`freecad-lab`](freecad-lab/) | a connector for wooden dowels that meet at one point | FreeCAD alone, with its CalculiX solver |

## [Joint Maker](joint-maker/)

Two round or square beams stand to each other any way you like, each with a grip on it: a clamp, two halves, set
screws or glue. Pull a force out of a beam with the mouse and the material between the grips rearranges itself as you
go. It also shows how to lay the part on the printer so that the load does not pull its layers apart.

The quickest way to try it is [the web version](https://rawmechatronics.com/tools/joint-maker/): nothing to install.

[![Joint Maker: a round tube across a square bar, and what has grown between their grips](joint-maker/docs/joint.png)](joint-maker/)

## [FreeCAD lab](freecad-lab/)

Point the dowels in a FreeCAD document, turn the force arrows, run one macro, and watch the part grow, one CalculiX
calculation per step. A run takes minutes, not seconds. The optimisation itself is about 70 lines of Python, written
to be read in one sitting.

[![FreeCAD lab: from the full design space to the finished connector](freecad-lab/docs/growth.png)](freecad-lab/)

## How they work

Both use the same method, BESO (bi-directional evolutionary structural optimisation): cut the space into small cubes,
calculate how hard each one works under the load, take away the laziest, bring back the useful ones, repeat.

Both optimise stiffness, not strength. The plastic counts as solid and equal in all directions, so the numbers compare
shapes with each other and do not say when a part breaks. Test a printed part before you trust it.

## License

MIT, see [LICENSE](LICENSE).
