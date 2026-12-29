# The stress suite

Sixty-six parts built to be slow, one table that says where each of them spends its time, and a
baseline to hold the next change to.

The tests in the crates ask whether the kernel is *right*. The hundred probes in the crates'
`examples/` folders each ask how long *one* thing takes, and were each written after that thing
was found slow in a part somebody was drawing. This suite asks the question before somebody
finds out: every kind of body, every way of combining them, counted up until the cost shows, and
the same columns for all of them, so a part that is slow somewhere new stands out in a column
rather than in a bug report.

## Running it

From the repository root, on a machine doing nothing else:

```
python benchmarks/stress/run.py                      # all of it: over twenty minutes
python benchmarks/stress/run.py --only "count-*"     # the cases whose names match
python benchmarks/stress/run.py --no-gpu             # the application and the kernel: seven minutes
python benchmarks/stress/run.py --no-cpu --no-gpu    # only build the cases: one minute
python benchmarks/stress/run.py --write-baseline     # and keep this run as the baseline
python benchmarks/stress/run.py --strict             # exit 1 on anything slower, or different
```

It builds the application and the two cost programs in release (`--no-build` to use what is
there), runs every case, and writes `target/stress/results.md` and `results.json`. The
application is run with its settings and temporary files pointed at a scratch folder, so
nothing of yours is read or written. `--app <path>` runs the cases in another build of the
application instead, which is how a release you have installed is compared with the tree.

`--only` chooses the rows that are costed and shown, not what the application builds: it
builds the whole folder every time, forty seconds of it, because a case's build time depends
on where in a launch it is built (see *What the timings are worth*).

## What a case is

A folder with a `scene.ffc` in it: a console script, the same language as the application's
console and its `--run`, that builds one part and saves it as `target/stress/<case>.fform`.
Each starts with a comment saying what it strains. A script is the case rather than a saved
document because a script also measures *building* the part, which is where the application's
own costs are (a check before each edit, a recompile after it, a shader for each new
structure), and because it still reads after the file format moves on.

| prefix | what it is |
|---|---|
| `leaf-*` | One kind of body at a size where its own cost shows: a cage, an Expression block, a coil, a thread, each lattice, a revolve, a sweep, a loft. |
| `count-*` | One thing counted up at three sizes, so the *growth* is the measurement: pattern copies, bodies in a union, blends in a chain, holes in a plate, a curve's degree, a profile's points, lattice cells, stacked modifiers, cages, loft sections. Written by `make_counted.py`; change that and run it, not the folders. |
| `part-*` | Whole parts that mix them the way a real one does: a bracket, a heat exchanger, a bolt, an enclosure, an impeller, a manifold, a knob, an implant, and one with everything in it. |

To add a case, add a folder with a `scene.ffc` that ends in
`saveas file=target/stress/<folder name>.fform`. Nothing else names the cases.

## Reading the table

One row a case. Left to right is the order a part meets these costs in.

| column | what it is | from |
|---|---|---|
| nodes | Blocks in the part's graph. | the document |
| build | Running the script in the application, start to finish. | the console log |
| stall | The longest single frame while it ran: the longest the window stood still. | the console log |
| compile | The kernel compiling the graph to a field at 0.25 mm, nothing kept from before. | `stress_cost` |
| again | The same compile with the leaves of the last one kept: what an edit costs. | `stress_cost` |
| reading | One reading of the field at a point anywhere in the part's box, one thread. | `stress_cost` |
| near | One reading at a point near the surface, where a mesher and a ray both spend their readings. | `stress_cost` |
| tree, relax, flip | The three dear stages of a tessellation: finding the surface, settling the vertices on it, and mending badly shaped triangles. | `stress_cost` |
| tessellate | A whole Coarse tessellation (`--detail` for another preset), all threads. | `stress_cost` |
| triangles | What it made. A count that moves is a mesh that moved. | `stress_cost` |
| generate | Writing and validating the part's shader. | `document_cost` |
| pipelines | The graphics driver compiling it: the wait before a new structure is first drawn. | `document_cost` |
| draft, still | One frame while the view moves, and one at rest, at 1280 x 720. | `document_cost` |

A dash is a column that could not be taken; the note says why.

Below the table, **how the counted cases grow**: each family's cost at its largest size over
its smallest, and the power that is. `n^0.0` is a cost that does not care how many there are,
`n^1.0` is one that is paid once a body, and anything well above one is a part that will stop
being usable at a size somebody will reach.

Then **against the baseline**: what is slower or faster by half as much again *and* by more
than the column's noise, and what **answers differently**. `stress_cost` fingerprints the
field's value at two thousand fixed points and every vertex and triangle of the mesh; a change
that was meant to make something faster and nothing else leaves both fingerprints alone, and
one that moves them has changed what the kernel builds. That line is the one to read first.

## The baseline

`baseline.json` is one run on one machine: its `machine` block says which. Times on another
machine are not comparable with it, so on a new machine write a baseline before the change and
compare after it. The fingerprints do not depend on how fast the machine is, but they are of
the bits: another processor's or another system's sines and powers may round differently and
give a different mesh that is no worse, so they too are compared on one machine.

**What the timings are worth.** A reading is timed on four threads at once and the least
disturbed is kept, and every document is read before any is tessellated, because a single
thread sharing a core with something else -- or timed just after every core has been busy --
reads the same field in twice the time. Measured that way the reading columns repeat to within
a fifth with the application's own tests running beside them. The tessellation columns use
every core and move with whatever else the machine is doing. The floors in `run.py` (`HELD`)
are set so that neither is reported: a row is called slower when it is half as much again as
the baseline *and* further from it than the column's floor.

**The build and stall columns are of the whole folder's run**: one launch of the application,
every case in order. A case built at the start of a launch is a different measurement. On an
idle machine `count-holes-16` builds in 1.0 s in the folder's run, in 1.2 to 1.5 s in a folder
of one to four cases, and in 1.5 to 1.8 s launched alone, all in the same program. What the
application's first seconds are slower for has not been found. Until it is, a build time is
comparable only with one taken at the same place in the same run, which is why `--only` still
builds everything, and a part built first thing in a new window takes longer than its row says.

**The draft frame of some cases is one of two times.** In about one case in six a draft frame
of 720 pixels takes 13 ms in one run and 22 ms in the next, in the same program on an idle
machine: `count-sweep-degree-04` read 22.6, 13.8, 21.7 and 13.3 ms in four runs, and
`count-blend-64`, `part-bracket` and `count-loft-sections-2` move the same way. That is more
than the column's floor, so a run may call two or three draft frames slower or faster that are
neither. Why has not been found. A draft frame reported on its own, in a case whose row reads
near one of those times, is worth a second run before it is believed.

**A cage and an imported mesh are drawn from their bakes since 2026-12-29.** Until then
`document_cost` handed the renderer no bake, so a part of cages alone had its draft and still
timed on frames with nothing in them, and a part with a cage among other bodies on frames
without it. The draft and still of the seven cases that hold a cage (`leaf-cage`,
`leaf-cage-dense`, `count-cages-*`, `part-implant`, `part-everything`) in a baseline measured
before that day are of another picture than the same columns measured since.

**Measure a baseline with nothing else building.** The run takes half an hour and every core.
A build of another checkout beside it doubled the shader columns of the cases it fell on. When
the machine cannot be kept still, run twice and hold the second to the first: what the two
disagree on, other than the draft frames above, was the other program.
