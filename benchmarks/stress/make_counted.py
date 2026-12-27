"""Write the counted stress cases: one construction at three sizes, so its cost has a slope.

A single slow document says something is slow. The same construction at three sizes says how it
grows, which is the question worth asking of a kernel: a row of a thousand that costs what a row
of ten does is solved, one that costs a hundred times as much is the next thing to fix. Each
family below is written at three counts into `count-<family>-<n>/scene.ffc`, as plain console
lines like every other case, so a case can be read, run alone and changed by hand.

    python benchmarks/stress/make_counted.py

Run from the repository root. It rewrites every `count-*` folder and nothing else, and what it
writes does not depend on the machine: the scattered cases draw from a generator defined here.
The written scripts are committed; run this again only after changing a family.
"""
import math
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent


class Draws:
    """A small fixed generator, so a scattered case is the same file on every machine."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF or 1

    def unit(self):
        # Numerical Recipes' linear congruential step; the high bits are the good ones.
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return (self.state >> 8) / float(1 << 24)

    def between(self, low, high):
        return low + (high - low) * self.unit()


def n(value):
    """A number as a console line writes it: three decimals at most, no trailing zeros."""
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def at(*values):
    return ",".join(n(v) for v in values)


def square(prefix, half, z=0.0, turn=0.0, centre=(0.0, 0.0)):
    """Four lines closing a square of half-width `half` at height `z`, turned by `turn` degrees."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    corners = [(centre[0] + c * x - s * y, centre[1] + s * x + c * y) for x, y in corners]
    lines = []
    for i in range(4):
        (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % 4]
        lines.append(f"line p0={at(x0, y0, z)} p1={at(x1, y1, z)} '{prefix}{i + 1}'")
    return lines


def pattern(count):
    return (
        f"a row of {count} balls made by one pattern block",
        [
            "A pattern is one block however many it makes, so the question is whether a reading",
            "pays for the count: it should cost what a handful does, since a point is near at",
            "most a few of them.",
        ],
        [
            "sphere radius=4 centre=0,0,0 'bead'",
            f"pattern target=bead kind=linear count={count} step=10,0,0 'row'",
        ],
    )


def grid(side):
    return (
        f"a {side} by {side} grid of studs on a plate, one pattern block with rows",
        [
            f"{side * side} instances from two counts. The plate is sized to the grid, so the",
            "part grows with it and the picture is the same density at every size.",
        ],
        [
            f"cube size={at(side * 10 + 10, side * 10 + 10, 4)} centre={at((side - 1) * 5, (side - 1) * 5, -2)} 'plate'",
            "cylinder radius=3 from=0,0,0 to=0,0,6 edge=1 'stud'",
            f"pattern target=stud kind=linear count={side} step=10,0,0 rows={side} step2=0,10,0 'studs'",
            "boolean -u in=plate,studs 'part'",
        ],
    )


def nested(depth):
    lines = ["cube size=6,6,6 centre=0,0,0 edge=1 'cell'"]
    steps = ["12,0,0", "0,48,0", "0,0,192"]
    target = "cell"
    for level in range(depth):
        name = f"level{level + 1}"
        if level < 3:
            lines.append(f"pattern target={target} kind=linear count=4 step={steps[level]} '{name}'")
        else:
            lines.append(f"pattern target={target} kind=radial count=4 axis=z origin=-400,-400,0 '{name}'")
        target = name
    return (
        f"a pattern of a pattern, {depth} deep, four at each level ({4 ** depth} cells)",
        [
            "Each level is cheap alone. Nested, a reading folds the point through every level in",
            "turn, and a bound on one level has to survive being repeated by the next.",
        ],
        lines,
    )


def union(count):
    draws = Draws(count)
    side = 30.0 * count ** (1.0 / 3.0)
    lines, names = [], []
    for i in range(count):
        x, y, z = (draws.between(-side / 2, side / 2) for _ in range(3))
        size = draws.between(6, 14)
        name = f"b{i}"
        kind = i % 5
        if kind == 0:
            lines.append(f"sphere radius={n(size)} centre={at(x, y, z)} '{name}'")
        elif kind == 1:
            lines.append(f"cube size={at(size * 2, size * 1.4, size)} centre={at(x, y, z)} edge=1 '{name}'")
        elif kind == 2:
            lines.append(f"cylinder radius={n(size * 0.6)} from={at(x, y, z - size)} to={at(x, y, z + size)} '{name}'")
        elif kind == 3:
            lines.append(f"torus major_radius={n(size)} minor_radius={n(size * 0.3)} centre={at(x, y, z)} '{name}'")
        else:
            lines.append(f"capsule start_radius={n(size * 0.5)} end_radius={n(size * 0.3)} from={at(x - size, y, z)} to={at(x + size, y, z)} '{name}'")
        names.append(name)
    lines.append(f"boolean -u in={','.join(names)} 'heap'")
    return (
        f"{count} different bodies scattered through a box and joined by one union",
        [
            "Nothing repeats, so nothing folds: every body is its own node with its own place.",
            "A reading far from most of them should not have to visit most of them.",
        ],
        lines,
    )


def blend(count):
    draws = Draws(1000 + count)
    x = y = z = 0.0
    lines = ["sphere radius=8 centre=0,0,0 'b0'"]
    joined = "b0"
    for i in range(1, count + 1):
        x += draws.between(7, 11)
        y += draws.between(-6, 6)
        z += draws.between(-6, 6)
        lines.append(f"sphere radius={n(draws.between(5, 9))} centre={at(x, y, z)} 'b{i}'")
        lines.append(f"boolean -u in={joined},b{i} radius=2 'j{i}'")
        joined = f"j{i}"
    return (
        f"a chain of {count} rounded unions, each joining one more ball to all before it",
        [
            "A blend is not associative, so a chain built one body at a time is a tree as deep",
            "as it is long, and the innermost join is read through every one outside it.",
        ],
        lines,
    )


def holes(count):
    side = int(round(math.sqrt(count)))
    pitch = 16.0
    span = side * pitch + 8
    lines = [f"cube size={at(span, span, 12)} centre={at((side - 1) * pitch / 2, (side - 1) * pitch / 2, 6)} 'block'"]
    target = "block"
    for i in range(count):
        x, y = (i % side) * pitch, (i // side) * pitch
        where = f"at={at(x, y, 12)} dir=0,0,-1"
        kind = i % 4
        if kind == 0:
            spec = "diameter=5 depth=through"
        elif kind == 1:
            spec = "hole=counterbore diameter=5.5 bore_diameter=10 bore_depth=5 depth=through"
        elif kind == 2:
            spec = "hole=countersink diameter=5.5 sink_diameter=11 sink_angle=90 depth=through"
        else:
            spec = "diameter=6 depth=8 tip_angle=118"
        into = " into=plate" if i == 0 else ""
        lines.append(f"hole target={target} {where} {spec}{into} 'h{i}'")
        target = "plate"
    return (
        f"a plate with {count} holes, each its own hole block: plain, counterbored, countersunk, blind",
        [
            "What a drilled part is in practice: not a pattern but a list, every hole placed and",
            "sized on its own, all cut from one body by one difference.",
        ],
        lines,
    )


def wander(count, seed, reach):
    """`count` points climbing a loose helix: no two alike, and it never crosses itself."""
    draws = Draws(seed)
    points = []
    for i in range(count):
        angle = i * 0.9
        radius = reach + draws.between(-reach * 0.15, reach * 0.15)
        points.append((radius * math.cos(angle), radius * math.sin(angle), i * 4.0 + draws.between(-0.8, 0.8)))
    return points


def pipe_degree(count):
    points = wander(count, 2000 + count, 30.0)
    return (
        f"a pipe along one curve of {count} control points, which is one span of degree {count - 1}",
        [
            "A curve is one span, and its degree is its point count less one: every point clicked",
            "raises it. Reading a pipe is finding the nearest place on its curve, so this is what",
            "a long hand-drawn path costs to flatten, to search and to draw.",
        ],
        [
            "curve p=" + ";".join(at(*p) for p in points) + " 'path'",
            "pipe curve=path radius=2 'tube'",
        ],
    )


def pipe_spans(count):
    # A smooth chain: each span runs between two of the wandering points, with the inner two
    # control points placed as a Catmull-Rom spline through them would, so the joins are tangent.
    points = wander(count + 3, 2500 + count, 30.0)
    lines, names = [], []
    for i in range(1, count + 1):
        before, start, end, after = points[i - 1], points[i], points[i + 1], points[i + 2]
        first = tuple(start[k] + (end[k] - before[k]) / 6 for k in range(3))
        second = tuple(end[k] - (after[k] - start[k]) / 6 for k in range(3))
        name = f"c{i}"
        lines.append(f"curve p={at(*start)};{at(*first)};{at(*second)};{at(*end)} '{name}'")
        lines.append(f"pipe curve={name} radius=2 't{i}'")
        names.append(f"t{i}")
    lines.append(f"boolean -u in={','.join(names)} 'tubing'")
    return (
        f"a run of tubing in {count} cubic spans, a pipe along each, joined by one union",
        [
            "A pipe follows one curve, so a long run is a pipe per span. Each is a leaf with a",
            "curve of its own to search, and a reading near one should not pay for the rest.",
        ],
        lines,
    )


def sweep_degree(count):
    points = wander(count, 3000 + count, 40.0)
    return (
        f"a square bar swept along one curve of {count} control points, twisting as it goes",
        [
            "A sweep searches its spine as a pipe does and then reads a section turned by the",
            "law, so it shows what the search costs when the answer is not just a distance.",
        ],
        square("s", 3.0, z=points[0][2], centre=points[0][:2])
        + [
            "curve p=" + ";".join(at(*p) for p in points) + " 'path'",
            "sweep profile=s1 spine=path twist=180 'bar'",
        ],
    )


def profile(count):
    lines = []
    corners = []
    for i in range(count):
        angle = 2 * math.pi * i / count
        radius = 30.0 if i % 2 == 0 else 24.0
        corners.append((radius * math.cos(angle), radius * math.sin(angle)))
    for i in range(count):
        (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % count]
        lines.append(f"line p0={at(x0, y0, 0)} p1={at(x1, y1, 0)} 'g{i}'")
    lines.append("extrude profile=g0 height=10 'wheel'")
    return (
        f"a toothed wheel extruded from a closed outline of {count} lines",
        [
            "An extrusion reads its outline in the plane. Every tooth is a corner, so a reading",
            "near the rim is near many edges, and the outline's index is what keeps that cheap.",
        ],
        lines,
    )


def lattice_cells(per_side):
    cell = 60.0 / per_side
    return (
        f"a gyroid sheet filling a 60 mm cube at {per_side} cells a side ({per_side ** 3} cells)",
        [
            "The formula costs the same at any cell size. What grows is the surface: the area a",
            "frame has to march through and a mesh has to cover goes up with the cell count.",
        ],
        [
            "cube size=60,60,60 'block'",
            f"tpms cell=gyroid cell_size={n(cell)} phase=sheet thickness={n(cell * 0.1)} origin=0,0,0 'core'",
            "boolean -i in=core,block 'part'",
        ],
    )


def modifiers(depth):
    lines = ["cube size=30,20,60 centre=0,0,0 edge=3 'bar0'"]
    for i in range(depth):
        source, name = f"bar{i}", f"bar{i + 1}"
        kind = i % 4
        if kind == 0:
            lines.append(f"twist target={source} rate=0.4 axis={'zxy'[(i // 4) % 3]} origin=0,0,0 '{name}'")
        elif kind == 1:
            lines.append(f"move target={source} by={at(3, -2, 1)} -wrap '{name}'")
        elif kind == 2:
            lines.append(f"turn target={source} by={at(0, 7, 11)} -wrap '{name}'")
        else:
            lines.append(f"scale target={source} by=1.03 -wrap '{name}'")
    return (
        f"one bar under a stack of {depth} modifiers: twist, move, turn, scale, in turn",
        [
            "Each modifier maps the point before the body is read, and a twist loosens the bound",
            "on how fast the distance can change, so a deep stack is read slowly twice over: more",
            "work per reading, and shorter steps towards the surface.",
        ],
        lines,
    )


def cages(count):
    side = int(math.ceil(count ** 0.5))
    lines, names = [], []
    for i in range(count):
        name = f"k{i}"
        lines.append(f"cage '{name}'")
        lines.append(f"cageextrude cage={name} faces={i % 6} distance=40")
        lines.append(f"refine cage={name}")
        if i:
            lines.append(f"move target={name} by={at((i % side) * 130, (i // side) * 130, 0)}")
        names.append(name)
    if count > 1:
        lines.append(f"boolean -u in={','.join(names)} radius=6 'bodies'")
    return (
        f"{count} subdivision cages, each edited and refined, joined with a rounded union",
        [
            "A cage is the dearest leaf to build and to read. Several in one part is an ordinary",
            "sculpted assembly, and each one is a field of its own to build, search and draw.",
        ],
        lines,
    )


def loft_sections(count):
    lines, firsts = [], []
    for i in range(count):
        t = i / (count - 1)
        half = 18.0 - 8.0 * math.sin(math.pi * t) if count > 2 else 18.0 - 6.0 * t
        lines += square(f"s{i}_", half, z=t * 90.0, turn=t * 60.0)
        firsts.append(f"s{i}_1")
    lines.append(f"loft sections={','.join(firsts)} smooth=true 'skin'")
    return (
        f"a loft through {count} square sections, each turned and resized",
        [
            "A loft's field is built from samples of its skin, so more sections is more to build",
            "as well as more to read. Each section here is turned, so the skin twists between them.",
        ],
        lines,
    )


FAMILIES = [
    # A pattern builds 512 copies at most, so that is where these two stop.
    ("pattern", pattern, [8, 64, 512]),
    ("grid", grid, [4, 10, 22]),
    ("nested", nested, [2, 3, 4]),
    ("union", union, [8, 32, 128]),
    ("blend", blend, [4, 16, 64]),
    ("holes", holes, [4, 16, 64]),
    ("pipe-degree", pipe_degree, [4, 12, 36]),
    ("pipe-spans", pipe_spans, [8, 32, 128]),
    ("sweep-degree", sweep_degree, [4, 12, 36]),
    ("profile", profile, [12, 48, 192]),
    ("lattice-cells", lattice_cells, [3, 12, 24]),
    ("modifiers", modifiers, [2, 8, 32]),
    ("cages", cages, [1, 4, 16]),
    ("loft-sections", loft_sections, [2, 4, 8]),
]


def main():
    for old in HERE.glob("count-*"):
        if old.is_dir():
            shutil.rmtree(old)
    written = 0
    for family, make, counts in FAMILIES:
        # Padded to the widest count, so a folder listing reads in order of size.
        width = len(str(max(counts)))
        for count in counts:
            case = f"count-{family}-{count:0{width}d}"
            what, why, lines = make(count)
            text = [f"# Stress case: {what}."]
            text.append("#")
            text += [f"# {line}" for line in why]
            text.append("#")
            text.append(f"# One of three sizes ({', '.join(str(c) for c in counts)}), written by benchmarks/stress/make_counted.py:")
            text.append("# change the family there rather than this file.")
            text.append("#")
            text.append(f"#   fieldform --run benchmarks/stress/{case}/scene.ffc --exit")
            text.append("")
            text += lines
            text.append(f"saveas file=target/stress/{case}.fform")
            folder = HERE / case
            folder.mkdir()
            (folder / "scene.ffc").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
            written += 1
    print(f"wrote {written} counted cases under {HERE}")


if __name__ == "__main__":
    main()
