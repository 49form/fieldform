"""Run the stress suite: build every case in the application, cost it on the CPU and the GPU,
write one table, and hold it to a baseline.

    python benchmarks/stress/run.py                    # everything, compared with the baseline
    python benchmarks/stress/run.py --only "count-*"   # the cases whose names match
    python benchmarks/stress/run.py --write-baseline   # and keep this run as the baseline

Run from the repository root, on a machine doing nothing else. What it does, in order:

1. Builds the three programs it runs, in release (`--no-build` to use what is there).
2. Runs every `benchmarks/stress/<case>/scene.ffc` in the application, which saves
   `target/stress/<case>.fform`: every one in one launch, with `--only` too, since a case's
   build time depends on where in a launch it is built. The application's settings and
   temporary files are pointed at a scratch folder for the run, so nothing of yours is read or
   written. Its console log gives the first three columns: how long the script took to build
   the part, the longest single stall while it did, and any line it refused.
3. Runs `fieldform-io`'s `stress_cost` over the documents: the kernel's compile, one reading of
   the field, and a tessellation stage by stage, with a fingerprint of the readings and of the
   mesh.
4. Runs `fieldform-gpu`'s `document_cost` on each: the shader's size and how long it takes to
   generate, to compile and to draw.
5. Writes `target/stress/results.json` and `target/stress/results.md`, prints the table, the
   counted families' growth, and what moved against `benchmarks/stress/baseline.json`.

It exits 1 if a case did not build, or with `--strict` if anything is slower than the baseline
or answers differently. See the README beside this file for how to read the columns.
"""
import argparse
import datetime
import fnmatch
import json
import math
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "target" / "stress"
BASELINE = HERE / "baseline.json"
EXE = ".exe" if os.name == "nt" else ""

# What is held to the baseline: the column, what it is called, and the least difference worth a
# word, in the column's own unit. A column is flagged when it is both half as much again as the
# baseline and further from it than this, so a 2 ms compile that takes 4 is not a finding.
HELD = [
    ("build_ms", "building it in the application", 250.0),
    ("stall_ms", "the longest stall while building", 250.0),
    ("compile_ms", "the kernel's compile", 20.0),
    ("recompile_ms", "a compile with its leaves kept", 10.0),
    ("reading_ns", "one reading of the field", 100.0),
    ("near_ns", "one reading near the surface", 100.0),
    ("tessellate_ms", "a Coarse tessellation", 150.0),
    ("generate_ms", "generating the shader", 30.0),
    ("pipelines_ms", "compiling the shader's pipelines", 300.0),
    ("draft_720_ms", "a draft frame", 2.0),
    ("still_ms", "a still frame", 5.0),
]
SLOWER, FASTER = 1.5, 1 / 1.5
FLOOR = {key: floor for key, _, floor in HELD}


def run(command, **kwargs):
    return subprocess.run([str(c) for c in command], cwd=ROOT, **kwargs)


def build():
    for package, target in [
        ("fieldform-app", []),
        ("fieldform-io", ["--example", "stress_cost"]),
        ("fieldform-gpu", ["--example", "document_cost"]),
    ]:
        done = run(["cargo", "build", "--release", "-p", package, *target])
        if done.returncode != 0:
            sys.exit(f"`cargo build --release -p {package}` failed")


def cases(only):
    found = sorted(p.parent.name for p in HERE.glob("*/scene.ffc"))
    if only:
        found = [c for c in found if any(fnmatch.fnmatch(c, pattern) for pattern in only)]
    if not found:
        sys.exit("no case matches")
    return found


def author(names, app=None):
    """Runs the folder's scripts in the application; returns what its console log says of each."""
    app = pathlib.Path(app) if app else ROOT / "target" / "release" / f"fieldform{EXE}"
    OUT.mkdir(parents=True, exist_ok=True)
    for name in cases(None):
        (OUT / f"{name}.fform").unlink(missing_ok=True)
    rows, adapter = {}, None
    with tempfile.TemporaryDirectory(prefix="fieldform-stress-") as scratch:
        # The application keeps its settings under APPDATA where that is set and XDG_CONFIG_HOME
        # otherwise, and writes its console log to the temporary directory: all three are
        # pointed at the scratch folder, as `tools/extensions/make-all.sh` does.
        env = dict(os.environ)
        env.pop("APPDATA", None)
        env["XDG_CONFIG_HOME"] = str(pathlib.Path(scratch) / "config")
        for key in ("TMPDIR", "TEMP", "TMP"):
            env[key] = scratch
        log = pathlib.Path(scratch) / "fieldform-console.log"
        # **One launch for the whole folder, also when only some cases were asked for.** It was
        # a launch a case then, and a case built at the start of a launch is not the case built
        # in the folder's run: `count-holes-16` took 1.0 s in the folder, 1.2 to 1.5 s in a
        # folder of one to four cases and 1.5 to 1.8 s alone, the same program on an idle
        # machine. Against a baseline taken from the folder's run, `--only` then called nine
        # build times slower that were not. So every case is built, where the baseline's run
        # built it, and the rows not asked for are left out afterwards.
        run([app, "--run", HERE, "--keep-going", "--exit"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if log.exists():
            text = log.read_text(encoding="utf-8", errors="replace")
            read_console(text, rows)
            drawing = re.search(r"Drawing on (.*)$", text, re.MULTILINE)
            adapter = drawing.group(1).strip() if drawing else None
    for name in names:
        row = rows.setdefault(name, {})
        if not (OUT / f"{name}.fform").exists():
            row.setdefault("refused", []).append("the script saved no document")
    return rows, adapter


LINE = re.compile(r"^\[\s*([0-9.]+)s\]\s(!!|  )\s(.*)$")


def read_console(text, rows):
    """Each case's build time, longest stall and refused lines, from the console's own log."""
    name, last, started, typed = None, None, 0.0, ""
    for raw in text.splitlines():
        found = LINE.match(raw)
        if not found:
            continue
        at, refused, said = float(found.group(1)), found.group(2) == "!!", found.group(3)
        running = re.match(r"Running (\S+): (\d+) lines", said)
        if running:
            # A case is named by its folder, whether the folder or its one script was run.
            name = last = running.group(1).removesuffix(".ffc")
            started = at
            rows[name] = {"lines": int(running.group(2)), "refused": [], "stall_ms": 0.0}
            continue
        # The application says how long a slow frame took once the frame is over, which for a
        # script's last frame is after the script's own closing line: so a stall belongs to the
        # case last started, finished or not.
        stall = re.match(r"That frame took (\d+) ms", said)
        if stall and last:
            rows[last]["stall_ms"] = max(rows[last]["stall_ms"], float(stall.group(1)))
            continue
        if name is None:
            continue
        row = rows[name]
        if said.startswith("> "):
            typed = said[2:]
        elif refused:
            row["refused"].append(f"{typed[:60]}: {said[:140]}")
        if re.match(rf"{re.escape(name)}(\.ffc)?: ran \d+ lines", said):
            row["build_ms"] = round((at - started) * 1e3, 1)
            name = None


def cost_cpu(names, detail):
    """`stress_cost` over the documents: a row of numbers a document."""
    tool = ROOT / "target" / "release" / "examples" / f"stress_cost{EXE}"
    out = OUT / "cpu.jsonl"
    files = [OUT / f"{name}.fform" for name in names if (OUT / f"{name}.fform").exists()]
    if not files:
        return {}
    run([tool, "--detail", detail, "--json", out, *files])
    rows = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row.pop("name")] = row
    return rows


def cost_gpu(names, timeout):
    """`document_cost` on each document: the one line it prints for a program to read."""
    tool = ROOT / "target" / "release" / "examples" / f"document_cost{EXE}"
    rows = {}
    for i, name in enumerate(names):
        file = OUT / f"{name}.fform"
        if not file.exists():
            continue
        print(f"  gpu {i + 1}/{len(names)} {name}", flush=True)
        try:
            done = run([tool, file], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            rows[name] = {"gpu_note": f"no answer in {timeout} s"}
            continue
        found = [line[5:] for line in done.stdout.splitlines() if line.startswith("row: ")]
        if found:
            # One line a part; a stress document has one part.
            row = json.loads(found[0].replace("NaN", "null"))
            row.pop("part", None)
            rows[name] = row
        else:
            said = (done.stderr.strip().splitlines() or ["no row"])[-1]
            rows[name] = {"gpu_note": said[:160]}
    return rows


def shown(value, digits=0):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:,.{digits}f}"


COLUMNS = [
    # key, heading, unit, digits
    ("nodes", "nodes", "", 0),
    ("build_ms", "build", "ms", 0),
    ("stall_ms", "stall", "ms", 0),
    ("compile_ms", "compile", "ms", 1),
    ("recompile_ms", "again", "ms", 1),
    ("reading_ns", "reading", "ns", 0),
    ("near_ns", "near", "ns", 0),
    ("tree_ms", "tree", "ms", 0),
    ("relax_ms", "relax", "ms", 0),
    ("flip_ms", "flip", "ms", 0),
    ("tessellate_ms", "tessellate", "ms", 0),
    ("triangles", "triangles", "", 0),
    ("generate_ms", "generate", "ms", 0),
    ("pipelines_ms", "pipelines", "ms", 0),
    ("draft_720_ms", "draft", "ms", 1),
    ("still_ms", "still", "ms", 1),
]


def table(rows):
    lines = ["| case | " + " | ".join(f"{h}{' ' + u if u else ''}" for _, h, u, _ in COLUMNS) + " | note |"]
    lines.append("|---|" + "---:|" * len(COLUMNS) + "---|")
    for name, row in rows.items():
        notes = [n for n in (row.get("note"), row.get("gpu_note")) if n]
        notes += [f"refused: {r}" for r in row.get("refused", [])]
        cells = " | ".join(shown(row.get(key), digits) for key, _, _, digits in COLUMNS)
        lines.append(f"| {name} | {cells} | {'; '.join(notes)} |")
    return "\n".join(lines)


GROWTH = ["build_ms", "compile_ms", "reading_ns", "tessellate_ms", "generate_ms", "pipelines_ms", "still_ms"]


def growth(rows):
    """For each counted family, how each cost grows from its smallest size to its largest."""
    families = {}
    for name in rows:
        found = re.match(r"count-(.+)-(\d+)$", name)
        if found:
            families.setdefault(found.group(1), []).append((int(found.group(2)), name))
    if not families:
        return ""
    lines = [
        "| family | sizes | " + " | ".join(key.rsplit("_", 1)[0] for key in GROWTH) + " |",
        "|---|---|" + "---:|" * len(GROWTH),
    ]
    for family, members in sorted(families.items()):
        members.sort()
        if len(members) < 2:
            continue
        (small, first), (large, last) = members[0], members[-1]
        cells = []
        for key in GROWTH:
            a, b = rows[first].get(key), rows[last].get(key)
            # Nothing to say where the cost is missing, or is under the column's noise at both
            # ends: 30 ms against 160 ms of building is the run, not the part.
            if not a or not b or a <= 0 or b <= 0 or max(a, b) < 2 * FLOOR.get(key, 0.0):
                cells.append("-")
                continue
            # The power the cost grows by: nought is flat, one is in step with the size.
            power = math.log(b / a) / math.log(large / small)
            cells.append(f"x{b / a:,.1f} (n^{power:.1f})")
        lines.append(f"| {family} | {', '.join(str(s) for s, _ in members)} | " + " | ".join(cells) + " |")
    # Only the heading: no family was run at two sizes.
    return "\n".join(lines) if len(lines) > 2 else ""


def against(rows, baseline):
    """What is slower, what is faster and what answers differently than the baseline's rows."""
    slower, faster, moved, new = [], [], [], []
    for name, row in rows.items():
        before = baseline.get(name)
        if before is None:
            new.append(name)
            continue
        for key, what, floor in HELD:
            now, was = row.get(key), before.get(key)
            if not now or not was:
                continue
            if abs(now - was) < floor:
                continue
            line = f"{name}: {what} {shown(was, 1)} -> {shown(now, 1)} {key.rsplit('_', 1)[1]} (x{now / was:.2f})"
            if now / was >= SLOWER:
                slower.append(line)
            elif now / was <= FASTER:
                faster.append(line)
        for key, what in [("values", "the field's readings"), ("mesh", "the tessellation")]:
            if row.get(key) and before.get(key) and row[key] != before[key]:
                moved.append(f"{name}: {what} are not the baseline's")
    return slower, faster, moved, new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", help="a case name or pattern; may be given more than once")
    parser.add_argument("--detail", default="coarse", choices=["coarse", "normal", "full", "none"], help="the Tessellate preset timed")
    parser.add_argument("--no-build", action="store_true", help="use the programs already in target/release")
    parser.add_argument("--no-cpu", action="store_true", help="leave the kernel's columns out: only build the cases in the application")
    parser.add_argument("--no-gpu", action="store_true", help="leave the shader and frame columns out")
    parser.add_argument("--app", help="another build of the application to run the cases in, such as a release you have installed")
    parser.add_argument("--gpu-timeout", type=int, default=600, help="seconds one document's GPU run may take")
    parser.add_argument("--write-baseline", action="store_true", help="keep this run as benchmarks/stress/baseline.json")
    parser.add_argument("--strict", action="store_true", help="exit 1 if anything is slower than the baseline or answers differently")
    args = parser.parse_args()

    if not args.no_build:
        build()
    names = cases(args.only)
    whole = len(cases(None))
    if len(names) < whole:
        print(f"{len(names)} of {whole} cases: the application builds all {whole}, as the baseline's run did", flush=True)
    else:
        print(f"{len(names)} cases: building them in the application", flush=True)
    rows = {name: {} for name in names}
    authored, adapter = author(names, app=args.app)
    for name, row in authored.items():
        if name in rows:
            rows[name].update(row)
    if not args.no_cpu:
        print("costing them on the CPU", flush=True)
        for name, row in cost_cpu(names, args.detail).items():
            rows[name].update(row)
    if not args.no_gpu:
        print("costing them on the GPU", flush=True)
        for name, row in cost_gpu(names, args.gpu_timeout).items():
            rows[name].update(row)

    machine = {
        "when": datetime.datetime.now().isoformat(timespec="seconds"),
        "system": f"{platform.system()} {platform.release()}",
        "processor": platform.processor(),
        "threads": os.cpu_count(),
        "adapter": adapter,
        "detail": args.detail,
    }
    (OUT / "results.json").write_text(json.dumps({"machine": machine, "rows": rows}, indent=1), encoding="utf-8")
    report = [f"# Stress suite, {machine['when']}", "", table(rows)]
    grown = growth(rows)
    if grown:
        report += ["", "## How the counted cases grow, smallest to largest", "", grown]

    failed = [f"{name}: {'; '.join(row['refused'])}" for name, row in rows.items() if row.get("refused")]
    if failed:
        report += ["", "## Did not build", ""] + [f"- {line}" for line in failed]

    slower = moved = []
    if BASELINE.exists() and not args.write_baseline:
        kept = json.loads(BASELINE.read_text(encoding="utf-8"))
        slower, faster, moved, new = against(rows, kept["rows"])
        report += ["", f"## Against the baseline of {kept['machine'].get('when', '?')}", ""]
        for title, lines in [("Slower", slower), ("Faster", faster), ("Answers differently", moved), ("Not in the baseline", new)]:
            report += [f"**{title}**: {len(lines)}"] + [f"- {line}" for line in lines] + [""]
    elif not args.write_baseline:
        report += ["", "No baseline is kept yet: `--write-baseline` keeps this run as one."]

    text = "\n".join(report) + "\n"
    report_file = (OUT / "results").with_suffix(".md")
    report_file.write_text(text, encoding="utf-8")
    print()
    print(text)
    print(f"wrote {report_file} and {OUT / 'results.json'}")
    if args.write_baseline:
        shutil.copyfile(OUT / "results.json", BASELINE)
        print(f"kept as {BASELINE}")
    if failed or (args.strict and (slower or moved)):
        sys.exit(1)


if __name__ == "__main__":
    main()
