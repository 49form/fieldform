// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 2026 49form
//! One worked console line per common verb (the MCP server spec §5.3).
//!
//! **Each is run, not trusted.** `app_tests::every_example_runs_on_a_new_document` plays the lines
//! in order on an empty document and fails on a refusal, so an example cannot outlive a key it
//! uses. A line may need blocks made by the ones before it, so an example is a short script and
//! the last line is the one shown. **Every verb that makes a block has one**
//! (`every_verb_that_makes_a_block_has_an_example`, exhaustive over the kinds), **and so does every
//! verb that only looks or edits, but for the few in [`NO_EXAMPLE`]**, each with the reason a new
//! document cannot show it (`every_console_verb_has_an_example_or_a_reason`).

/// `(verb, lines)`: the lines are newline-separated; the last is the example proper.
pub const EXAMPLES: &[(&str, &str)] = &[
    ("sphere", "sphere radius=10 'ball'"),
    ("expression", "expression text=\"sqrt(x*x + y*y + z*z) - 10\" size=30,30,30 claim=distance 'ball'"),
    ("cube", "cube size=80,40,10 'plate'"),
    ("cylinder", "cylinder radius=4 'rod'"),
    ("cone", "cone base_radius=20 top_radius=5 'taper'"),
    ("torus", "torus major_radius=30 minor_radius=5 'ring'"),
    ("oloid", "oloid radius=20 spread=1 'roller'"),
    ("capsule", "capsule start_radius=5 end_radius=5 'pill'"),
    ("point", "point at=10,0,0"),
    ("plane", "plane origin=0,0,10"),
    ("param", "param name=wall value=3"),
    ("move", "sphere radius=10 'ball'\nmove target=ball by=40,0,0"),
    ("turn", "cube size=80,40,10 'plate'\nturn target=plate by=0,0,45"),
    ("mirror", "sphere radius=10 'ball'\nmirror target=ball"),
    ("shell", "sphere radius=20 'ball'\nshell target=ball thickness=2"),
    ("offset", "sphere radius=20 'ball'\noffset target=ball distance=2"),
    ("pattern", "sphere radius=5 'bead'\npattern target=bead kind=linear count=4 step=20,0,0"),
    ("boolean", "sphere radius=10 'a'\nsphere radius=10 'b'\nboolean in=a,b -union"),
    ("continuity", "line p0=0,0,0 p1=40,0,0 'a'\ncurve p=40,0,0;50,10,0;60,10,0;70,0,0 'b'\ncontinuity at=a.end g=1"),
    ("skewedbox", "skewedbox centre=0,0,0 edges=20,0,0;5,20,0;0,0,10 'wedge'"),
    ("coil", "coil diameter=20 turns=5 pitch=6 circle=2 'spring'"),
    ("thread", "thread designation=M8 length=20 'rod'"),
    ("hole", "cube size=40,40,20 centre=0,0,10 'block'\nhole target=block at=0,0,20 dir=0,0,-1 diameter=6 depth=12 into=drilled 'pilot'"),
    ("tpms", "tpms cell=gyroid cell_size=10 phase=sheet thickness=1 origin=0,0,0 'core'"),
    ("ramp", "plane origin=0,0,-30 'floor'\nramp input=floor in=0,60 out=0.6,2.0 'grade'"),
    ("morph", "sphere radius=10 'round'\ncube size=20,20,20 'square'\nmorph a=round b=square t=0.5 'between'"),
    ("infill", "cube size=60,60,60 'block'\ntpms cell=gyroid cell_size=10 phase=sheet thickness=1 'fill'\ninfill target=block wall=2 fill=fill 'part'"),
    ("twist", "cube size=10,10,60 'bar'\ntwist target=bar rate=2 axis=z origin=0,0,0 'wound'"),
    ("scale", "sphere radius=10 'ball'\nscale target=ball by=1,2,3 'egg'"),
    ("attract", "line p0=0,0,-50 p1=0,0,50 'axis'\ncube size=20,20,20 centre=20,0,0 'lump'\nattract target=lump toward=axis strength=0.5 falloff=20 'drawn'"),
    ("line", "line p0=0,0,0 p1=40,0,0 'edge'"),
    ("curve", "curve p=0,0,0;10,10,0;20,10,0;30,0,0 'arch'"),
    ("extrude", "line p0=0,0,0 p1=40,0,0 'a'\nline p0=40,0,0 p1=40,20,0 'b'\nline p0=40,20,0 p1=0,20,0 'c'\nline p0=0,20,0 p1=0,0,0 'd'\nextrude profile=a height=10 'slab'"),
    ("revolve", "line p0=20,0,0 p1=30,0,0 'r1'\nline p0=30,0,0 p1=30,0,10 'r2'\nline p0=30,0,10 p1=20,0,10 'r3'\nline p0=20,0,10 p1=20,0,0 'r4'\nrevolve profile=r1 axis=z origin=0,0,0 'ring'"),
    ("sweep", "line p0=-2,-2,0 p1=2,-2,0 's1'\nline p0=2,-2,0 p1=2,2,0 's2'\nline p0=2,2,0 p1=-2,2,0 's3'\nline p0=-2,2,0 p1=-2,-2,0 's4'\nline p0=0,0,0 p1=0,0,30 'up'\nsweep profile=s1 spine=up 'bar'"),
    ("loft", "line p0=-5,-5,0 p1=5,-5,0 'k1'\nline p0=5,-5,0 p1=5,5,0 'k2'\nline p0=5,5,0 p1=-5,5,0 'k3'\nline p0=-5,5,0 p1=-5,-5,0 'k4'\nline p0=-5,-5,30 p1=5,-5,30 'm1'\nline p0=5,-5,30 p1=5,5,30 'm2'\nline p0=5,5,30 p1=-5,5,30 'm3'\nline p0=-5,5,30 p1=-5,-5,30 'm4'\nloft sections=k1,m1 'skin'"),
    ("pipe", "line p0=0,0,0 p1=0,0,50 'path'\npipe curve=path radius=3 'tube'"),
    ("cage", "cage 'body'"),
    // The verbs that only look or edit, each from a fresh document.
    ("cageextrude", "cage 'shell'
cageextrude cage=shell faces=5 distance=50"),
    ("cageinset", "cage 'shell'
cageinset cage=shell faces=5 thickness=10"),
    ("paste", "sphere radius=10 'ball'
copy
paste"),
    ("pastehere", "sphere radius=10 'ball'
copy
pastehere"),
    ("selectshrink", "cage 'shell'
selectshrink"),
    ("about", "about"),
    ("addsection", "sphere radius=10 'ball'\naddsection origin=0,0,0 turn=90,0,0"),
    ("airfoil", "airfoil naca=2412 chord=180 origin=25 pitch=3 'root'"),
    ("align", "line p0=0,0,0 p1=40,0,0 'a'\ncurve p=40,0,0;50,10,0;60,10,0;70,0,0 'b'\nalign master=a end=end slave=b at=start"),
    ("axis", "axis from=0,0,0 to=0,0,50 'shaft'"),
    ("break", "line p0=0,0,0 p1=40,0,0 'a'\ncurve p=40,0,0;50,10,0;60,10,0;70,0,0 'b'\ncontinuity at=a.end g=1\nbreak curve=b"),
    ("bridgefaces", "cage 'shell'\nbridgefaces cage=shell a=4 b=5 divisions=2"),
    ("check", "cage 'shell'\ncheck"),
    ("clear", "clear"),
    ("comb", "curve p=0,0,0;10,10,0;20,10,0;30,0,0 'arch'\ncomb curve=arch"),
    ("copy", "sphere radius=10 'ball'\ncopy"),
    ("crease", "cage 'shell'\ncrease cage=shell edges=0-1,1-2,2-3,3-0"),
    ("critical", "cube size=40 'block'\ncritical node=block"),
    ("curvature", "sphere radius=10 'ball'\ncurvature body=ball measure=gaussian limit=0.2"),
    ("cut", "sphere radius=10 'ball'\ncut"),
    ("degree", "curve p=0,0,0;10,10,0;20,10,0;30,0,0 'arch'\ndegree degree=2 target=arch"),
    ("delete", "sphere radius=10 'ball'\ndelete target=ball"),
    ("deletefaces", "cage 'shell'\ndeletefaces cage=shell faces=5"),
    ("display", "display mode=overlay"),
    ("draft", "cube size=40 'block'\ndraft angle=3"),
    ("draw", "draw on=xy"),
    ("duplicate", "sphere radius=10 'ball'\nduplicate"),
    ("environment", "environment name=studio"),
    ("estimate", "cube size=60,60,60 'block'\ntpms cell=gyroid cell_size=10 phase=sheet thickness=1 'fill'\ninfill target=block wall=2 fill=fill 'part'\nestimate node=fill"),
    ("expect", "sphere radius=10 'ball'\nexpect target=ball volume=4188.79 tol=1%"),
    ("export", "sphere radius=10 'ball'\nexport file=ball.stl target=ball"),
    ("extrudeedges", "cage 'shell'\ndeletefaces cage=shell faces=5\nextrudeedges cage=shell edges=1-2 direction=z distance=10"),
    ("fillhole", "cage 'shell'\ndeletefaces cage=shell faces=5\nfillhole cage=shell edge=1-2"),
    ("find", "sphere radius=10 'ball'\nview show=graph\nfind 'ball'"),
    ("fix", "cube size=60,60,20 'block'\npoint on=block u=5 v=-3 'spot'\nfix target=spot"),
    ("frame", "sphere radius=10 'ball'\nframe"),
    ("frameall", "sphere radius=10 'ball'\nframeall"),
    ("grid", "grid on=true"),
    ("help", "help sphere"),
    ("highlights", "sphere radius=10 'ball'\nhighlights body=ball lines=8"),
    ("hide", "sphere radius=10 'ball'\nhide target=ball"),
    ("import", "import file=part.obj as=model unit=mm"),
    ("inline", "cube size=40 'block'\nvariable 'block'\ninline 'block'"),
    ("insertring", "cage 'shell'\ninsertring cage=shell edge=0-1 t=0.5"),
    ("isophotes", "sphere radius=10 'ball'\nisophotes body=ball lines=12"),
    ("lights", "sphere radius=10 'ball'\nlights"),
    ("light", "sphere radius=10 'ball'\nlight 'Lamp' at=0,0,60 reach=300 intensity=2"),
    ("shadowplane", "sphere radius=10 'ball'\nshadowplane origin=0,0,-10 axis=z darkness=0.5 falloff=4"),
    ("knife", "cage 'shell'\nknife cage=shell points=0-4@0.5,1-5@0.5,2-6@0.5,3-7@0.5,0-4@0.5"),
    ("live", "cube size=60,60,20 'block'\npoint on=block u=5 v=-3 'spot'\nfix target=spot\nlive target=spot"),
    ("lock", "sphere radius=10 'ball'\nlock target=ball"),
    ("material", "material preset=glass"),
    ("measure", "sphere radius=10 'ball'\nmeasure"),
    ("mode", "mode"),
    ("new", "sphere radius=10 'ball'\nsaveas file=ball.fform\nnew"),
    ("number", "number name=wall expr=3"),
    ("occlusion", "display quality=balanced\nocclusion"),
    ("groundshadow", "display quality=balanced\ngroundshadow"),
    ("open", "sphere radius=10 'ball'\nsaveas file=ball.fform\nopen file=ball.fform"),
    ("points", "curve p=0,0,0;10,10,0;20,10,0;30,0,0 'arch'\npoints"),
    ("realign", "line p0=0,0,0 p1=40,0,0 'a'\ncurve p=40,0,0;50,10,0;60,10,0;70,0,0 'b'\ncontinuity at=a.end g=1\nrealign curve=b"),
    ("redo", "sphere radius=10 'ball'\nundo\nredo"),
    ("refine", "cage 'shell'\nrefine cage=shell"),
    ("reflections", "display quality=balanced\nreflections"),
    ("relate", "line p0=0,0,0 p1=40,0,0 'a'\nline p0=0,10,0 p1=30,20,0 'b'\nrelate kind=parallel master=a slave=b"),
    ("relayout", "sphere radius=10 'ball'\nrelayout"),
    ("rename", "sphere radius=10 'ball'\nrename 'ball' to=marble"),
    ("notebook", "sphere radius=10 'ball'\nnotebook add=Wheels\nnotebook put=ball into=Wheels\nnotebook rename=Wheels to=Rims"),
    ("saveas", "sphere radius=10 'ball'\nsaveas file=ball.fform"),
    ("saveimage", "sphere radius=10 'ball'\nsaveimage name=hero view=iso width=800 height=600 file=hero.png"),
    ("section", "sphere radius=10 'ball'\nsection"),
    ("sectionfield", "sphere radius=10 'ball'\naddsection origin=0,0,0 turn=90,0,0\nsectionfield on=true"),
    ("selectgrow", "cage 'shell'\nselectgrow"),
    ("set", "curve p=0,0,0;10,10,0;20,10,0;30,0,0 'arch'\nset arch.p1=10,12,0"),
    ("setpositions", "cage 'shell'\nsetpositions cage=shell vertices=0 to=-60,-60,-60"),
    ("show", "sphere radius=10 'ball'\nhide target=ball\nshow target=ball"),
    ("showall", "sphere radius=10 'ball'\nhide target=ball\nshowall"),
    ("sketch", "plane origin=0,0,10 'deck'\nsketch target=deck"),
    ("snap", "sphere radius=10 'ball'\nsnap file=ball.png view=iso"),
    ("split", "cube size=40 'block'\nplane origin=0,0,0 'cut'\nsplit body=block by=cut"),
    ("tessellate", "sphere radius=10 'ball'\ntessellate target=ball"),
    ("thickness", "cube size=40 'block'\nshell target=block thickness=2 'box'\nthickness min=1"),
    ("uncrease", "cage 'shell'\ncrease cage=shell edges=0-1\nuncrease cage=shell edges=0-1"),
    ("undo", "sphere radius=10 'ball'\nundo"),
    ("ungroup", "line p0=0,0,0 p1=40,0,0 'a'\nline p0=40,0,0 p1=40,20,0 'b'\nline p0=40,20,0 p1=0,20,0 'c'\nline p0=0,20,0 p1=0,0,0 'd'\nungroup"),
    ("unlock", "sphere radius=10 'ball'\nlock target=ball\nunlock target=ball"),
    ("variable", "cube size=40 'block'\nvariable 'block'"),
    ("verify", "sphere radius=10 'ball'\nverify"),
    ("view", "view show=graph"),
    ("dissolveedges", "cage 'shell'\ninsertring cage=shell edge=0-1 t=0.5\ndissolveedges cage=shell edges=8-9,9-10,10-11,11-8"),
    ("join", "line p0=0,0,0 p1=40,0,0 'a'\nline p0=40,0,0 p1=40,20,0 'b'\nline p0=40,20,0 p1=0,20,0 'c'\nline p0=0,20,0 p1=0,0,0 'd'\njoin"),
    ("perf", "perf on=true"),
    ("toolpanel", "toolpanel"),
    ("palette", "palette"),
    ("keys", "keys"),
    ("viewcube", "viewcube"),
    ("fullwindow", "fullwindow"),
    ("degrees", "curve p=0,0,0;10,10,0;20,10,0;30,0,0 'arch'\ndegrees"),
    ("save", "sphere radius=10 'ball'\nsaveas file=ball.fform\nsave"),
    // Bundled with every build, so a new document can always insert it (backlog item 168).
    ("extension", "extension name=\"Algebraic surfaces/Superellipsoid\" 'egg'"),
    ("extensions", "extensions"),
    ("saveextension", "expression text=\"sqrt(x*x + y*y + z*z) - 10\" size=30,30,30 claim=distance 'ball'\nsaveextension name=\"Written ball\" group=\"Examples\" -replace"),
];

/// `(verb, why)`: the verbs with no example, each with the reason a new document cannot show one.
/// With [`EXAMPLES`] it covers every console verb (`every_console_verb_has_an_example_or_a_reason`),
/// so a verb added with neither fails.
pub const NO_EXAMPLE: &[(&str, &str)] = &[
    ("allowagent", "it opens the agent's endpoint, which is the person's to open, not a line's to show"),
    ("bridge", "it joins two open boundaries, and a new document has no cage with any"),
    ("exit", "it ends the session"),
    ("selectloop", "it runs a loop from an edge a click selected, and a line selects none"),
    ("selectring", "it runs a ring from an edge a click selected, and a line selects none"),
    ("repeat", "it repeats the last command a person ran from a menu, and a line has none to repeat"),
    ("run", "it runs a script file, which an example would have to bring with it"),
    ("saveagain", "it saves again the picture a Save Image block last made, which a new document has not"),
    ("surfaceplane", "a click places it; a line makes a plane on a body with `plane on=`"),
    ("surfacepoint", "a click places it; a line makes a point on a body with `point on=`"),
    ("weld", "it joins two open boundaries, and a new document has no cage with any"),
];

/// Why `verb` has no worked example, where it is one of [`NO_EXAMPLE`].
pub fn no_example_reason(verb: &str) -> Option<&'static str> {
    NO_EXAMPLE.iter().find(|(v, _)| *v == verb).map(|(_, why)| *why)
}

pub fn example_of(verb: &str) -> Option<&'static str> {
    EXAMPLES.iter().find(|(v, _)| *v == verb).and_then(|(_, lines)| lines.lines().last())
}
