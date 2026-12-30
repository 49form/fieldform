// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
// Sphere tracing, appended after the generated `field()` so it can call it.
//
// WGSL requires a function to be declared before it is used, which is why this is a separate
// piece concatenated last rather than part of the prelude. The `Camera` struct and the ray
// through a pixel come from `camera.wgsl`, which the lighting pass shares.

@group(0) @binding(4) var<uniform> camera: Camera;

// One entry per pixel: xyz is the surface normal, w is the distance along the ray, negative
// where the ray hit nothing. Normal and depth rather than a colour, so shading, silhouette
// detection and picking can all be done afterwards from the same render.
@group(0) @binding(5) var<storage, read_write> output: array<vec4<f32>>;

// Which body the surface at each pixel belongs to, or 0xffffffff where the ray hit nothing.
//
// Written from `owner`, which the union fold in `field` sets as a by-product of finding the
// nearest body. A separate buffer rather than a fifth channel on `output`: the normal is three
// floats and the depth is one, and packing an index into either would be a second meaning for
// bits that already have one.
@group(0) @binding(6) var<storage, read_write> owners: array<u32>;

// How open the surface is and how much of the key light reaches it, per pixel, as two half
// floats: x is the ambient occlusion (1 = nothing nearby), y the shadow (1 = fully lit). Both
// are 1 where the frame did not ask for them.
//
// Measured here rather than in the lighting pass because both are marches through the field,
// and the field exists in this shader alone: it is generated from the graph, and the lighting
// pass is a fixed program that reads what the march wrote.
@group(0) @binding(8) var<storage, read_write> extras: array<u32>;

// The still's reflected march (backlog item 54): per pixel, the reflected hit's normal in xyz
// and in w its distance along the reflected ray, or a negative word where there is nothing to
// shade -- -1 a miss, -2 a ray whose budget ran out, -3 a pixel no reflected ray left. Written
// by `reflect_march` and read by the lighting pass, which rebuilds the ray it was found on
// through `reflected_direction` in `camera.wgsl`. Sized with the frame only while a still
// traces reflections; sixteen bytes otherwise, bound and never touched.
@group(0) @binding(12) var<storage, read_write> reflections: array<vec4<f32>>;

// **The skip grid** (the performance plan §5 V5). A cube of `n³` cells about the scene,
// each holding a distance no point of that cell is nearer the surface than -- or nothing, where
// the cell might hold surface. The march asks the grid before it asks the field, and where the
// cell is known to be empty it crosses it without a reading.
//
// Why it is sound, since a wrong skip is a hole in the model. The field never overestimates the
// distance to the surface, which is the contract every source here holds to; and distance
// itself changes by at most a millimetre a millimetre. So with `c` the cell's centre and `h`
// its half diagonal, every point `p` of the cell has
//
//     distance(p) >= distance(c) - |p - c| >= field(c) - h.
//
// Nothing is assumed about the field's own rate of change, only that it reads short. A cell
// whose `field(c) - h` is positive holds no surface, so a ray may leave it by its far wall; and
// from anywhere inside it a step of that length is safe as well, so the march takes whichever
// is longer. A section plane only ever removes material from what the field describes, so a
// region empty of the field's surface is empty of the scene's.
//
// Layout, in words: `[0..3)` the cube's low corner, `[3]` cells a side, `[4]` a cell's edge,
// `[5]` whether the grid describes the field as it stands -- nought while it is stale or was
// never built -- `[6]` whether the masks are to be used; then `n³` cells of clearance from
// `[8]`, after them `n³` cells of copy mask and after those `n³` of operand mask (V6:
// `COPY_MASK` and `OperandMasks` in codegen.rs). Words rather
// than floats because the masks are bits; every float in here is read through `skip_f`. Built
// by `skip_build` below, from this same `field`.
@group(1) @binding(1) var<storage, read> skip_grid: array<u32>;

// The same buffer, as the pass that fills it sees it. Two names because one module cannot
// declare one binding with two accesses; the march's pipeline never binds this one.
@group(1) @binding(2) var<storage, read_write> skip_out: array<u32>;

fn skip_f(i: u32) -> f32 {
    return bitcast<f32>(skip_grid[i]);
}


// **The per-tile body cull** (the tile mask design note §1.5, step 11). One bit per body per
// tile, set where that body's padded extent lies wholly outside the tile's frustum -- so the fold
// in `field` can skip it for every pixel and every step of that tile at once, where the box guard
// can only skip it at a point.
//
// **A set bit rules a body out, and nothing else does.** Every way this can go wrong -- a tile
// out of range, a mask from a different frame, a program that does not cull -- leaves the bit
// clear and the body evaluated, which is the slow answer and never the wrong one.
//
// `CULL_BODIES`, `CULL_BASE` and `MASK_WORDS` are generated in `codegen.rs`, which is how one
// fixed copy of this serves every program. `CULL_BODIES` is nought where a program does not cull,
// and every branch below is behind a test on it -- a constant, so the driver removes the whole of
// this from such a program rather than testing it per pixel.
//
// **The mask rides in the skip grid's buffer rather than in one of its own, and that is a device
// limit talking, not tidiness.** `max_storage_buffers_per_shader_stage` on this laptop's card is
// twelve and the march bound exactly twelve; a thirteenth refused the pipeline outright, with the
// whole viewport gone rather than one feature missing. Asking for thirteen was the other way, and
// it moves the device the application needs -- on a card that offers only twelve, nothing would
// draw at all. So the mask is a fourth region of a buffer that already holds a header and three
// planes of cells, read through `skip_grid` and written through `skip_out`, which is the pair of
// names that already existed for precisely this.
//
// Based at the *maximum* grid's end, not the current grid's: the offset must not move when the
// resolution does, or a mask written at one resolution would be read at another's addresses.
const TILE_MASK_BASE: u32 = 786440u;

// A tile is a workgroup of the primary march, which is 8 by 8 pixels. Not a number to tune
// independently: the mask is loaded once per invocation and the saving is shared across the
// threads that load the same word, which is exactly a workgroup.
const TILE: u32 = 8u;

// `CULL_CAP / 32` in codegen.rs -- the stride the buffer is sized for, where `MASK_WORDS` is the
// stride this program uses. The buffer is allocated for the cap so that a program with more
// bodies than the last one needs no reallocation; a program with fewer simply leaves the tail of
// each tile's run unread.
const MASK_WORDS_MAX: u32 = 8u;

// How many tiles the mask holds, which is `TILE_MASK_TILES` in render.rs -- 512 by 288 tiles of
// eight pixels, so a frame up to 4096 by 2304. A frame with more tiles than this does not cull:
// `load_tile_mask` leaves the mask dead rather than reading past the end, because **an
// out-of-range read is not zero** -- wgpu clamps the index to the last element on Metal and on
// Vulkan without robust-buffer-access 2, so a read past the end returns *some other tile's* bits,
// which would rule out a body that is on screen.
const CULL_TILES: u32 = 147456u;

fn tiles_across() -> u32 {
    return (camera.frame.x + TILE - 1u) / TILE;
}

fn tiles_down() -> u32 {
    return (camera.frame.y + TILE - 1u) / TILE;
}

// Loads this pixel's tile mask, or leaves the cull switched off for this invocation.
//
// **Called by the entry point, not by `field_here`** (review point 10): the hit's owner and its
// normal are read by `field` and `field_normal` directly inside `trace_primary`, not through
// `field_here`, so a flag set there would have left those two reading a different set of bodies
// from the march that found the hit.
fn load_tile_mask(pixel: vec2<u32>) {
    tile_live = false;
    if CULL_BODIES == 0u {
        return;
    }
    // **"Is this mask for this frame" is a uniform word, not an accident of the buffer**
    // (review point 4). The buffer outlives frames, so a submission that did not record the cull
    // -- a warm-up, a readback, a frame drawn while a new shader compiles -- would otherwise read
    // whatever the last one left, for a different camera and possibly a different width.
    if camera.band.z == 0u {
        return;
    }
    let tiles_x = tiles_across();
    let tx = pixel.x / TILE;
    let ty = pixel.y / TILE;
    if tx >= tiles_x || ty >= tiles_down() {
        return;
    }
    let tile = ty * tiles_x + tx;
    if tile >= CULL_TILES {
        return;
    }
    // **An empty mask is no mask**, and saying so is worth the branch. A live mask costs this ray
    // its over-relaxation -- the fold answers the distance to the *kept* bodies, and only a plain
    // step of that is guaranteed not to cross one -- so a tile that rules nothing out would give
    // that up for no saving at all.
    //
    // **A threshold on how much it rules out was tried and does not discriminate**: at 20 percent
    // and at 40 the table is the same to a tenth of a millisecond, because a tile either rules out
    // a great many bodies or none. What separates the scene the cull wins on from the one it loses
    // on is not the fraction culled but how far the rays travel -- fifty spread shells gain 2.2x,
    // fifty touching bodies lose 15 percent, and both cull most of their bodies in most tiles. A
    // rule that told those apart would be fitted to two scenes, so there is none.
    var ruled = 0u;
    for (var w = 0u; w < MASK_WORDS; w = w + 1u) {
        let word = skip_grid[TILE_MASK_BASE + tile * MASK_WORDS + w];
        tile_mask[w] = word;
        ruled = ruled | word;
    }
    tile_live = ruled != 0u;
}

// How far a tile is grown, in pixels, before its frustum is built.
//
// **For the jitter, and for nothing else.** A still frame offsets every ray by up to a pixel
// (`Camera.jitter`), so a ray belonging to a tile can leave the tile's own square. The gap
// between a body's box and the surface the march actually finds is covered in world space by
// `CULL_PAD_FRACTION` in codegen.rs, which is a different quantity and not interchangeable with
// this one -- a screen pad shrinks with distance and a world pad does not.
const CULL_PIXEL_PAD: f32 = 1.0;

// One invocation per tile of this band's tile rows: builds the tile's frustum and writes a bit
// per body that lies wholly outside it.
//
// **The band's tile rows, not the band's rows.** Each band is its own submission and records its
// own cull, so the work is proportional to the band; and a band starts on a tile row
// (`every_still_band_after_the_first_starts_on_a_tile_row`), so a tile is never half in one band
// and half in another with only one of them having written it. A tile straddling a band's *end*
// is written whole by that band and written again, identically, by the next -- the frustum of a
// tile does not depend on which band asked.
@compute @workgroup_size(64)
fn tile_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    if CULL_BODIES == 0u {
        return;
    }
    let tiles_x = tiles_across();
    let first_row = camera.band.x / TILE;
    let last_row = min((camera.band.x + camera.band.y + TILE - 1u) / TILE, tiles_down());
    if first_row >= last_row {
        return;
    }
    if gid.x >= (last_row - first_row) * tiles_x {
        return;
    }
    let tile = (first_row + gid.x / tiles_x) * tiles_x + gid.x % tiles_x;
    // Past capacity the cull returns rather than wrapping, and `load_tile_mask` refuses the same
    // tiles, so the frame draws unculled.
    if tile >= CULL_TILES {
        return;
    }

    // The tile's square in the image's [-1, 1] frame, a pixel wider on every side. `v` runs
    // opposite to the row, so `v0` is the *top* edge and is the larger of the two.
    let tx = f32(tile % tiles_x);
    let ty = f32(tile / tiles_x);
    let t = f32(TILE);
    // Through `image_uv`, as the rays are, so a frame that is a tile of a larger picture culls
    // against the corners its rays actually go through.
    let top_left = image_uv(camera, tx * t - CULL_PIXEL_PAD, ty * t - CULL_PIXEL_PAD);
    let bottom_right = image_uv(camera, (tx + 1.0) * t + CULL_PIXEL_PAD, (ty + 1.0) * t + CULL_PIXEL_PAD);
    let u0 = top_left.x;
    let u1 = bottom_right.x;
    let v0 = top_left.y;
    let v1 = bottom_right.y;

    var corner: array<Ray, 4>;
    corner[0] = ray_at(camera, u0, v0);
    corner[1] = ray_at(camera, u1, v0);
    corner[2] = ray_at(camera, u1, v1);
    corner[3] = ray_at(camera, u0, v1);
    let middle = ray_at(camera, (u0 + u1) * 0.5, (v0 + v1) * 0.5);

    // Five inward planes as (normal, point): the four sides, and one at the eye facing along the
    // tile's own axis. **The near plane is what stops a box behind the camera being accepted**;
    // there is deliberately no far plane, since a box beyond `camera.lens.z` is not drawn but is
    // also not wrong to keep, and testing it would be one more plane for nothing.
    var normal: array<vec3<f32>, 5>;
    var through: array<vec3<f32>, 5>;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let a = corner[k];
        let b = corner[(k + 1u) % 4u];
        // The plane containing both rays. Under perspective they share their origin and the two
        // directions span it; under orthographic they share their direction and the offset
        // between their origins is the second vector. One expression for both, which is also why
        // `ray_at` is shared with the march rather than copied.
        //
        // **The origins are subtracted first, and the order is the whole point.** Written as
        // `b.origin + b.dir - a.origin`, perspective adds a unit vector to the eye's coordinates
        // -- hundreds of millimetres, with an `f32` ulp of 3e-5 -- and subtracts them again, so
        // the direction comes back rounded at the eye's scale rather than its own. Two corner
        // rays of one tile are a hundredth of a radian apart, and a cross product of
        // near-parallel vectors divides that rounding by the angle: `cpu_march_gate` found the
        // planes 0.15 mm off at an 800 mm scene, which `cull_plane_precision.rs` puts at the pad
        // ten times further out. Subtracting the origins first gives exactly nought under
        // perspective and the small offset between two parallel rays under orthographic, and
        // either adds to the direction without loss.
        var n = cross(a.dir, (b.origin - a.origin) + b.dir);
        // **Oriented by the *opposite* corner, never by the tile's middle.** The first version
        // used the middle and lost a body in the middle of a tile: a tile is eight pixels, so its
        // centre ray lies very nearly *in* each of its own side planes, and `dot(n, middle)` came
        // out at the noise floor -- the sign was arithmetic dust, so some planes pointed outward
        // and culled what they should have kept. The opposite corner is a proper triple product,
        // as far off each plane as the tile is wide.
        let away = corner[(k + 2u) % 4u];
        if dot(n, (away.origin - a.origin) + away.dir) < 0.0 {
            n = -n;
        }
        normal[k] = n;
        through[k] = a.origin;
    }
    normal[4] = middle.dir;
    through[4] = middle.origin;

    var words: array<u32, MASK_WORDS_MAX>;
    for (var w = 0u; w < MASK_WORDS_MAX; w = w + 1u) {
        words[w] = 0u;
    }
    for (var b = 0u; b < CULL_BODIES; b = b + 1u) {
        let s = CULL_BASE + b * 6u;
        let lo = vec3<f32>(params[s], params[s + 1u], params[s + 2u]);
        let hi = vec3<f32>(params[s + 3u], params[s + 4u], params[s + 5u]);
        // **An empty body is an inverted box, and it is rejected before any plane test**
        // (review point 7). Four side planes and no far plane accept a far box straight down the
        // view, so an empty body written as a box a long way off would be kept by the tiles
        // looking at it.
        var out = lo.x > hi.x || lo.y > hi.y || lo.z > hi.z;
        for (var k = 0u; k < 5u && !out; k = k + 1u) {
            // The box's own corner furthest along the plane's normal. If even that one is on the
            // outside, every point of the box is, and the body cannot be in this tile. The
            // converse does not hold -- a box can fail no single plane and still miss the
            // frustum -- which is why this rules bodies out and never in.
            let far = select(lo, hi, normal[k] > vec3<f32>(0.0));
            out = dot(normal[k], far - through[k]) < 0.0;
        }
        if out {
            words[b / 32u] = words[b / 32u] | (1u << (b % 32u));
        }
    }
    for (var w = 0u; w < MASK_WORDS; w = w + 1u) {
        skip_out[TILE_MASK_BASE + tile * MASK_WORDS + w] = words[w];
    }
}

const SKIP_HEADER: u32 = 8u;
// The most cells a side the grid may have; `SKIP_GRID_MAX` in render.rs.
const SKIP_HOPS: u32 = 96u;

@compute @workgroup_size(4, 4, 4)
fn skip_build(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u32(bitcast<f32>(skip_out[3]));
    if gid.x >= n || gid.y >= n || gid.z >= n {
        return;
    }
    let cell = bitcast<f32>(skip_out[4]);
    let lo = vec3<f32>(
        bitcast<f32>(skip_out[0]),
        bitcast<f32>(skip_out[1]),
        bitcast<f32>(skip_out[2]),
    );
    let centre = lo + (vec3<f32>(gid) + vec3<f32>(0.5)) * cell;
    // Half the cell's diagonal, and a little more for the arithmetic: a bound that is a hair
    // short costs nothing, and one a hair long is the failure this must not have.
    let half = cell * 0.8660254 * 1.001 + 1e-5;
    // One reading answers both questions: how clear the cell is, and -- from the pattern, which
    // is listening for `mask_mode` -- which of its copies the cell keeps.
    mask_mode = 1u;
    mask_slack = 2.0 * half;
    mask_kept = 0u;
    mask_seen = false;
    ops_kept = 0u;
    ops_seen = 0u;
    let value = field(centre);
    mask_mode = 0u;
    let at = (gid.z * n + gid.y) * n + gid.x;
    skip_out[SKIP_HEADER + at] = bitcast<u32>(value - half);
    // The copies to pass over: those it did not keep, if it was asked at all.
    skip_out[SKIP_HEADER + n * n * n + at] = select(0u, ~mask_kept, mask_seen);
    // And the operands, each on its own account: one that was never reached -- it sits under a
    // body the box guard passed over at the centre -- has ruled nothing out.
    skip_out[SKIP_HEADER + 2u * n * n * n + at] = ~ops_kept & ops_seen;
}

// `field`, told which copies of a pattern the cell `p` is in has ruled out. Every reading the
// march takes goes through here, and none of them leaves `mask_off` set behind it: the mask
// belongs to one point, and the next caller of `field` may be asking about another.
//
// `masked` is false for the one reading that is not on the way to a surface but of the hit
// itself (`march_ray`'s landing), which is read whole.
fn field_here(p: vec3<f32>, masked: bool) -> f32 {
    mask_off = 0u;
    ops_off = 0u;
    if masked && skip_grid[5] != 0u && skip_grid[6] != 0u {
        let n = skip_f(3u);
        let g = (p - vec3<f32>(skip_f(0u), skip_f(1u), skip_f(2u))) / skip_f(4u);
        if all(g >= vec3<f32>(0.0)) && all(g < vec3<f32>(n)) {
            let at = vec3<u32>(g);
            let side = u32(n);
            let cell = (at.z * side + at.y) * side + at.x;
            mask_off = skip_grid[SKIP_HEADER + side * side * side + cell];
            ops_off = skip_grid[SKIP_HEADER + 2u * side * side * side + cell];
        }
    }
    let d = field(p);
    mask_off = 0u;
    ops_off = 0u;
    return d;
}

// How far the ray at `p` may go without a reading, by the grid: nought where it cannot say.
fn skip_distance(p: vec3<f32>, dir: vec3<f32>, epsilon: f32) -> f32 {
    if skip_grid[5] == 0u {
        return 0.0;
    }
    let n = skip_f(3u);
    let cell = skip_f(4u);
    let g = (p - vec3<f32>(skip_f(0u), skip_f(1u), skip_f(2u))) / cell;
    if any(g < vec3<f32>(0.0)) || any(g >= vec3<f32>(n)) {
        return 0.0;
    }
    let at = vec3<u32>(g);
    let side = u32(n);
    let clear = skip_f(SKIP_HEADER + (at.z * side + at.y) * side + at.x);
    if clear <= epsilon {
        return 0.0;
    }
    // To the cell's far wall along the ray. A component the ray does not move in never reaches
    // its wall, which the large number says.
    let inside = g - floor(g);
    let ahead = select(inside, vec3<f32>(1.0) - inside, dir > vec3<f32>(0.0));
    let per = select(vec3<f32>(3.4e38), ahead / abs(dir), abs(dir) > vec3<f32>(1e-12));
    let wall = min(per.x, min(per.y, per.z)) * cell;
    // A nudge past the wall, so the next lookup is of the next cell; never more than half of
    // what is known to be clear, so the nudge itself cannot cross anything.
    return max(clear, wall + min(cell * 1e-3, clear * 0.5));
}

// The grid's clearance at `p`: a radius about `p` known to hold no surface, or nought where the
// grid cannot say. The same lookup as `skip_distance`, without the far wall: the wall is how far
// the ray may *advance*, which is a direction, where this is a ball, which is what a vouch needs.
fn cell_clearance(p: vec3<f32>, epsilon: f32) -> f32 {
    if skip_grid[5] == 0u {
        return 0.0;
    }
    let n = skip_f(3u);
    let cell = skip_f(4u);
    let g = (p - vec3<f32>(skip_f(0u), skip_f(1u), skip_f(2u))) / cell;
    if any(g < vec3<f32>(0.0)) || any(g >= vec3<f32>(n)) {
        return 0.0;
    }
    let at = vec3<u32>(g);
    let side = u32(n);
    let clear = skip_f(SKIP_HEADER + (at.z * side + at.y) * side + at.x);
    return max(clear, 0.0);
}

// The ray at `t`, carried across every cell the grid knows to be empty, up to the far plane.
//
// **All the hops of one step together, and then the step's one reading.** Written the obvious
// way -- a hop *or* a reading each time round the march's loop -- the grid took 62 % of the
// readings off the patterned pipe and 14 % off its frame. The card runs sixty-four rays in
// lockstep, and a pass of the loop costs what its dearest ray does: with hops and readings as
// separate passes, neighbouring rays fell out of step with each other and nearly every pass had
// somebody reading. Here every pass is some hops, which cost almost nothing, and then exactly
// one reading for every ray still marching -- so a group makes as many dear passes as its
// longest ray has readings, and no more.
fn skip_ahead(origin: vec3<f32>, dir: vec3<f32>, start: f32, far: f32, epsilon: f32) -> f32 {
    var t = start;
    // Bounded, as every loop here is: three walls a cell at the very most, and a ray that is
    // still hopping after this many takes a reading and carries on.
    for (var hop = 0u; hop < 3u * SKIP_HOPS; hop = hop + 1u) {
        let clear = skip_distance(origin + dir * t, dir, epsilon);
        if clear <= 0.0 {
            break;
        }
        t = t + clear;
        if t > far {
            break;
        }
    }
    return t;
}

// **Stepping further than the reading allows, and being made to prove it** (plan §5 V8).
//
// A reading `d` says the ball of radius `d` about the point is empty, and the plain march steps
// to just inside its edge. Most of the time it could have gone further: the next ball is about
// as big, and the two overlap by nearly a whole radius of wasted ground. So the march steps
// `relax * d` instead, and the reading it takes there has to vouch for the step. If the new
// ball and the old one still touch -- `r_new + r_old >= step` -- then every point of the step
// lies in one empty ball or the other, and nothing was stepped over. If they do not, or if
// the step landed somewhere that reads as a surface, the step is withdrawn: the ray goes back
// to where the plain march would have stood, and walks plainly for a few readings.
//
// This is over-relaxed sphere tracing (Keinert et al., 2014). What makes it the right form
// of "tighten the bounds" for this kernel is what it does *not* need: no bound on any field's
// gradient, no per-source proof. It needs the reading to be no more than the distance, which
// is the one contract every source here already keeps, and it checks every long step against
// that contract as it goes. A hit is only ever accepted from a plain step, so the surface is
// found exactly where it was found before.
//
// `relax` is `[7]` of the skip grid's header: nought, or anything not above one, is the plain
// march. Both balls are shrunk by `STEP_SAFETY` in the test, as the plain step is, for the
// sources whose reading is a hair long -- a baked cage between its samples.
//
// How many plain readings follow a withdrawn step. A ray that has just been refused is a ray
// running close to something, and asking again at once is a reading wasted most of the time.
const RELAX_REST: u32 = 3u;

// How many times a ray that finds itself inside an outline, once it reads outlines, steps back
// out: see where `backs` is counted in `march_ray`. The first step is by what it read, which is
// no further than the surface is; each one after is by where its last two readings say the
// reading comes to nought, which lands on a flat wall at once however slanted the ray.
const EXACT_BACKS: u32 = 8u;

// The most one such step is of the reading it was taken from. A wall met at a slant is further
// back along the ray than it is deep, by one over the cosine; eight is a ray seven degrees off
// the wall, and past that the steps that are left close the rest.
const EXACT_BACK_MOST: f32 = 8.0;

// How much of the reported distance to actually travel.
//
// The field never overestimates — that is the contract every source in fieldform holds to, and
// what booleans and baked cages preserve — so a full step is safe in principle. The margin is
// for the places where the value is a *lower bound* that happens to be tight: near a concave
// crease, where a boolean's `min` is exact from one side, floating point can otherwise leave a
// ray sitting exactly on the surface without ever registering a hit.
const STEP_SAFETY: f32 = 0.9;

// How far past a candidate hit to look before believing it, in hit thresholds.
//
// **Because a small reading is not the same fact as a surface.** The march stops where the
// value drops below the threshold, and that conflates "there is a boundary here" with "the
// bound is loose here" -- which are different things, and the second happens in a place users
// build on purpose. Union two solids that share a face and `min` reads nought all along the
// join: both surfaces genuinely are right there, and it has no way to answer that neither
// bounds the union. Inside the union nothing comes of it, since a ray stops at the outer wall
// first. Subtract that union from something and the sheet lands in the open, where every ray
// crossing the cut stops on it -- read as a sliver of material left in the cut.
//
// Looking ahead separates them, because a boundary is a sign change and a loose bound is not.
// Four thresholds is enough to be past a surface the march has converged onto and not so far
// as to skip a thin one: the step before a candidate is at most one threshold, so a real
// surface is within one of where the ray stands.
//
// `fieldform-field/examples/opposed_extrudes.rs` measures the whole thing. A 40 mm square
// extruded 15 mm each way, unioned, cut out of a block: the union reads 0.000000 at the join
// where the honest answer is -15, the plain march stops there after 6 steps, and the confirmed
// one goes through and finds the floor of the cut at 27.000 mm after 23.
//
// **How far ahead, which is not always four.** Four thresholds down the ray only gets behind a
// sheet when the ray meets it within about sixty degrees of square-on: the candidate stands
// just under one threshold off, four thresholds of ray close `4 cos(a)` of them, and the far
// side only reads higher than the near once `4 cos(a) - 1 > 1`. More oblique than that and the
// value is "still falling", which is the other thing the test accepts -- so a cutter flush with
// a face left that face standing from most views and gone from a few, which the owner reported
// as something like z-fighting. `coincident_faces` counts it: a third of every frame's hits,
// at every angle from sixty degrees to one.
//
// The march already knows the angle. The value fell from `came_from` to `d` over `came_by` of
// ray, and that rate *is* the cosine of the angle to the surface's normal -- over whatever the
// field is divided by, which is wanted too, since a divided field's threshold is that many
// times further from its surface. So it looks ahead by `(d + 3 thresholds) / rate`: exactly as
// far as it takes to stand three thresholds behind whatever is there. Behind a surface that
// reads negative; behind a sheet it reads three thresholds *positive*; and square-on it comes
// to the four it always was. One reading, as before, and nothing computed that was not in hand.
//
// Capped, because along a ray that is nearly in the surface's own plane "behind it" is a long
// way off, and a look-ahead that long starts to reach past thin material. Sixty-four
// thresholds is a ray within about three and a half degrees of the plane; inside that a sheet
// can still show, as a line rather than a face.
//
// One extra sample on the pixels that hit anything, and `traced_cost` at 720 says what that is
// worth: 5.6 to 5.7 ms for an extrude, 5.5 to 5.6 for a revolve, 127.2 to 130.2 for a hundred
// patterned copies, and 6.4 to 6.8 for a gyroid -- two to six percent, dearest on the lattice,
// which is where the value is a lower bound and a candidate most often takes the second branch
// below rather than the first.
const CONFIRM: f32 = 4.0;

// The furthest the look-ahead goes, in hit thresholds. See above.
const CONFIRM_REACH: f32 = 256.0;

// How far down the ray to look from a candidate reading `d`, given the reading before it and
// how much ray lay between them -- nought when that is not known, after a hop or a skip.
fn confirm_distance(d: f32, came_from: f32, came_by: f32, epsilon: f32) -> f32 {
    let least = CONFIRM * epsilon;
    if came_by <= 0.0 {
        return least;
    }
    let rate = (came_from - d) / came_by;
    if rate <= 0.0 {
        return least;
    }
    return clamp((d + (CONFIRM - 1.0) * epsilon) / rate, least, CONFIRM_REACH * epsilon);
}

// How much further down the ray the surface is from a confirmed candidate.
//
// **A candidate is where the reading fell below a threshold, and for a divided body that is not
// where the surface is.** A body divided by S to stay a lower bound reads its distance over S, so
// it drops below the threshold S thresholds out, and the ray stopped there: the body was drawn
// that much proud of itself. Alone that is a body a fraction of a millimetre fat. Beside a body
// divided less, face to face, it is a step at the seam -- reported by the owner on two sweeps
// leaving one profile in opposite directions, one narrowing to a hundredth and divided by 82.9, the
// other by 1.18, on a shape that is level across the seam to four places
// (`divided_surface_error` measures it in millimetres, which `gpu_matches_cpu`, scoring a hit by
// the divided reading, cannot).
//
// The march already knows how far. The reading fell from `came_from` to `d` over `came_by` of
// ray, so it falls at `rate` per millimetre and reaches nought `d / rate` further on: S thresholds
// for the divided body, under one for an exact one. Every slope used is read between two points
// *outside*, because the inside of a divided body need not be divided alike: the owner's sweep
// read 25 times steeper inside than out, and a line drawn through readings either side of the
// surface was dragged back toward the candidate by it.
//
// **Newton's step, kept inside a bracket.** From the last point read outside, step its reading
// over the slope; a landing outside becomes the new outside point and gives a fresh slope between
// two outside readings; a landing inside (or on: nought is taken as inside) closes the bracket, and
// from then on the next point is the line across it. A step lands a hair one side of the surface,
// and halving instead threw away a landing 0.0003 mm in and spent every reading left climbing back.
//
// **The answer is two points.** The depth is the line across the bracket once a step has landed
// inside and read within a threshold of nought; the normal is read at the last point read outside,
// never on the surface itself, where a primitive's normal -- the direction to its nearest point --
// has none on an edge (a mirrored cone's rim, measured: NaN, 88 times in a sweep of views). Outside
// within a threshold is where every hit's normal was always read. Without a step inside, both are
// the last point outside.
//
// **Its readings are the march's own**, as states of the march loop rather than a loop of their
// own: every place the field is read is a copy of the whole composition in the compiled shader,
// and a loop of four readings beside the march cost a hundred patterned revolves 9 percent of their
// frame (108 to 118 ms) without settling one of their pixels. And **only where something is
// divided** (`SETTLES`, which the generator writes from the graph's value scale): a scene with
// nothing divided compiles without any of this and draws what it always drew.
//
// **When the look went through**, a surface is known to lie inside it, and that is the bracket.
// **When the reading was still falling at the look**, the look is capped at `CONFIRM_REACH`
// thresholds, and a divided body seen obliquely puts its surface past the cap -- on the owner's
// sweeps the reading a whole look on was 0.00002 against a threshold of 0.0014. The look point is
// then outside and nearer, so the steps start there, out to `SETTLE_REACH` looks.
//
// **Two ways it stops short.** A landing outside that reads *more* than the last ends it: the ray
// is passing the surface by -- across a gap between two bodies, or past an edge it grazed -- and
// going on would stop in mid-air (0.32 mm off, measured). So every outside point kept reads no more
// than the candidate did, which is the march's own standard for a surface. And a candidate within
// `SETTLE_FREE` thresholds of its surface by the fall stands where it is, which is every exact
// body, divided scene or not.
//
// What is not covered: a wall of some other body thinner than a step, standing wholly inside it,
// is stepped past when the landing is outside again. The fall is read toward the nearest surface,
// so it has to be another body's, and thinner than the distance the divided one is short by.
struct Settle {
    // The last point read outside, from the candidate, and what it read.
    lo: f32,
    lo_read: f32,
    // The nearest point read inside, and what it read; until one is, the furthest a step may go.
    hi: f32,
    hi_read: f32,
    rate: f32,
    bracketed: bool,
    stepped_in: bool,
    left: u32,
}

// A confirmed candidate reading `d`, whose look `look` on read `beyond`.
fn settle_begin(d: f32, beyond: f32, came_from: f32, came_by: f32, look: f32, epsilon: f32) -> Settle {
    var s = Settle(0.0, d, look, 0.0, 1.0, beyond <= 0.0, false, 0u);
    if d <= 0.0 || came_by <= 0.0 {
        return s;
    }
    let rate = (came_from - d) / came_by;
    if rate <= 0.0 {
        return s;
    }
    s.rate = rate;
    let first = d / rate;
    if !s.bracketed {
        s.hi = SETTLE_REACH * look;
        if first > look {
            let fall = (d - beyond) / look;
            if fall > 0.0 {
                s.rate = fall;
            }
            s.lo = look;
            s.lo_read = beyond;
        }
    }
    if s.lo == 0.0 && first <= SETTLE_FREE * epsilon {
        return s;
    }
    s.left = SETTLE_STEPS;
    return s;
}

// Where to read next, from the candidate; negative when there is nothing more to read.
fn settle_next_at(s: Settle, epsilon: f32) -> f32 {
    if s.left == 0u {
        return -1.0;
    }
    var at = 0.0;
    if s.stepped_in {
        at = s.lo + (s.hi - s.lo) * s.lo_read / (s.lo_read - s.hi_read);
    } else {
        let step = s.lo_read / s.rate;
        if step <= epsilon {
            return -1.0;
        }
        at = s.lo + step;
        if at >= s.hi {
            at = select(s.hi, 0.5 * (s.lo + s.hi), s.bracketed);
        }
    }
    if at <= s.lo || (s.bracketed && at >= s.hi) {
        return -1.0;
    }
    return at;
}

// What the field read at `at`, taken in.
fn settle_take(s_in: Settle, at: f32, v: f32) -> Settle {
    var s = s_in;
    s.left = s.left - 1u;
    if v <= 0.0 {
        s.hi = at;
        s.hi_read = v;
        s.bracketed = true;
        s.stepped_in = true;
    } else if v >= s.lo_read {
        s.left = 0u;
    } else {
        let fall = (s.lo_read - v) / (at - s.lo);
        if fall > 0.0 {
            s.rate = fall;
        }
        s.lo = at;
        s.lo_read = v;
    }
    return s;
}

// The hit's depth, from the candidate.
fn settle_depth(s: Settle, epsilon: f32) -> f32 {
    if s.stepped_in && -s.hi_read < epsilon {
        return s.lo + (s.hi - s.lo) * s.lo_read / (s.lo_read - s.hi_read);
    }
    return s.lo;
}

// How far `settle` may go when the look did not reach a surface, in looks.
const SETTLE_REACH: f32 = 4.0;

// How far short of its surface, by the fall, a candidate may be and stand: an exact field's.
const SETTLE_FREE: f32 = 2.0;

// How many readings `settle` takes at most, which only a divided body's pixels pay.
const SETTLE_STEPS: u32 = 4u;

/// Signed distance to the sections' kept region, or "infinitely far inside" when there is none.
///
/// Returned as a distance rather than applied as a discard so the cut face comes out **solid**:
/// intersecting the field with a half-space is `max`, and the result is a capped cross-section
/// showing material, which is what a section is for. Discarding instead would show the inside
/// of a hollow shell and read as a modelling error rather than as a cut.
///
/// Several planes are the same `max` again: what is past any of them is cut away, so the kept
/// region is the intersection of their halves and two planes make a corner cutaway. The list is
/// packed from the front and a zero normal ends it (see `Camera.sections`).
fn section_distance(p: vec3<f32>) -> f32 {
    var d = -3.4e38;
    for (var i = 0u; i < 8u; i++) {
        let plane = camera.sections[i];
        if dot(plane.xyz, plane.xyz) < 0.5 {
            break;
        }
        d = max(d, dot(p, plane.xyz) - plane.w);
    }
    return d;
}

/// The normal of the cut face at `p`: the plane whose half-space `section_distance` read there,
/// which on a corner cutaway is whichever of the two the point is nearer to being past.
fn section_normal(p: vec3<f32>) -> vec3<f32> {
    var best = -3.4e38;
    var normal = vec3<f32>(0.0, 0.0, 1.0);
    for (var i = 0u; i < 8u; i++) {
        let plane = camera.sections[i];
        if dot(plane.xyz, plane.xyz) < 0.5 {
            break;
        }
        let d = dot(p, plane.xyz) - plane.w;
        if d > best {
            best = d;
            normal = plane.xyz;
        }
    }
    return normal;
}

// The part as it is being looked at: the field intersected with the section's half-space.
//
// The same `max` a boolean difference performs, done here rather than in the graph because a
// section is a way of *looking* at the part and must not change what the part is. Everything
// that marches — the primary ray, the occlusion samples, the shadow — asks this, so the cut
// face occludes and shadows like the solid face it stands in for.
fn scene(p: vec3<f32>) -> f32 {
    return max(field_here(p, true), section_distance(p));
}

// How many samples the occlusion takes along the normal, and how many steps the shadow may take
// toward the light. Named because the one loop below counts both.
const OCCLUSION_SAMPLES: u32 = 5u;
const SHADOW_STEPS: u32 = 48u;
// The turns before the samples, taken only at a pixel of a body that holds a written field
// (`body_reads_short`): two readings close over the hit, a quarter and a half of the first
// sample's height, whose rise over the gap is how fast the field's reading grows there.
const RATE_TURNS: u32 = 2u;
// The most a measured rate scales a reading by. Past it a field is flat beside its own
// surface, and what would be scaled is its noise.
const RATE_CAP: f32 = 64.0;

// **The still's two readings about a hit, taken by one loop**: how open the surface is at `p`,
// and how much of the key light reaches it. `x` is the first and `y` the second.
//
// One loop because the driver writes the whole composition out at every place the field is read,
// and as two functions -- `occlusion` and `shadow`, each with a loop of its own -- these were two
// places: `occlude` carried the composition twice. The first `OCCLUSION_SAMPLES` turns are the
// occlusion's samples and the rest the shadow's steps; each turn reads `scene` once, at its own
// half's place, and does with the reading what its own half always did. Neither half reads
// anything of the other's, so the numbers are the ones the two loops gave.
//
// **How open**: five samples stepping out along the normal, each asking how much nearer the field
// is than the step itself. On an unobstructed face the field reads exactly the step and nothing
// accumulates; in a crease it reads less, by more the closer the other wall is.
//
// The classic estimate, and an estimate is all it is — but a cheap one, five field
// evaluations against the hundred or so the primary march spent, and the thing that makes a
// join read as a join rather than two surfaces that happen to meet.
// `seam` is what a reading along this pixel's normal falls short by at a fillet -- `1/cos(θ/2)`
// of the seam's angle, one on a plain face -- which the march left beside the pixel from the
// blend's own normal. See `seam_scale` in the prelude: without it every fillet is a trench.
//
// **How lit**: a march toward the light keeping the smallest ratio of clearance to distance
// travelled, which is the width of the penumbra a cone of that angle would see. Its correctness
// rests on the same never-overestimate contract the primary march does — a field that read long
// here would let light through solid material.
//
// It starts a little off the surface along the normal. On the surface the field reads zero and
// every ratio would be zero, shadowing everything by itself.
//
// **`measured`: the field's rate is read beside the hit and not taken from the camera.** The
// camera's scale is one number for the part, worked out from what its blocks divide by. A
// written field reads short by whatever its text makes it, which no block says: a sum of three
// coordinates divided by five reads a third of the distance, and every open face of it was
// occluded to black. So at a pixel of a body that holds one, two turns come first, reading
// the field at two heights close over the hit, and the rise between them over the gap is the
// rate the samples and the shadow's ratio are put back by -- the slope and not a reading over
// its height, so that a hit a little off the surface costs it nothing. It stands in for the
// camera's scale and for the seam's, both of which it has measured. A field that rises as a
// distance does is scaled by one, and one that does not rise there at all is left to the
// camera's scale as it was. Every other pixel begins past the two turns and reads what it
// always did.
fn open_and_lit(
    p: vec3<f32>,
    n: vec3<f32>,
    radius: f32,
    seam: f32,
    light: vec3<f32>,
    reach: f32,
    softness: f32,
    measured: bool,
) -> vec2<f32> {
    // A divided field reads short everywhere, and the occlusion reads short as "material is
    // close" -- so without putting the divisor back a driven morph occludes itself to black.
    // See `Camera::value_scale`.
    var scale = max(camera.occlusion.w, 1.0);
    var open_scale = scale * seam;
    var occluded = 0.0;
    var falloff = 1.0;
    let start = p + n * (reach * 0.004);
    var lit = 1.0;
    var t = reach * 0.004;
    let gap = radius / f32(OCCLUSION_SAMPLES) * 0.25;
    var low = 0.0;
    for (var i = select(RATE_TURNS, 0u, measured); i < RATE_TURNS + OCCLUSION_SAMPLES + SHADOW_STEPS; i = i + 1u) {
        let rating = i < RATE_TURNS;
        let sampling = !rating && i < RATE_TURNS + OCCLUSION_SAMPLES;
        // Which sample this turn is, from one; a rating turn's is not read.
        let k = i + 1u - min(i, RATE_TURNS);
        let h = select(radius * f32(k) / f32(OCCLUSION_SAMPLES), gap * f32(i + 1u), rating);
        let d = scene(select(start + light * t, p + n * h, rating || sampling));
        if rating {
            if i == 0u {
                low = d;
                continue;
            }
            let rate = (d - low) / gap;
            if rate >= 1.0 {
                scale = 1.0;
                open_scale = seam;
            } else if rate > 1.0 / RATE_CAP && d < 1e29 {
                scale = 1.0 / rate;
                open_scale = scale;
            }
            continue;
        }
        if sampling {
            occluded = occluded + (h - d * open_scale) * falloff;
            falloff = falloff * 0.7;
            continue;
        }
        // **The ratio is scaled and the step is not.** How lit a point is depends on how far
        // away the material is, which is what the scale restores; how far it is safe to travel
        // depends on the value being a lower bound, which the scale would break -- a step taken
        // on a scaled reading walks through thin material and lights what should be shadowed.
        lit = min(lit, softness * d * scale / t);
        if lit < 0.005 || t > reach {
            break;
        }
        t = t + clamp(d, reach * 0.002, reach * 0.08);
    }
    // **The occlusion is deliberately saturating, and kept that way by the owner on 2026-09-14.**
    // The falloff weights sum to 1.29 radii rather than one, so with a gain of 1.5 this reaches
    // nought at 52% of full occlusion and stays there -- a crevice past that contour is
    // absolutely black with a hard edge along it, which is what a ring of overlapping spheres
    // shows.
    //
    // Dividing by what full occlusion would actually read removes the hard edge and cannot
    // saturate, and was tried: `rounded_fold_look` renders both. It reads far too weak
    // everywhere else, which is the half of the trade that matters more -- the strength this
    // has comes from exactly the part of the curve that gets clipped. Weigh the two before
    // changing it again; the saturation is the price of the contrast, not an oversight.
    return vec2<f32>(clamp(1.0 - 1.5 * occluded / radius, 0.0, 1.0), clamp(lit, 0.0, 1.0));
}

// The normal of a hit at `p`, read where the march last stood outside (`at`) -- unless the
// section's cut face owns the point. Whichever operand defined the value here owns the normal,
// exactly as a boolean's does, and the body's normal on the cap would shade it as though it were
// curved: the giveaway that a section was drawn rather than traced. One rule for the primary ray
// and the reflected one (item 54), since a reflected ray shading the cap by the body's normal
// would show a curved reflection of a flat cut. The carried normal is read whether or not the
// cap wins, because reading it is what leaves a blend's seam scale for `occlude`.
fn hit_normal(p: vec3<f32>, at: vec3<f32>, cut: f32, here: f32) -> vec3<f32> {
    let carried = field_normal(at);
    if cut >= here {
        return section_normal(p);
    }
    return carried;
}

// What a march along one ray found: whether it reached a surface, how far along the ray that
// was, and where the hit's normal is read (`Settle` moves the hit onto the surface but reads
// the normal where the march last stood outside); and whether the budget ran out short of
// `far` -- a ray that is neither a hit nor a miss, which a reflected march counts. And for a hit,
// what the field read at it and which body that reading was: the loop's own last reading, so
// whoever marched does not read the field again to learn them.
struct Marched {
    hit: bool,
    exhausted: bool,
    t: f32,
    t_normal: f32,
    here: f32,
    owner: u32,
    // The ray came to rest on a section's field plane with nothing before it: `t` is the plane
    // and `here` the field's reading there. Never a hit as well.
    planar: bool,
    // The ray came to a field plane that has faded and went on behind it, and `through` is the
    // field's reading on the plane. Whatever it then found is the rest of this.
    passed: bool,
    through: f32,
}

// Where a ray first comes to a section plane that shows the field (`Camera.eye.w`), between
// `enter` and `leave` along it: `x` the distance, negative for none, and `y` which way the ray
// crosses -- negative from the side the section cuts away, where nothing stands before the plane.
//
// A plane is shown only where every other section keeps it, so two sections that make a corner
// cutaway show the field on the corner's two faces and not across the piece cut out. The nearest
// such crossing is the one a ray stops at.
fn field_plane_ahead(origin: vec3<f32>, dir: vec3<f32>, enter: f32, leave: f32) -> vec2<f32> {
    var found = vec2<f32>(-1.0, 0.0);
    let showing = u32(camera.eye.w);
    if showing == 0u {
        return found;
    }
    for (var i = 0u; i < 8u; i++) {
        let plane = camera.sections[i];
        if dot(plane.xyz, plane.xyz) < 0.5 {
            break;
        }
        let toward = dot(plane.xyz, dir);
        if ((showing >> i) & 1u) == 0u || abs(toward) < 1e-9 {
            continue;
        }
        let at = (plane.w - dot(plane.xyz, origin)) / toward;
        if at < enter || at > leave || (found.x >= 0.0 && at >= found.x) {
            continue;
        }
        let p = origin + dir * at;
        var kept = true;
        for (var j = 0u; j < 8u; j++) {
            let other = camera.sections[j];
            if dot(other.xyz, other.xyz) < 0.5 {
                break;
            }
            if j != i && dot(p, other.xyz) - other.w > 0.0 {
                kept = false;
            }
        }
        if kept {
            found = vec2<f32>(at, toward);
        }
    }
    return found;
}

// **The one march loop**, for the primary ray and for a reflected one (backlog item 54; the
// shading notes' section 15.4): the skip grid's hops, over-relaxation with its vouching,
// confirmation and refusal, the exact finish on an outline, and settling onto the surface.
// Lifted out of `trace_primary` as a pure refactor -- the pictures before and after are the
// same bytes, `reflection_scenes` holds them -- and never copied, for the reason
// `camera.wgsl`'s header gives: a second loop that drifted by a step would find a different
// surface, and nothing would say which of the two was wrong.
//
// `start` is where the ray begins along `dir` from `origin` -- the scene sphere's entry for a
// primary ray, a few thresholds off the surface for a reflected one -- and `far` where it gives
// up. The tile mask, `exact_reads` and `seam_scale` are the thread's own and are read here as
// the loop always read them; a reflected ray marches with whatever its primary ray left.
//
// `plane_at` is a section's field plane, when the caller found one ahead and put `far` there:
// a ray that reaches it with nothing before it comes to rest on it, and its one reading there is
// the field's own, read whole as a hit's is. Negative for none, which is every reflected ray.
fn march_ray(
    origin: vec3<f32>,
    dir: vec3<f32>,
    start: f32,
    upto: f32,
    epsilon: f32,
    budget: u32,
    stop_plane: f32,
    past: f32,
) -> Marched {
    var t = start;
    // The plane still ahead and where the ray gives up, both of which change once: where a faded
    // plane is passed and the ray goes on to `past`. Negative `past` is a plane that is the end.
    var plane_at = stop_plane;
    var far = upto;
    var passed = false;
    var through = 0.0;
    let masked = tile_live;
    let was_exact = exact_reads;
    let was_whole = whole_reads;
    var hit = false;
    // See `RELAX_REST`. `reach` is the step that brought the ray here when it was a long one,
    // and nought when it was plain; `before` is the reading it was taken from.
    //
    // **A masked ray over-relaxes like any other, and the hop below is what makes that sound.**
    // The fold with a tile mask answers the distance to the *kept* bodies -- an exact distance to
    // everything this ray can hit, which is all Keinert's argument needs: a long step is vouched
    // by the next ball meeting the last, and if they meet, no kept surface lies between. For a
    // day that argument was thought to fail here, and masked rays marched plainly at a cost of
    // 14 percent on dense scenes; what actually failed was a hop that skipped the vouch, which
    // the tile mask design note §1.7c traces to the pixel.
    let relax = skip_f(7u);
    var reach = 0.0;
    var before = 0.0;
    var rest = 0u;
    // The reading before this one and the ray between them, for `confirm_distance`.
    var came_from = 0.0;
    var came_by = 0.0;
    // Where the last candidate was refused; negative while there is none.
    var refused_at = -1.0;
    // A confirmed candidate being settled onto its surface, by readings this loop takes: see
    // `Settle`. `base` is the candidate, and `t_normal` where the hit's normal is read.
    var settling = false;
    var settle = Settle(0.0, 0.0, 0.0, 0.0, 1.0, false, false, 0u);
    var base = 0.0;
    var t_normal = -1.0;
    // **Every reading the ray takes is the one reading below, whatever it is for**: a step, a
    // settling step, the look past a candidate, and the hit's own reading, which the caller wants
    // for its owner and its cut. Each place the field is read is a copy of the whole composition
    // in the compiled entry point, and the look and the hit's reading were two more of them
    // beside the step's: cut out, they took the owner's sweep document's compile from 6.5 s to
    // 3.5 (`document_cost`, 2026-11-26). So they are states of the loop, as settling already was:
    // `looking` reads `look` past the candidate that read `candidate`, and `landed` reads the hit
    // itself, whole and for whoever called. Neither is a step of the march, so neither counts
    // against the budget, hops, or stops at the far plane, and the readings and their order are
    // the ones the loop always took.
    var looking = false;
    var candidate = 0.0;
    var look = 0.0;
    var landed = false;
    var here = 0.0;
    var owned = 0xffffffffu;
    var step = 0u;
    // How many times the ray has backed out of an outline its bake let it into: `EXACT_BACKS`.
    var backs = 0u;
    // Resting on a section's field plane: a landing like a hit's, read by the same reading, so
    // showing the field costs the compiled entry point no copy of the composition. A ray that
    // starts on the plane, as one from the side the section cuts away does, rests there at once.
    //
    // **The tile's mask is put down before that reading.** A hit's reading may keep it: the mask
    // rules out the bodies no ray of this tile can reach, and the body a ray reached is not one
    // of them. A plane's reading is of the field wherever the plane happens to lie, and out there
    // the nearest body is as often one off to the side that no ray of this tile comes to: read
    // under the mask the plane answers the distance to the kept bodies only, and in a tile that
    // keeps none it answers no distance at all -- 3.4e38 across the plane between six balls in a
    // row, which is the test that holds this. Nothing marches after a landing, so nothing is
    // lost by putting the mask down here.
    var planar = plane_at >= 0.0 && t >= plane_at;
    if planar {
        t = plane_at;
        landed = true;
        tile_live = false;
        if HAS_OUTLINES && camera.jitter.z > 0.5 {
            exact_reads = true;
            whole_reads = true;
        }
    }
    // A turn of the loop is one reading: a step, or a look or a landing, of which there is at
    // most one look a step and one landing a ray.
    for (var turn = 0u; turn < 2u * budget + 3u; turn = turn + 1u) {
        if !looking && !landed {
            if step >= budget {
                // The budget is spent. Short of a surface that is a ray that found nothing; while
                // settling it is a hit at what is known, whose own reading this turn takes.
                if !(SETTLES && settling) {
                    break;
                }
                t_normal = base + settle.lo;
                t = base + settle_depth(settle, epsilon);
                hit = true;
                landed = true;
            } else {
                step = step + 1u;
                if t > far && !(SETTLES && settling) {
                    if plane_at < 0.0 {
                        break;
                    }
                    planar = true;
                }
                // **A long step is vouched before anything hops from where it landed.** The hop below
                // used to run first and, finding the landing cell clear, carry the ray on with `reach`
                // zeroed -- so the step's own tail, the 0.4 d past where a plain step would have stood,
                // was never checked by anything. The grid vouches the hop; it does not vouch the step. On
                // an unmasked fold that was nearly harmless, because a reading is only ever taken in a
                // cell the grid could not clear, so `d` is at most about two half-diagonals and the tail
                // under one. A masked fold has no such bound: a cell is uncleared because of a body the
                // tile ruled out, the kept reading is the distance to something far away, and the tail
                // swallowed a whole shell -- 256 mm read where the true distance was 12, a step of 359,
                // the landing 98 mm past the wall in a clear hollow, a hop, and a miss (§1.7c, with the
                // replica that found it).
                //
                // So: the landing cell's clearance is a ball about this point known to be empty, and if
                // that ball meets the one the step left from, the step is vouched by the grid's own bound
                // standing in for a reading -- Keinert's test exactly, with a lower bound where the
                // reading would be. Then the hop may go. If the balls do not meet, nothing hops: the
                // reading is taken here and the withdrawal below decides, as it always did when the cell
                // was not clear. One grid read, taken only after a long step.
                var may_hop = !(SETTLES && settling);
                if reach > 0.0 {
                    let known = cell_clearance(origin + dir * t, epsilon);
                    may_hop = (known + before) * STEP_SAFETY >= reach;
                }
                if may_hop && !planar {
                    // The grid first: across the cells it knows to be empty there is nothing to read.
                    let hopped = skip_ahead(origin, dir, t, far, epsilon);
                    if hopped > t {
                        // A hop is vouched for by the grid, and the ball left behind says nothing here.
                        reach = 0.0;
                        came_by = 0.0;
                    }
                    t = hopped;
                    if t > far {
                        if plane_at < 0.0 {
                            break;
                        }
                        planar = true;
                    }
                }
                if planar {
                    // Nothing stood before the plane: a plain step's own ball reached it, or the
                    // grid's empty cells did. The reading below is taken on it, from the outline
                    // where the frame finishes on outlines, so the plane's nought is the surface
                    // the bodies beside it are drawn with.
                    t = plane_at;
                    landed = true;
                    tile_live = false;
                    if HAS_OUTLINES && camera.jitter.z > 0.5 {
                        exact_reads = true;
                        whole_reads = true;
                    }
                }
            }
        }
        // **The one reading.** Where the ray stands, or the look past it; told what the grid has
        // ruled out there, unless it is the hit's own reading, which is read whole as it was when
        // it was a call of `field` beside the march.
        var at = t;
        if looking {
            at = t + look;
        }
        let q = origin + dir * at;
        let raw = field_here(q, !landed);
        if landed {
            // **A plane that has faded lets the ray go on**: its reading is kept, to be painted
            // over whatever the ray comes to behind it, and what the landing put down is taken up.
            if planar && past >= 0.0 && !passed {
                through = raw;
                passed = true;
                planar = false;
                landed = false;
                plane_at = -1.0;
                far = past;
                tile_live = masked;
                exact_reads = was_exact;
                whole_reads = was_whole;
                reach = 0.0;
                came_by = 0.0;
                refused_at = -1.0;
                rest = 0u;
                continue;
            }
            // Read straight after the call that set it. A section's cut face still belongs to the
            // body it cut, which is what makes a highlighted body stay highlighted through a
            // section, so the reading is the field's and not the scene's.
            here = raw;
            owned = owner;
            break;
        }
        let seen = max(raw, section_distance(q));
        if looking {
            // The candidate that read `candidate` at `t`, and what the look past it read.
            looking = false;
            let d = candidate;
            let beyond = seen;
            if beyond < 0.0 || beyond < d {
                // **Onto the outline, not its bake** (`exact_reads`): the first confirmed
                // candidate of a still's ray is where the bake has done its work, and the march
                // goes on from there reading the outline itself -- a few plain steps across the
                // margin, confirmed and settled again, exactly. A ray that was only ever near a
                // knife's fat bake finds nothing there and marches on, which is the right answer.
                // Compiled only into a program with an outline to walk (`HAS_OUTLINES`): a gyroid
                // paid 2 ms a frame for a re-confirmation it had nothing to gain from.
                //
                // **The ray's own last step is kept** -- where it came from and how far -- so the
                // reading taken again here is settled with the slope the ray measured. Forgotten,
                // a face no outline shapes, a cap, was confirmed on the spot with nothing to settle
                // by and stood where the reading first got small: a still's cap twice as proud as
                // a draft's. On a wall the outline reads further off and the next step overwrites
                // both, as before.
                if HAS_OUTLINES && camera.jitter.z > 0.5 && !exact_reads {
                    exact_reads = true;
                    refused_at = -1.0;
                    reach = 0.0;
                    rest = RELAX_REST;
                    continue;
                }
                // Onto the surface, not where the reading first got small. See `Settle`.
                if SETTLES {
                    settle = settle_begin(d, beyond, came_from, came_by, look, epsilon);
                    let next = settle_next_at(settle, epsilon);
                    if next >= 0.0 {
                        base = t;
                        settling = true;
                        reach = 0.0;
                        t = base + next;
                        continue;
                    }
                    t_normal = t + settle.lo;
                    t = t + settle_depth(settle, epsilon);
                }
                hit = true;
                landed = true;
                continue;
            }
            // Past the whole window, or the next reading is the same small number and the
            // march stands still. Four thresholds and not the look-ahead's length: what was
            // looked across has been seen at one point only, and is walked, not jumped.
            refused_at = t;
            came_from = d;
            came_by = CONFIRM * epsilon;
            t = t + came_by;
            reach = 0.0;
            continue;
        }
        let d = seen;
        if SETTLES && settling {
            settle = settle_take(settle, t - base, d);
            let next = settle_next_at(settle, epsilon);
            if next < 0.0 {
                t_normal = base + settle.lo;
                t = base + settle_depth(settle, epsilon);
                hit = true;
                landed = true;
                continue;
            }
            t = base + next;
            continue;
        }
        if reach > 0.0 && (d < epsilon || (abs(d) + before) * STEP_SAFETY < reach) {
            // The long step is not vouched for. Back to where the plain one would have put
            // the ray, which is inside the old ball and so is known to be clear.
            let plain = max(before * STEP_SAFETY, epsilon);
            t = t - reach + plain;
            reach = 0.0;
            rest = RELAX_REST;
            came_from = before;
            came_by = plain;
            continue;
        }
        // **Inside, by the outline's own reading: back out by what it read.** A bake is read a
        // margin short so that a body's surface stands proud and no ray oversteps it. Under a
        // subtraction that margin is on the wrong side: the cut body's bake reads short, so the
        // hollow it leaves reads *long*, and a ray crossing the hollow is not stopped until it
        // is a margin deep in the wall. Its first candidate is there, and reading the outline
        // from there settled it there -- every wall of a hollowed fuselage 0.30 mm deep on a
        // bake 0.31 mm short and 1.25 mm on one 1.25 short, seen from inside, with the exact
        // finish or without. So a ray that reads outlines and reads itself inside steps back by
        // that reading, which is no further than the surface is, until it is out; then it
        // marches on plainly and lands as a ray from outside does. From outside nothing changes:
        // there the bake is proud and the outline's reading is never negative.
        //
        // **From the second step back it goes by the slope of the last two readings.** A wall met
        // at a slant is further back along the ray than the reading is deep, and stepping by the
        // reading alone left a ray at a shallow angle a fifth of the way in after eight steps.
        // `came_by` is left negative for it, the way just come being backward: every other
        // reader of `came_by` takes nought or less as "not known", which is what it is to them.
        if HAS_OUTLINES && exact_reads && d < -epsilon && backs < EXACT_BACKS {
            var back = -d;
            if backs > 0u && came_by < 0.0 {
                // How much the reading rose for each millimetre the last step went back.
                let rise = (d - came_from) / -came_by;
                if rise > 0.0 {
                    back = clamp(-d / rise, -d, EXACT_BACK_MOST * -d);
                }
            }
            backs = backs + 1u;
            came_from = d;
            came_by = -back;
            t = max(t - back, start);
            refused_at = -1.0;
            reach = 0.0;
            rest = RELAX_REST;
            continue;
        }
        if d < 0.0 && refused_at >= 0.0 {
            // **The ray has gone through what it refused.** A candidate is refused when the
            // value comes back up behind it, and the ray steps past; a negative reading
            // straight after says there was material after all -- a corner clipped inside the
            // look-ahead's length. The candidate was within a threshold of that surface and
            // this point is not, so the hit is taken there.
            //
            // **Unless the still finishes on the outline and this ray has not yet** (`exact_reads`,
            // as at the confirmation above). A knife's bake is fat enough that a ray grazing its
            // tip reads small, comes back up, and reads negative a few thresholds on: a hit on the
            // bake, one margin proud, in a dotted line along an edge every neighbour finishes
            // exactly -- the owner's specks outside the silhouette. So the ray goes back to where
            // it refused and marches on from there reading the outline, which finds the knife or
            // finds nothing.
            if HAS_OUTLINES && camera.jitter.z > 0.5 && !exact_reads {
                exact_reads = true;
                t = refused_at;
                refused_at = -1.0;
                reach = 0.0;
                rest = RELAX_REST;
                came_by = 0.0;
                continue;
            }
            t = refused_at;
            hit = true;
            landed = true;
            continue;
        }
        if d >= epsilon {
            // Clear of whatever it was: the refusal stood.
            refused_at = -1.0;
        }
        if d < epsilon {
            // Confirmed rather than trusted. Negative ahead means the ray went through a
            // boundary, which is what a hit is. Still falling means the field is a loose bound
            // closing on a surface the ray has not reached -- accepted too, because that is
            // what this stopped at before confirmation existed, and refusing it would turn a
            // baked or lattice surface into a hole. Only a value that dips and comes back up
            // is rejected, and nothing that is actually a surface does that. Looked at by the
            // loop's next reading, and judged above when it comes back.
            look = confirm_distance(d, came_from, came_by, epsilon);
            candidate = d;
            looking = true;
            continue;
        }
        came_from = d;
        // **A long step is never taken across a field plane.** A long step is vouched by the
        // reading where it lands, and one that lands past the plane is stopped at the plane
        // instead and never vouched: whatever stood in its tail would be drawn over by the plane.
        // The plain step needs no vouching, being inside the ball this reading cleared.
        let crosses = plane_at >= 0.0 && t + max(d * relax, epsilon) >= plane_at;
        if relax > 1.0 && rest == 0u && !crosses {
            reach = max(d * relax, epsilon);
            before = d;
            came_by = reach;
            t = t + reach;
        } else {
            rest = select(0u, rest - 1u, rest > 0u);
            reach = 0.0;
            came_by = max(d * STEP_SAFETY, epsilon);
            t = t + came_by;
        }
    }

    if t_normal < 0.0 {
        t_normal = t;
    }
    return Marched(hit, !hit && !planar && t <= far, t, t_normal, here, owned, planar, passed, through);
}

// What the primary ray found, for whichever entry point asked.
//
// **Two entry points share this because the draft tier must not compile what it never runs.**
// `march` reads the field at five places and `field_normal` once, so every operand of the
// composition is written into one entry point six times over, and the driver's compile is a power
// of about 2 to 2.5 in the result (the union compile note). Two of those six are the
// occlusion's five samples and the shadow's walk, which the draft tier never takes — it was a
// uniform branch, so the draft waited for the driver to compile both anyway. Measured at about
// **half the compile** on anything that walks: `draft_tier_cost.rs`.
//
// One function and two thin entry points rather than two copies of the march. A second copy of
// this body is the thing that has been broken twice by being "simplified" into one path, and it
// would be broken again by being duplicated into two.
//
// **Since 2026-11-26 the march reads the field at one place.** The look past a candidate and
// the hit's own reading are states of `march_ray`'s loop, read by its one reading, and the hit's
// normal is `hit_normals`'s, an entry point of its own, so this one carries the composition
// once where it carried it four times.
//
// **Since loop spec P5 there is one entry point here, and the still's extras are `occlude`'s.**
// They went to a dispatch of their own so they could be marched for one pixel in four, which a
// lane of this march cannot do for itself without the other three lanes waiting on it; one in four
// is off, and the split pays at every pixel too, so the still traces with `march`. This stays a
// function so that whatever reads the primary ray reads the one copy of it.
struct Primary {
    // False for a thread with no pixel: past the band, or past the image edge. Such a thread has
    // written nothing and must do nothing.
    live: bool,
    // Whether it reached a surface. A miss has already written the buffers that say so.
    hit: bool,
    index: u32,
}

/// The pixel this thread owns, marched. Writes `output` and `owners`; leaves `extras` to the
/// caller.
fn trace_primary(gid: vec3<u32>) -> Primary {
    let nothing = Primary(false, false, 0u);
    let width = camera.frame.x;
    let height = camera.frame.y;
    // The dispatch covers this band's rows only; `gid.y` counts from the band's first row.
    let row = gid.y + camera.band.x;
    // And from the column a program that draws part of the frame begins at (`Camera.unit`):
    // nought for a frame dispatched whole.
    let column = gid.x + camera.unit.w;
    if column >= width || gid.y >= camera.band.y || row >= height {
        return nothing;
    }
    let pixel = vec2<u32>(column, row);
    let index = row * width + column;

    // Nothing painted over this pixel until a ray comes to a field plane.
    if planes_fade() {
        extras[2u * camera.frame.x * camera.frame.y + index] = 0u;
    }

    // **The cull is a statement about the primary ray and nothing else.** It is loaded here and
    // cleared before every return below, and the occlusion and the shadow -- marched by `occlude`,
    // a dispatch of its own that never loads it -- run with the whole scene. They have to: a shadow
    // ray goes toward the light, which can be across the view, and a body outside this tile's
    // frustum can perfectly well stand between this surface and the sun. One rule, rather than an
    // exception per secondary ray.
    load_tile_mask(pixel);

    let ray = primary_ray(camera, pixel);
    let origin = ray.origin;
    let dir = ray.dir;

    let far = camera.lens.z;
    let epsilon = camera.lens.w;
    let budget = camera.frame.z;

    // Start where the ray enters the scene's sphere, when there is one -- see `Camera.scene`.
    // Every step across the empty space in front of a model was a step the field was asked
    // for nothing, and a divided field pays for those at its stretch factor; this removes
    // them exactly. `max(.., 0)` keeps an eye inside the sphere where it is.
    var t = 0.0;
    var hit = false;
    // Where the ray leaves the scene's sphere, which is as far as a field plane is drawn: the
    // plane is shown as the disc the sphere cuts from it.
    var leave = far;
    // **A part drawn by several programs: what an earlier one left at this pixel.** A part's
    // surface along a ray is the nearest of its bodies', so a program that marches after
    // another writes only a hit of its own that is nearer than the other's -- the union, taken
    // here instead of in the fold. A tie is the earlier program's, as it is the earlier body's
    // in the fold. `held` is that depth, or negative where nothing has hit.
    //
    // **The ray is not stopped at it.** It was, on the reasoning that nothing behind an earlier
    // hit is this pixel's; but the march takes a long step and vouches for it by its next
    // reading, and a long step from in front of this program's own surface lands past the limit
    // as often as short of it, where the loop ends the ray as one that left the scene before the
    // reading that would have withdrawn it. Nine lofts in front of one another lost every
    // surface that stood before an earlier program's, forty in a hundred of their pixels.
    let after = camera.unit.z != 0u;
    var held = -1.0;
    if after {
        held = output[index].w;
    }
    if camera.scene.w > 0.0 {
        let oc = origin - camera.scene.xyz;
        let b = dot(oc, dir);
        let c = dot(oc, oc) - camera.scene.w * camera.scene.w;
        let disc = b * b - c;
        if disc < 0.0 {
            tile_live = false;
            if after {
                return nothing;
            }
            output[index] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
            owners[index] = 0xffffffffu;
            return Primary(true, false, index);
        }
        t = max(-b - sqrt(disc), 0.0);
        leave = min(far, -b + sqrt(disc));
    }

    // A section that shows the field, if the ray comes to one: the march stops there. From the
    // side the section cuts away there is nothing to march through first, so the ray starts on it.
    let plane = field_plane_ahead(origin, dir, t, leave);
    var stop = far;
    var past = -1.0;
    var keep = 1.0;
    if plane.x >= 0.0 {
        stop = plane.x;
        if plane.y < 0.0 {
            t = plane.x;
        }
        // **Only a ray that came from the side cut away goes on**: from the side kept, everything
        // behind the plane is what the section removed, so there is nothing to go on to, and the
        // lighting pass mixes the plane with the backdrop instead.
        if planes_fade() && plane.y < 0.0 {
            keep = slice_keep(origin + dir * plane.x);
            if keep < 0.999 {
                past = far;
            }
        }
    }

    // The loop itself, shared with a reflected ray: see `march_ray`.
    let marched = march_ray(origin, dir, t, stop, epsilon, budget, plane.x, past);
    // **What the lighting pass is to paint over this pixel**, past the occlusion's words: the
    // field's reading on the plane and how much of the plane shows. Written for a ray that went
    // on past one; every other pixel was left as nothing above.
    if marched.passed {
        let pixels = camera.frame.x * camera.frame.y;
        extras[pixels + index] = bitcast<u32>(marched.through);
        extras[2u * pixels + index] = bitcast<u32>(keep);
    }
    hit = marched.hit;
    t = marched.t;
    let t_normal = marched.t_normal;

    // What an earlier program left stands unless this ray stopped nearer.
    if after && (!hit || (held >= 0.0 && t >= held)) {
        tile_live = false;
        return nothing;
    }

    if marched.planar {
        // The field's reading where the normal would go, and an owner no body has: the lighting
        // pass paints it, and every dispatch that reads a normal passes it over.
        owners[index] = FIELD_PLANE;
        output[index] = vec4<f32>(marched.here, 0.0, 0.0, t);
        tile_live = false;
        return Primary(true, true, index);
    }

    if !hit {
        output[index] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        owners[index] = 0xffffffffu;
        tile_live = false;
        return Primary(true, false, index);
    }

    // Which body the hit is, as the march's own last reading had it (`Marched`), so the
    // composition is not written into this entry point once more to learn it. A section's cut
    // face still belongs to the body it cut, which is what makes a highlighted body stay
    // highlighted through a section.
    // Numbered among the part's bodies, which is the program's own number where the program
    // is the part's one.
    owners[index] = marched.owner + camera.unit.x;
    // **The hit's normal is `hit_normals`'s to read, in a dispatch of its own after this one**,
    // and what it needs of the march is left where the normal will go: where the march last
    // stood outside, which is where the normal is read (for every hit `settle` did not move, the
    // hit itself; see `Settle` for why not on the surface); what the field read at the hit, which
    // says whether a section's cut face owns the normal; and whether this ray finished on the
    // outline, so the normal is read with what this entry point read it with. The depth stays
    // the last of the four, as every reader of this buffer expects: a miss is negative there,
    // and nothing else of a miss is read.
    output[index] = vec4<f32>(t_normal, marched.here, select(0.0, 1.0, exact_reads), t);
    tile_live = false;
    return Primary(true, true, index);
}

// **The primary march, for both tiers.** No occlusion and no shadow, by the display rules — so this
// entry point does not mention them and the driver does not compile them into it. That is the whole
// of the saving, and a still keeps it: its two extra marches are `occlude`'s, dispatched after this.
//
// `extras` still written, rather than left alone: it is the previous frame's until something
// writes it, and a stale ambient term reads as dirt on the model. On a still this is the `1, 1`
// that `occlude` overwrites at every pixel that hit -- with a reading, or with `NO_READING` where
// it leaves the pixel to the lighting pass -- and what is left if the driver refused `occlude`.
@compute @workgroup_size(8, 8, 1)
fn march(@builtin(global_invocation_id) gid: vec3<u32>) {
    let found = trace_primary(gid);
    if !found.live {
        return;
    }
    // Open and lit until `occlude` measures the pixel. A hit's seam scale is its normal's to
    // leave, and `hit_normals` writes it over this (`seam_scale` in the prelude); what is written
    // here is what a pixel that missed has always been left with. The lighting pass clamps what
    // it reads to one, so a still the driver would not measure reads as open rather than
    // brighter than open.
    let seam = select(1.0, seam_scale, camera.key_light.w >= 0.5);
    extras[found.index] = pack2x16float(vec2<f32>(seam, 1.0));
}

// **The hit's normal, in a dispatch of its own straight after `march`**, over the same band.
//
// The normal pass is the composition written out once more, with each leaf's gradient beside its
// value, and it was the half of `march`'s entry point the loop never ran: one reading a hit,
// after the march. In one entry point with the loop it was compiled with the loop -- 1.2 s of
// the owner's sweep document's 2.3, and 35 s of a lattice chair's 46 (`document_cost`,
// 2026-11-26). An entry point of its own is a pipeline of its own, and the driver compiles
// pipelines side by side on the threads that ask for them, so the wait for a first picture is
// the longer of the two rather than their sum.
//
// **It reads what the march read it with.** The point and the place the normal is read are found
// again from the pixel's own ray and the two distances `trace_primary` left, by the arithmetic it
// found them by, as `occlude` finds its point; the field's reading at the hit and whether the ray
// finished on the outline come with them; and the tile's mask is loaded for the pixel as the
// march loaded it, since the normal must fold the bodies the march folded. So the normal is read
// at the place, and with the state, it always was.
//
// **Not always to the last bit.** The driver compiles this entry point's arithmetic apart from
// `march`'s and may round it another way, and a normal that is the direction of a short
// difference shows it: in one of `gpu_matches_cpu`'s 166 scenes -- a cone and its reflection in a
// turned plane, 3.4 m from the eye -- one of the two kept every bit and the other's normals
// turned by a median 0.02 degrees, inside the 0.13 the scene's stood from the field's gradient
// before and after. Every depth and owner there is the same bits, and no other scene's report
// moved (2026-11-27).
//
// The seam scale is written here because the normal is what leaves it (`seam_scale`), over the
// `march` entry's own word for the pixel.
@compute @workgroup_size(8, 8, 1)
fn hit_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = camera.frame.x;
    let height = camera.frame.y;
    // The dispatch covers this band's rows only, and begins at the column `march`'s does.
    let row = gid.y + camera.band.x;
    let column = gid.x + camera.unit.w;
    if column >= width || gid.y >= camera.band.y || row >= height {
        return;
    }
    let pixel = vec2<u32>(column, row);
    let index = row * width + column;
    let found = output[index];
    if found.w < 0.0 || owners[index] == FIELD_PLANE {
        return;
    }
    // A pixel another program's body owns is that program's to read: what is left here for
    // its normal was left by its march, about its field. Every body is this program's where
    // it is the part's one. The subtraction wraps for a body before this program's first,
    // which is then past any count.
    if owners[index] - camera.unit.x >= camera.unit.y {
        return;
    }
    let t = found.w;
    let t_normal = found.x;
    let here = found.y;
    exact_reads = found.z > 0.5;
    load_tile_mask(pixel);
    let ray = primary_ray(camera, pixel);
    let origin = ray.origin;
    let dir = ray.dir;
    // The ray's own origin, not the eye. They are the same point only under perspective; under
    // orthographic each ray starts somewhere different, and taking the eye here sampled the
    // normal up to half a frame away from the surface that was actually hit — the trace was
    // right and the shading was read off somewhere else.
    let p = origin + dir * t;
    // Whichever operand defined the value here owns the normal, exactly as a boolean's does.
    // On the cut face that is the plane, and taking the body's normal there would shade the
    // cap as though it were curved — the giveaway that a section was drawn rather than traced.
    let cut = section_distance(p);
    // Read where the march last stood outside, which for every hit `settle` did not move is the
    // hit itself; see `Settle` for why not on the surface.
    let normal = hit_normal(p, origin + dir * t_normal, cut, here);
    tile_live = false;
    output[index] = vec4<f32>(normal, t);
    let seam = select(1.0, seam_scale, camera.key_light.w >= 0.5);
    extras[index] = pack2x16float(vec2<f32>(seam, 1.0));
}

// **The still tier's reflected march** (backlog item 54; the shading notes, section 15.4): from
// every pixel this band's march hit, one more ray through `march_ray` along the direction the
// traced lobe reflects, and what it finds written for the lighting pass to shade. A dispatch of
// its own after `march` in the same pass, for the reasons `occlude` is one; and over every pixel
// of the band rather than `occlusion_pixels`' quarter, because a mirror reflection is the
// high-frequency thing being judged and a fill would blur exactly that.
//
// A primary march in every respect but its origin: the raw reading as its step, never the
// shading marches' scale (`camera.occlusion.w`), which walks through thin material; the whole
// scene with no tile mask, since a reflected ray goes anywhere; and `scene()`, so a sectioned
// part reflects the cut part and not the whole one. The origin sits `REFLECT_OFFSET` thresholds
// off the surface (`reflect_origin`), and the loop's own refusal does the rest: a reading under
// the threshold whose look-ahead comes back up is the surface the ray is leaving.
//
// `far` is the exit of the scene's sphere where there is one, since a ray that has left the
// sphere can hit nothing after it. A ray that runs out of steps short of that is written as
// exhausted, which the lighting pass shades as a miss and `read_reflections` can count -- the
// one symptom of a budget set too low that does not read as "reflections are missing on this
// scene", which nobody traces back to a constant.
@compute @workgroup_size(8, 8, 1)
fn reflect_march(@builtin(global_invocation_id) gid: vec3<u32>) {
    if camera.reflect.w < 0.5 {
        return;
    }
    let width = camera.frame.x;
    let height = camera.frame.y;
    let row = gid.y + camera.band.x;
    if gid.x >= width || gid.y >= camera.band.y || row >= height {
        return;
    }
    let pixel = vec2<u32>(gid.x, row);
    let index = row * width + gid.x;
    let found = output[index];
    if found.w < 0.0 || owners[index] == FIELD_PLANE {
        reflections[index] = vec4<f32>(0.0, 0.0, 0.0, -3.0);
        return;
    }
    let ray = primary_ray(camera, pixel);
    let p = ray.origin + ray.dir * found.w;
    let n = normalize(found.xyz);
    let dir = reflected_direction(camera, pixel, n, -ray.dir);
    let origin = reflect_origin(camera, p, n);
    var far = camera.lens.z;
    if camera.scene.w > 0.0 {
        let oc = origin - camera.scene.xyz;
        let b = dot(oc, dir);
        let c = dot(oc, oc) - camera.scene.w * camera.scene.w;
        let disc = b * b - c;
        if disc >= 0.0 {
            far = min(far, max(-b + sqrt(disc), 0.0));
        }
    }
    let marched = march_ray(origin, dir, 0.0, far, camera.lens.w, u32(camera.reflect.x), -1.0, -1.0);
    if !marched.hit {
        reflections[index] = vec4<f32>(0.0, 0.0, 0.0, select(-1.0, -2.0, marched.exhausted));
        return;
    }
    // **The reflected hit's normal is `reflect_normals`'s to read, in a dispatch of its own after
    // this one**, as the primary hit's is `hit_normals`'s. What it needs of this march is left
    // where the normal will go, in the order `trace_primary` leaves it: where the march last
    // stood outside, what the field read at the hit, whether the ray finished on the outline,
    // and the depth last, which is what every reader of this buffer tests first.
    reflections[index] = vec4<f32>(marched.t_normal, marched.here, select(0.0, 1.0, exact_reads), marched.t);
}

// **A reflected hit's normal, in a dispatch of its own straight after `reflect_march`.**
//
// For the reason `hit_normals` is one. The normal pass is the composition written out once more,
// and in one entry point with the march's loop the driver compiled the two together, in a time
// that grows faster than the text: the owner's sweep document's reflections took 2.3 s to
// compile as one entry point and take 0.97 as two side by side, and a lattice chair's 55 s and
// 15 (`document_cost`, 2026-11-27). An entry point of its own is a pipeline of its own, compiled
// beside the reflected march on a thread of its own.
//
// The reflected ray is found again from the primary hit as `reflect_march` found it -- the same
// pixel, the same normal read from `output`, the same two functions of the camera -- and the hit
// along it from the two distances the march left. The outline's switch comes with them. No
// tile's mask is loaded, because the reflected march ran with none: a reflected ray goes
// anywhere.
@compute @workgroup_size(8, 8, 1)
fn reflect_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    if camera.reflect.w < 0.5 {
        return;
    }
    let width = camera.frame.x;
    let height = camera.frame.y;
    let row = gid.y + camera.band.x;
    if gid.x >= width || gid.y >= camera.band.y || row >= height {
        return;
    }
    let pixel = vec2<u32>(gid.x, row);
    let index = row * width + gid.x;
    let left = reflections[index];
    // A reflected ray that missed or ran out of steps, or a pixel whose primary ray hit nothing:
    // there is no normal to read, and the word says which already.
    if left.w < 0.0 {
        return;
    }
    let found = output[index];
    let ray = primary_ray(camera, pixel);
    let p = ray.origin + ray.dir * found.w;
    let n = normalize(found.xyz);
    let dir = reflected_direction(camera, pixel, n, -ray.dir);
    let origin = reflect_origin(camera, p, n);
    let t = left.w;
    let t_normal = left.x;
    let here = left.y;
    exact_reads = left.z > 0.5;
    let q = origin + dir * t;
    let cut = section_distance(q);
    let normal = hit_normal(q, origin + dir * t_normal, cut, here);
    reflections[index] = vec4<f32>(normal, t);
}

// **The still tier's occlusion and shadow, at the pixels `occlusion_pixels` names** — every one as
// the viewport draws, or one in four with the lighting pass filling in the rest where it can (loop
// spec P5, built and off until the owner rules on it: see `Occlusion::half_resolution`).
//
// An entry point of its own rather than a branch in `march`, because the saving is not there to
// be had inside one dispatch: the lanes of a wave run in step, and three idle while the fourth
// marched its shadow would wait the whole march for it. Dispatched over the measured pixels alone,
// every lane that runs has work. It also leaves the still's primary march to `march`, a pipeline
// already compiled, and what is compiled here is the composition once -- the occlusion's samples
// and the shadow's steps are turns of one loop, `open_and_lit` -- where the still's own entry
// point used to carry the primary march's six copies besides. That half holds at every pixel
// too: a lattice's still, whose primary rays diverge, no longer holds the occlusion waiting on
// them.
//
// After `march`, in the same pass, so it reads the depth and the normal this band has just written.
// The point is found from them by the arithmetic `trace_primary` found it by: the same ray, the
// same distance along it. The `key_light.w` test is kept rather than assumed, as it was when this
// was the still's march: a still drawn with the light off must read as the draft does.
//
// **And at one in four, a second dispatch decides the other three pixels of each block**: filled
// in by the lighting pass, or marched here as the measured one was. The fill is an interpolation,
// so it is used only where there is something to interpolate between and it agrees: two measured
// pixels or more about the pixel, on its own surface (`one_surface`), whose readings differ by no
// more than `FILL_SPREAD`. Anything else is marched. Without the first condition a pixel with
// none of its own surface beside it -- the last pixel of a silhouette, a strut a pixel or two
// across -- was given a reading of the background or of the body behind: a strut lit as though
// open to the sky, or wearing a shadow cast on something else. Without the second, a strut that
// another strut's shadow crosses a pixel wide had the shadow smeared across its neighbours. A
// lattice of struts 0.8 mm thick at 0.45 mm a pixel finished 8.4 % of its still more than four
// levels from the still measured at every pixel with the fill unconditional, 1.4 % with the first
// condition alone, and 0.03 % with both (`overlay_smoke`). A pixel left to the fill is marked
// `NO_READING`.
//
// **What that costs is why it is off.** A wave pays for the longest march any of its lanes takes,
// and the pixels this marches are scattered along every silhouette, crease and shadow's edge, so
// on the owner's documents nearly every wave that touches the model marches one: a still frame
// came out from 10 % cheaper than every pixel's, where large smooth faces fill the picture, to 8 %
// dearer (`still_cost`).
//
// The second dispatch is this entry point again, three deep, one slice for each of a block's
// unmeasured pixels: left of the measured one, above it, and above and left. `num_workgroups.z`
// is what tells the two apart, so that the composition is compiled into one pipeline rather than
// two, and both run in the one pass the band's timestamps bracket. Left and above, because the
// test reads the measured rows either side of a pixel and the row below an unmeasured one is the
// measured row this thread's block stands on -- the last one this band's march wrote. The band's
// own last row, when it is unmeasured, waits for the next band, whose first measured row lies
// beneath it; that is the row the lighting pass already holds back (`present_rows`). An image's
// last row and column, when they are unmeasured, have nothing measured beyond them, so the second
// dispatch runs one block past the image's edge to give them a thread, which answers for nothing
// else.
@compute @workgroup_size(8, 8, 1)
fn occlude(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    if camera.key_light.w < 0.5 {
        return;
    }
    let measured = occlusion_pixels(camera);
    let stride = measured.stride;
    let width = camera.frame.x;
    let height = camera.frame.y;
    let first = camera.band.x;
    let end = min(first + camera.band.y, height);
    // The band's first row that is measured. A band need not start on one: it starts on a tile
    // row in the viewport, but anywhere for a caller that asks.
    let lead = (measured.offset.y + stride - first % stride) % stride;
    let x = gid.x * stride + measured.offset.x;
    let row = first + lead + gid.y * stride;
    let measuring = groups.z == 1u;
    var at = vec2<u32>(x, row);
    if measuring {
        if x >= width || row >= end {
            return;
        }
    } else {
        // Past the image's edge by more than the one block its last row and column need, or on
        // the next band's first row, whose block is the next band's.
        if x > width || row > end || (row == end && end < height) {
            return;
        }
        let left = (gid.z + 1u) & 1u;
        let up = (gid.z + 1u) >> 1u;
        if left > x || up > row {
            return;
        }
        at = vec2<u32>(x - left, row - up);
        if at.x >= width || at.y >= end {
            return;
        }
    }
    let index = at.y * width + at.x;
    let found = output[index];
    if found.w < 0.0 || owners[index] == FIELD_PLANE {
        return;
    }
    if !measuring && fillable(at, found, measured) {
        extras[index] = pack2x16float(vec2<f32>(NO_READING, NO_READING));
        return;
    }
    let ray = primary_ray(camera, at);
    let p = ray.origin + ray.dir * found.w;
    // What the march left for this pixel: the seam scale, before it is overwritten below.
    let seam = max(unpack2x16float(extras[index]).x, 1.0);
    let read = open_and_lit(
        p,
        found.xyz,
        camera.occlusion.x,
        seam,
        camera.key_light.xyz,
        camera.occlusion.y,
        camera.occlusion.z,
        body_reads_short(owners[index] - camera.unit.x),
    );
    extras[index] = pack2x16float(read);
}

// The steps a floor point's ray may take toward one light. Four times the part's own shadow: a
// floor ray runs the part's whole height beside it, and a field that reads a fifth of the
// distance, as a written one may, used up forty-eight a third of the way up, and everything above
// cast nothing. A ray that ends sooner costs what it did.
const CATCHER_STEPS: u32 = 192u;

// **The shadow catcher's reading, in an entry point of its own** (backlog item 164): at a pixel that
// missed the part and meets the light-and-shadow block's plane, how much of the plane's point
// lights reaches it, marched toward each in turn. The reading goes in that pixel's `extras` word,
// which a miss never used, and the lighting pass darkens the background by it.
//
// **Its own pipeline, made only for a frame that has a catcher.** Marched inside `open_and_lit`'s
// loop it shared that loop's one reading of the field, but the state it carried -- a light, a reach,
// a running sum -- made the occlusion pipeline of a blended chair take twice as long to compile, for
// every document whether it had a light-and-shadow block or not. An entry point of its own is a
// pipeline the driver compiles beside the others, and one nothing asks for is never compiled.
//
// A point light is marched as far as it is, `CATCHER_STEPS` at most, softened as a light the
// catcher's falloff wide would soften it (softness its distance over the falloff, 2 to 128), and
// faded with the distance to what casts it over ten falloffs; the readings are weighed by how much
// of each light reaches the plane, so a light below it or past its reach casts nothing.
//
// **A part that holds a written field shadows the floor only where a ray comes to it.** The
// penumbra is read from the clearance over the distance travelled, which needs a reading that is
// the distance. A written field's is a bound, and can be far under it: a knot written about the
// torus it winds on reads about a millimetre clear all over that torus, and the floor took the
// whole of it for something in the way. So there a ray is shadowed only where the reading says it
// has arrived, and the shadow's soft edge comes from the still's samples instead, each of which
// aims a little differently across the width the penumbra would have had (`catcher_sample`).
fn caught(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let hits_only = part_reads_short();
    let scale = max(camera.occlusion.w, 1.0);
    let base = camera.occlusion.y;
    let start = p + n * (base * 0.004);
    let lights = min(u32(camera.catcher_look.z), 5u);
    var light = 0u;
    var aim = catcher_sample(p, 0u, hits_only);
    var weight = catcher_weight(p, n, 0u);
    var span = catcher_span(start, aim, base * 0.004, hits_only);
    var lit = 1.0;
    var nearest = 0.0;
    var steps = 0u;
    var t = span.x;
    var lit_sum = 0.0;
    var weight_sum = 0.0;
    for (var i = 0u; i < lights * CATCHER_STEPS; i = i + 1u) {
        // Past the stretch the part can shade, which is at once where it can shade none of it,
        // this light is done with no reading taken.
        var done = t > span.y;
        var d = 0.0;
        if !done {
            d = scene(start + aim.xyz * t);
            var ratio = catcher_softness(aim.w) * d * scale / t;
            if hits_only {
                ratio = select(1.0, 0.0, d * scale <= base * 0.0005);
            }
            if ratio < lit {
                lit = ratio;
                nearest = t;
            }
            steps = steps + 1u;
            done = lit < 0.005 || steps >= CATCHER_STEPS;
        }
        if done {
            let fade = 1.0 / (1.0 + pow(nearest / (10.0 * camera.catcher_look.y), 2.0));
            lit_sum = lit_sum + weight * (1.0 - (1.0 - clamp(lit, 0.0, 1.0)) * fade);
            weight_sum = weight_sum + weight;
            light = light + 1u;
            if light >= lights {
                break;
            }
            aim = catcher_sample(p, light, hits_only);
            weight = catcher_weight(p, n, light);
            span = catcher_span(start, aim, base * 0.004, hits_only);
            lit = 1.0;
            nearest = 0.0;
            steps = 0u;
            t = span.x;
            continue;
        }
        t = t + clamp(d, base * 0.002, base * 0.08);
    }
    return select(1.0, lit_sum / weight_sum, weight_sum > 0.0);
}

// **The stretch of a ray from the plane toward a light in which the part can shade it**: `x` where
// it begins and `y` where it ends, along the ray from `start`; begun past its end where there is
// none. `near` is where a ray with no such stretch to find begins, and `aim.w` where it ends.
//
// A reading darkens the plane only where it is under the distance travelled over the softness,
// and nothing drawn is nearer a point than the sphere every surface lies inside (`camera.scene`).
// So the part can shade a ray only where the ray is within its own length over the softness of
// that sphere, which is between the two roots of a quadratic; and where the shadow is had from
// hits alone, only inside the sphere. The floor fills the picture to its edge and the part's
// shadow is a patch of it: marched whole, every pixel of the floor read the field a hundred and
// ninety-two times toward a light it had a clear sight of, and the floor under a lattice cost
// the card eight times what the lattice did. A scene with no sphere is marched whole, as it was.
fn catcher_span(start: vec3<f32>, aim: vec4<f32>, near: f32, hits_only: bool) -> vec2<f32> {
    if camera.scene.w <= 0.0 {
        return vec2<f32>(near, aim.w);
    }
    // A little outside the sphere, for a surface that lies on it.
    let radius = camera.scene.w * 1.002 + camera.occlusion.y * 0.001;
    let widens = select(1.0 / catcher_softness(aim.w), 0.0, hits_only);
    let off = start - camera.scene.xyz;
    let a = 1.0 - widens * widens;
    let b = dot(off, aim.xyz) - radius * widens;
    let c = dot(off, off) - radius * radius;
    let disc = b * b - a * c;
    if disc < 0.0 {
        return vec2<f32>(1.0, 0.0);
    }
    let root = sqrt(disc);
    return vec2<f32>(max(near, (-b - root) / a), min(aim.w, (-b + root) / a));
}

// How hard the catcher's shadow is from a light `far` away: the light the falloff wide.
fn catcher_softness(far: f32) -> f32 {
    return clamp(far / camera.catcher_look.y, 2.0, 128.0);
}

// The aim toward light `i`: at the light, or, where the soft edge is had from samples, at a place
// across it that moves with the still's frame. The two steps are of a sequence that covers the
// disc however few frames the still averages.
fn catcher_sample(p: vec3<f32>, i: u32, spread: bool) -> vec4<f32> {
    let aim = catcher_aim(p, i);
    if !spread {
        return aim;
    }
    let frame = max(camera.jitter.w, 0.0);
    let out = sqrt(fract(0.5 + frame * 0.7548777)) / catcher_softness(aim.w);
    let turn = 6.2831853 * fract(0.5 + frame * 0.5698403);
    let side = normalize(cross(aim.xyz, select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(aim.z) > 0.9)));
    let up = cross(aim.xyz, side);
    return vec4<f32>(normalize(aim.xyz + (side * cos(turn) + up * sin(turn)) * out), aim.w);
}

// Which way the catcher's light `i` is from `p`, and how far: xyz the unit direction, w the
// distance, which is as far as its shadow is marched.
fn catcher_aim(p: vec3<f32>, i: u32) -> vec4<f32> {
    let to = camera.catcher_lights[2u * i].xyz - p;
    let far = max(length(to), 1e-6);
    return vec4<f32>(to / far, far);
}

// How much of the catcher's light `i` reaches the plane at `p`: its brightness, as much as faces
// the plane, dimmed to nothing at its reach as the lighting pass dims it.
fn catcher_weight(p: vec3<f32>, n: vec3<f32>, i: u32) -> f32 {
    let at = camera.catcher_lights[2u * i];
    let to = at.xyz - p;
    let far = max(length(to), 1e-6);
    var dim = 1.0;
    if at.w > 0.0 {
        let r = far / at.w;
        dim = clamp(1.0 - r * r, 0.0, 1.0);
        dim = dim * dim;
    }
    return camera.catcher_lights[2u * i + 1u].x * max(dot(n, to / far), 0.0) * dim;
}

// Every pixel of the band that missed the part and meets the catcher, after `occlude`, which
// leaves a miss alone.
@compute @workgroup_size(8, 8, 1)
fn catch_shadows(@builtin(global_invocation_id) gid: vec3<u32>) {
    if camera.key_light.w < 0.5 || camera.catcher_look.w < 0.5 {
        return;
    }
    let width = camera.frame.x;
    let row = camera.band.x + gid.y;
    if gid.x >= width || row >= min(camera.band.x + camera.band.y, camera.frame.y) {
        return;
    }
    let at = vec2<u32>(gid.x, row);
    let index = row * width + gid.x;
    if output[index].w >= 0.0 {
        return;
    }
    let ray = primary_ray(camera, at);
    let distance = catcher_distance(camera, ray);
    if distance < 0.0 {
        return;
    }
    let p = ray.origin + ray.dir * distance;
    extras[index] = pack2x16float(vec2<f32>(1.0, caught(p, camera.catcher.xyz)));
}

// How far apart, in either half, the measured readings about a pixel may be for the lighting pass
// to fill it with their mean rather than have it marched. A fill between two readings that differ
// by this is off by about half of it at most where the light varies smoothly between them, and a
// still is filled in at three frames of four.
const FILL_SPREAD: f32 = 1.0 / 32.0;

// Whether the lighting pass may fill in the unmeasured pixel `q`, whose G-buffer word is `found`:
// whether two or more of the measured pixels about it lie on its own surface, and their readings
// agree. The surface is judged by the test the fill makes, from the same numbers -- see
// `one_surface` -- so that what is left to the fill is what the fill will use.
fn fillable(q: vec2<u32>, found: vec4<f32>, measured: OcclusionPixels) -> bool {
    let width = camera.frame.x;
    let ray = primary_ray(camera, q);
    let p = ray.origin + ray.dir * found.w;
    let n = normalize(found.xyz);
    let reach = pixel_footprint(camera, found.w);
    let across = bracket(q.x, measured.offset.x, width);
    let down = bracket(q.y, measured.offset.y, camera.frame.y);
    var low = vec2<f32>(1.0);
    var high = vec2<f32>(0.0);
    var count = 0u;
    for (var j = 0u; j < down.z; j = j + 1u) {
        let y = select(down.x, down.y, j == 1u);
        for (var i = 0u; i < across.z; i = i + 1u) {
            let x = select(across.x, across.y, i == 1u);
            let at = y * width + x;
            let near = output[at];
            if one_surface(plane_gap(camera, p, n, vec2<u32>(x, y), near), reach, n, near) {
                let value = unpack2x16float(extras[at]);
                low = min(low, value);
                high = max(high, value);
                count = count + 1u;
            }
        }
    }
    return count >= 2u && all(high - low <= vec2<f32>(FILL_SPREAD));
}

// Shading comes from `field_normal`, generated alongside `field`, which carries each leaf's
// own normal through the composition rather than recovering one by differencing.
//
// Differencing was what made a traced surface look tessellated. It recovers whatever the
// sampling underneath made piecewise-constant -- the bake's grid cells, and beneath them the
// triangulation a cage field is built on -- and measured 4.56 degrees off the true normal at
// this viewport's settings, against 1.48 degrees for faceting already judged visible. The
// carried normal measures 0.03. See `bake_normal_accuracy`.
