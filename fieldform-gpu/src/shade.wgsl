// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
// The lighting pass: from the march's normal, depth and owner to a displayed colour.
//
// Deferred, as the shading spec §3 asks: the geometry pass wrote a lean G-buffer — a normal,
// a depth and a body index per pixel — and this one full-screen pass turns it into light. It
// knows nothing about the field. Whatever traces the surface, this shades it, and every line
// here survives a change to what does the tracing.
//
// # What it evaluates
//
// The glTF metallic-roughness model — Cook-Torrance with a GGX distribution, height-correlated
// Smith visibility and Schlick Fresnel over a Lambert diffuse — under image-based lighting
// (the split-sum approximation: a roughness-prefiltered environment for the specular reflection,
// an irradiance map for the diffuse, and the BRDF's own integral tabulated) plus three analytic
// lights for the highlights a studio dome alone will not place. On top, for car paint, a clear
// coat with its own roughness and Fresnel over an attenuated base whose flakes are a normal map,
// and for brushed metal an anisotropic distribution stretched along the brush direction.
//
// # Where the forms come from
//
// The equations follow Google Filament's (https://google.github.io/filament/Filament.html),
// Apache-2.0, ported from the published forms rather than by copying its code — with two
// exceptions carried over as written, and credited here: the `f0_clear_coat_to_surface`
// polynomial, and the clear-coat layering of `evaluateClearCoatIBL` / `clearCoatLobe`. Filament
// was chosen because it is a proven, documented, shipping model whose car paint is the look the
// owner judges this viewport by; the first version of the coat here had its own arithmetic, and
// got the coat's Fresnel in twice.
//
// # Colour
//
// Everything is linear until the very end. The result is accumulated in a linear buffer,
// tonemapped with AgX — which keeps saturated paint from going to a flat wash where other
// curves do — and only then encoded for display and written to the 8-bit texture egui shows.

struct Shading {
    // rgb: base colour, linear light.  w: metallic.
    base: vec4<f32>,
    // x: roughness  y: clearcoat  z: clearcoat roughness  w: anisotropy
    surface: vec4<f32>,
    // x: flake  y: exposure  z: environment intensity  w: unused
    look: vec4<f32>,
    // Directional lights: xyz is the unit direction *toward* the light, w its intensity. The
    // first is the key, and the only one the march shadowed.
    light_dirs: array<vec4<f32>, 3>,
    light_colors: array<vec4<f32>, 3>,
    // rgb: what a miss shows, linear.
    background: vec4<f32>,
    // rgb: the selection outline, display-encoded — it is interface, not light, and is drawn
    // over the tonemapped image so exposure never dims it. w: one where the background falls
    // off from a pool of light (`backdrop_gain`).
    outline: vec4<f32>,
    // x: the selected body, or 0xffffffff.  y: frames already accumulated into `hdr`.
    // z: the outline's radius in texels of this frame.
    frame: vec4<u32>,
    // The surface reads: x how many bodies are painted (`paints`, at most `MAX_PAINTS`).
    paint_count: vec4<u32>,
    // x: a line's width, texels.
    paint_look: vec4<f32>,
    // The curvature colour scale, display values, from the scale's negative end to its positive
    // end at equal steps -- the same table the legend is drawn from.
    ramp: array<vec4<f32>, 5>,
    paints: array<Paint, 8>,
    // The light-and-shadow block's point lights, two rows each: xyz where it is and w how far it
    // reaches (nought, no dimming), then rgb its radiance. `paint_count.y` says how many.
    points: array<vec4<f32>, 10>,
    // A grid behind the part (`FloorGrid`): a point of its plane and, in w, the pitch, nought for
    // none; then its two axes, whose w are the distances from the eye the lines fade between.
    grid: array<vec4<f32>, 3>,
}

// One body painted with a read in place of its light, or tinted over it by a draft read. See
// `Paint` in shading.rs for what each kind puts where.
struct Paint {
    // x: the kind -- 1 isophotes, 2 highlight lines, 3 curvature colour, 4 draft  y: the body, as
    // the owners buffer numbers it  z: the curvature measure -- 0 Gaussian, 1 mean, 2 maximum,
    // 3 minimum
    head: vec4<u32>,
    // xyz: the isophote direction, the way toward the highlight lights' plane, or the unit pull.
    dir: vec4<f32>,
    // x: isophote lines over the half-turn, the curvature at the scale's ends (1/mm), or the
    // draft a face needs (degrees)  y: the draft's blur either side of it, degrees
    // z: the surface's grey, or the draft tint's opacity  w: the lines' grey -- display values,
    // a read being painted
    params: vec4<f32>,
    // xyz: the unit direction across the lights, in their plane, or the draft's colour for a
    // face with enough  w: the lights' spacing, mm.
    across: vec4<f32>,
    // xyz: a point on the lights' plane, where the distance across is nought, or the draft's
    // colour for a face without enough.
    origin: vec4<f32>,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> shading: Shading;
// The march's output: xyz normal, w depth (negative where nothing was hit).
@group(0) @binding(2) var<storage, read> gbuffer: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> owners: array<u32>;
// Occlusion and shadow, packed as two halves. See `march.wgsl`. Measured, on a still at one in
// four, at the pixels `occlusion_pixels` names and at those that cannot be filled in from them;
// the rest hold `NO_READING`, and are filled in here -- see `measured_light`.
@group(0) @binding(4) var<storage, read> extras: array<u32>;
// The linear image, averaged over the frames of a still, with the selection outline's coverage
// in its alpha. A buffer rather than a texture because it is read and written in one pass,
// which a 16-bit float storage texture cannot be without an optional feature.
@group(0) @binding(5) var<storage, read_write> hdr: array<vec4<f32>>;
// What is shown: display-encoded, 8 bits a channel, in a plain (not sRGB) texture. egui passes
// texture samples through to the screen as they are, so the encoding has to happen here and
// the texture must not be one the sampler would decode — see `FrameTargets` in `shading.rs`.
@group(0) @binding(6) var present: texture_storage_2d<rgba8unorm, write>;
// The still's reflected hits (item 54), as `march.wgsl` wrote them: the hit's normal and its
// distance along the reflected ray, negative where there is nothing to shade. Read only when the
// camera says a reflected march ran this frame; otherwise sixteen bytes nothing touches.
@group(0) @binding(7) var<storage, read> reflections: array<vec4<f32>>;

// The environment, prepared on the CPU — see `environment.rs`.
@group(1) @binding(0) var specular_map: texture_cube<f32>;
@group(1) @binding(1) var irradiance_map: texture_cube<f32>;
// x: scale on F0, y: bias, indexed by (n·v, roughness).
@group(1) @binding(2) var brdf_lut: texture_2d<f32>;
@group(1) @binding(3) var env_sampler: sampler;
// The flake normal map and its repeating sampler — see `flake.rs`.
@group(1) @binding(4) var flake_map: texture_2d<f32>;
@group(1) @binding(5) var flake_sampler: sampler;
// A room the same all the way round, by elevation: a column per elevation from straight down to
// straight up, a row per roughness from a mirror to 1, and the irradiance as one row. Read in
// place of both cubes when it is more than a single texel -- which says the room is one, so the
// bind group answers for itself and no flag rides along in the uniform.
@group(1) @binding(6) var elevation_specular: texture_2d<f32>;
@group(1) @binding(7) var elevation_irradiance: texture_2d<f32>;

const PI: f32 = 3.14159265359;
// The roughness a mirror is clamped up to for the lamps: below this the GGX lobe is narrower
// than a pixel and every highlight becomes a single flickering texel.
const MIN_ROUGHNESS: f32 = 0.045;
// The fraction of the prefiltered chain's top level a perceptual roughness of 1 maps to; set
// by the number of levels the environment was baked with.
const SPECULAR_LEVELS: f32 = 6.0;
// The flake map's world size and encoding, matching `flake.rs`.
const FLAKE_TILE_MM: f32 = 16.0;
const FLAKE_TILT_RANGE: f32 = 0.5;

fn d_ggx(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

fn v_smith_correlated(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let ggx_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let ggx_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(ggx_v + ggx_l, 1e-7);
}

fn f_schlick(f0: vec3<f32>, v_dot_h: f32) -> vec3<f32> {
    let f = pow(1.0 - v_dot_h, 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * f;
}

fn f_schlick_scalar(f0: f32, v_dot_h: f32) -> f32 {
    return f0 + (1.0 - f0) * pow(1.0 - v_dot_h, 5.0);
}

// Anisotropic GGX (Burley 2012), with the lobe's two widths along the tangent and bitangent.
fn d_ggx_anisotropic(at: f32, ab: f32, t_dot_h: f32, b_dot_h: f32, n_dot_h: f32) -> f32 {
    let a2 = at * ab;
    let d = vec3<f32>(ab * t_dot_h, at * b_dot_h, a2 * n_dot_h);
    let d2 = dot(d, d);
    let b2 = a2 / max(d2, 1e-7);
    return a2 * b2 * b2 / PI;
}

fn v_smith_anisotropic(
    at: f32, ab: f32,
    t_dot_v: f32, b_dot_v: f32, t_dot_l: f32, b_dot_l: f32,
    n_dot_v: f32, n_dot_l: f32,
) -> f32 {
    let lambda_v = n_dot_l * length(vec3<f32>(at * t_dot_v, ab * b_dot_v, n_dot_v));
    let lambda_l = n_dot_v * length(vec3<f32>(at * t_dot_l, ab * b_dot_l, n_dot_l));
    return 0.5 / max(lambda_v + lambda_l, 1e-7);
}

// Kelemen's visibility for the clear coat: a thin, smooth layer where the full Smith term is
// not worth its cost. Filament's `visibilityClearCoat`.
fn v_kelemen(l_dot_h: f32) -> f32 {
    return 0.25 / max(l_dot_h * l_dot_h, 1e-4);
}

// The base layer's reflectance once it sits under a coat of IOR 1.5 rather than under air —
// Filament's `f0ClearCoatToSurface`, carried over as written.
fn f0_clear_coat_to_surface(f0: vec3<f32>) -> vec3<f32> {
    return clamp(
        f0 * (f0 * (0.941892 - 0.263008 * f0) + 0.346479) - 0.0285998,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

// The base layer's normal under a flaked paint: the flake normal map, as Filament and other renderers
// lay one on the base of a car paint while the coat keeps the geometric normal.
//
// Sampled on the three world planes and blended by the normal, since a field carries no UVs to
// lay a texture along. The level is chosen from the pixel's footprint, so the map's own mips do
// the fading with distance — averaged over a pixel the tilts cancel — and distant paint is a
// smooth sheen while near paint sparkles, with no distance logic here.
fn flaked_normal(n: vec3<f32>, p: vec3<f32>, footprint: f32, strength: f32) -> vec3<f32> {
    let size = f32(textureDimensions(flake_map, 0).x);
    let texel = FLAKE_TILE_MM / size;
    let level = log2(max(footprint / texel, 1.0));
    let scale = 1.0 / FLAKE_TILE_MM;
    var w = pow(abs(n), vec3<f32>(4.0));
    w = w / max(w.x + w.y + w.z, 1e-6);
    // Each plane's map gives a tilt along that plane's own two axes.
    let ox = (textureSampleLevel(flake_map, flake_sampler, p.yz * scale, level).xy * 2.0 - 1.0)
        * FLAKE_TILT_RANGE;
    let oy = (textureSampleLevel(flake_map, flake_sampler, p.zx * scale, level).xy * 2.0 - 1.0)
        * FLAKE_TILT_RANGE;
    let oz = (textureSampleLevel(flake_map, flake_sampler, p.xy * scale, level).xy * 2.0 - 1.0)
        * FLAKE_TILT_RANGE;
    let tilt = w.x * vec3<f32>(0.0, ox.x, ox.y)
        + w.y * vec3<f32>(oy.y, 0.0, oy.x)
        + w.z * vec3<f32>(oz.x, oz.y, 0.0);
    // Only the part across the normal turns it; the rest would stretch it.
    let across = tilt - n * dot(tilt, n);
    return normalize(n + across * strength);
}

// The direction machining marks run in at `n`: world Z projected onto the surface, since a
// turned or milled part's marks follow its axis and a field carries no UVs to say otherwise.
fn brush_tangent(n: vec3<f32>) -> vec3<f32> {
    var reference = vec3<f32>(0.0, 0.0, 1.0);
    if abs(n.z) > 0.99 {
        reference = vec3<f32>(1.0, 0.0, 0.0);
    }
    return normalize(reference - n * dot(reference, n));
}

// Where elevation `z` (the sine of it) falls along a table `columns` wide, whose first and last
// columns stand for straight down and straight up: texel centres, so the sampler's own linear
// filter is the interpolation between two columns' elevations.
fn elevation_u(z: f32, columns: u32) -> f32 {
    let e = asin(clamp(z, -1.0, 1.0));
    let w = f32(columns);
    return ((e / PI + 0.5) * (w - 1.0) + 0.5) / w;
}

fn sample_specular(direction: vec3<f32>, roughness: f32) -> vec3<f32> {
    let table = textureDimensions(elevation_specular, 0);
    if table.x > 1u {
        let rows = f32(table.y);
        let v = (clamp(roughness, 0.0, 1.0) * (rows - 1.0) + 0.5) / rows;
        let u = elevation_u(normalize(direction).z, table.x);
        return textureSampleLevel(elevation_specular, env_sampler, vec2<f32>(u, v), 0.0).rgb;
    }
    let level = roughness * (SPECULAR_LEVELS - 1.0);
    return textureSampleLevel(specular_map, env_sampler, direction, level).rgb;
}

fn sample_irradiance(n: vec3<f32>) -> vec3<f32> {
    let columns = textureDimensions(elevation_irradiance, 0).x;
    if columns > 1u {
        let u = elevation_u(n.z, columns);
        return textureSampleLevel(elevation_irradiance, env_sampler, vec2<f32>(u, 0.5), 0.0).rgb;
    }
    return textureSampleLevel(irradiance_map, env_sampler, n, 0.0).rgb;
}

fn sample_brdf(n_dot_v: f32, roughness: f32) -> vec2<f32> {
    return textureSampleLevel(brdf_lut, env_sampler, vec2<f32>(n_dot_v, roughness), 0.0).rg;
}

struct Surface {
    p: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    open: f32,
    lit: f32,
    footprint: f32,
    // What a reflected ray from this surface found, shaded, and how much of it replaces the
    // prefiltered environment sample in the traced lobe (item 54): nought where nothing was
    // traced or nothing was hit, which leaves `shade_surface`'s own sample standing exactly.
    traced: vec3<f32>,
    traced_w: f32,
}

fn shade_surface(s: Surface) -> vec3<f32> {
    let base = shading.base.rgb;
    let metallic = shading.base.w;
    let clearcoat = shading.surface.y;
    let anisotropy = shading.surface.w;
    let flake = shading.look.x;
    let env_intensity = shading.look.z;

    // The coat's roughness as typed for the environment lookup, floored for the lamps.
    let ibl_clearcoat_roughness = clamp(shading.surface.z, 0.0, 1.0);
    let clearcoat_roughness = max(ibl_clearcoat_roughness, MIN_ROUGHNESS);

    // Under a coat the base is at least as rough as the coat: light reaching it has already been
    // scattered once on the way in. Filament's own comment calls this "a hack that will do".
    var perceptual = clamp(shading.surface.x, 0.0, 1.0);
    if clearcoat > 0.0 {
        perceptual = mix(perceptual, max(perceptual, ibl_clearcoat_roughness), clearcoat);
    }
    let ibl_roughness = perceptual;
    let roughness = max(perceptual, MIN_ROUGHNESS);
    let alpha = roughness * roughness;

    var f0 = mix(vec3<f32>(0.04), base, metallic);
    if clearcoat > 0.0 {
        // The base now meets lacquer rather than air, which lowers its reflectance.
        f0 = mix(f0, f0_clear_coat_to_surface(f0), clearcoat);
    }
    let diffuse_color = base * (1.0 - metallic);

    // The geometric normal shades the clearcoat; the base sees the flakes. Nothing about the
    // coat is perturbed — that is the whole look of the material, a smooth lacquer over a
    // glittering base.
    let n_coat = s.n;
    var n = s.n;
    if flake > 0.0 {
        n = flaked_normal(s.n, s.p, s.footprint, flake);
    }
    let v = s.v;
    let n_dot_v = max(dot(n, v), 1e-4);

    // Anisotropy: the highlight stretches along the brush, and the environment reflection
    // bends with it (Filament's bent-normal approximation).
    let tangent = brush_tangent(n);
    let bitangent = cross(n, tangent);
    let at = max(alpha * (1.0 + anisotropy), 1e-3);
    let ab = max(alpha * (1.0 - anisotropy), 1e-3);
    var reflected = reflect(-v, n);
    if abs(anisotropy) > 0.0 {
        var along = tangent;
        if anisotropy >= 0.0 {
            along = bitangent;
        }
        let aniso_tangent = cross(along, v);
        let aniso_normal = cross(aniso_tangent, along);
        let bent = normalize(mix(n, aniso_normal, abs(anisotropy)));
        reflected = reflect(-v, bent);
    }

    // Split-sum image-based lighting. `e` is the lobe's directional albedo, which the diffuse
    // gives up so the two sum to at most one; the energy the single-scatter table loses to
    // multiple bounces is put back for rough metals (Filament's compensation term), without
    // which a rough aluminium darkens toward grey as its roughness rises.
    let dfg = sample_brdf(n_dot_v, ibl_roughness);
    let e = f0 * dfg.x + vec3<f32>(dfg.y);
    let energy_compensation = 1.0 + f0 * (1.0 / max(dfg.x + dfg.y, 1e-4) - 1.0);
    let irradiance = sample_irradiance(n);
    var prefiltered = sample_specular(reflected, ibl_roughness);
    // **Substituted, never added** (the shading notes, section 15.5): the traced radiance stands
    // in for the environment this lobe would otherwise reflect, by the weight the camera chose.
    // Added on top, it would count the environment twice and make every reflective part too
    // bright by an amount that looks plausible. A branch rather than a mix by nought, so a frame
    // with nothing traced is the same bytes it was before this existed.
    if s.traced_w > 0.0 && camera.reflect.w == 1.0 {
        prefiltered = mix(prefiltered, s.traced, s.traced_w);
    }
    let specular_ibl = prefiltered * e * energy_compensation;
    let diffuse_ibl = irradiance * diffuse_color * (vec3<f32>(1.0) - e);
    var color = (diffuse_ibl + specular_ibl) * (env_intensity * s.open);

    // The analytic lights. Only the key was shadow-marched; the fill and rim are the soft
    // wrap-around light a studio has, and a hard shadow from either would read as a second sun.
    // After the three, the light-and-shadow block's point lights, lit by the same lobe: toward
    // the light from this point, dimming smoothly to nothing at its reach.
    let lights = 3u + min(shading.paint_count.y, 5u);
    for (var i = 0u; i < lights; i = i + 1u) {
        var l = vec3<f32>(0.0, 0.0, 1.0);
        var radiance = vec3<f32>(0.0);
        if i < 3u {
            l = shading.light_dirs[i].xyz;
            radiance = shading.light_colors[i].rgb * shading.light_dirs[i].w;
        } else {
            let at = shading.points[2u * (i - 3u)];
            let to = at.xyz - s.p;
            let far = length(to);
            if far <= 0.0 {
                continue;
            }
            l = to / far;
            var dim = 1.0;
            if at.w > 0.0 {
                let r = far / at.w;
                dim = clamp(1.0 - r * r, 0.0, 1.0);
                dim = dim * dim;
            }
            radiance = shading.points[2u * (i - 3u) + 1u].rgb * dim;
        }
        let n_dot_l = dot(n, l);
        if n_dot_l <= 0.0 {
            continue;
        }
        let h = normalize(v + l);
        let n_dot_h = max(dot(n, h), 0.0);
        let l_dot_h = max(dot(l, h), 0.0);
        var d = 0.0;
        var vis = 0.0;
        if abs(anisotropy) > 0.0 {
            d = d_ggx_anisotropic(at, ab, dot(tangent, h), dot(bitangent, h), n_dot_h);
            vis = v_smith_anisotropic(
                at, ab,
                dot(tangent, v), dot(bitangent, v), dot(tangent, l), dot(bitangent, l),
                n_dot_v, n_dot_l,
            );
        } else {
            d = d_ggx(n_dot_h, alpha);
            vis = v_smith_correlated(n_dot_v, n_dot_l, alpha);
        }
        let f = f_schlick(f0, l_dot_h);
        let specular = d * vis * f * energy_compensation;
        let diffuse = diffuse_color / PI;
        var lobe = (diffuse + specular) * n_dot_l;

        if clearcoat > 0.0 {
            // Filament's `clearCoatLobe`: the lacquer's own highlight on the geometric normal,
            // and its Fresnel taking that much away from what is under it.
            let coat_alpha = clearcoat_roughness * clearcoat_roughness;
            let coat_n_dot_h = max(dot(n_coat, h), 0.0);
            let coat_n_dot_l = max(dot(n_coat, l), 0.0);
            let fc = f_schlick_scalar(0.04, l_dot_h) * clearcoat;
            let coat = d_ggx(coat_n_dot_h, coat_alpha) * v_kelemen(l_dot_h) * fc;
            lobe = lobe * (1.0 - fc) + vec3<f32>(coat * coat_n_dot_l);
        }
        var reaching = 1.0;
        if i == 0u {
            reaching = s.lit;
        }
        color = color + lobe * radiance * reaching;
    }

    if clearcoat > 0.0 {
        // Filament's `evaluateClearCoatIBL`: the coat's Fresnel attenuates everything beneath
        // it, and the coat's own reflection is the prefiltered environment weighted by that
        // Fresnel alone. Not by the BRDF table as well — that counted the Fresnel twice, and
        // left the coat forty times too dim head-on, so what showed as its reflection was the
        // flaked base underneath.
        let coat_n_dot_v = max(dot(n_coat, v), 1e-4);
        let fc = f_schlick_scalar(0.04, coat_n_dot_v) * clearcoat;
        let coat_reflected = reflect(-v, n_coat);
        var coat_ibl = sample_specular(coat_reflected, ibl_clearcoat_roughness);
        // Under a coat it is the coat's lobe that is traced (item 54); the base's attenuation by
        // the coat's Fresnel is untouched.
        if s.traced_w > 0.0 && camera.reflect.w == 2.0 {
            coat_ibl = mix(coat_ibl, s.traced, s.traced_w);
        }
        color = color * (1.0 - fc) + coat_ibl * (fc * env_intensity * s.open);
    }

    return color;
}

// AgX, in the minimal form: an inset toward the primaries, a log encoding over the
// curve's 16.5 stops, a sixth-order fit of its sigmoid, and the inverse inset. Chosen over ACES
// because it desaturates highlights less objectionably on saturated paint, which is the case
// this viewport is judged on (the shading spec §6.4). Returns linear light for the display's
// own transfer function to encode.
fn agx(color: vec3<f32>) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var x = inset * max(color, vec3<f32>(1e-10));
    x = clamp(log2(x), vec3<f32>(min_ev), vec3<f32>(max_ev));
    x = (x - min_ev) / (max_ev - min_ev);
    let x2 = x * x;
    let x4 = x2 * x2;
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2
        + 0.1191 * x - 0.00232;
    x = outset * x;
    // The curve's output is encoded with a 2.2 power; take it back to linear so the exact sRGB
    // transfer can be applied on store.
    return pow(max(x, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn encode_srgb(linear: vec3<f32>) -> vec3<f32> {
    let c = clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = c * 12.92;
    let high = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, low, c <= vec3<f32>(0.0031308));
}

// The light a displayed colour stands for.
fn decode_srgb(shown: vec3<f32>) -> vec3<f32> {
    let low = shown / 12.92;
    let high = pow((shown + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, shown <= vec3<f32>(0.04045));
}

// Whether this pixel is on the selection's outline: not of the selected body itself, but
// within the outline's radius of a pixel that is. Drawn outside the body rather than as a tint
// on it, so every pixel of a selected body keeps its own colour and a material can be judged
// while it is selected — which a yellow tint made impossible. Its silhouette against the
// background and its edges against other bodies both count, because both are where it ends.
//
// The cost is a few reads of the owner buffer per pixel and nothing of the field: for a radius
// of two, twenty-one 4-byte reads, against the hundreds of field evaluations the march spent.
fn selection_edge(pixel: vec2<u32>, owner: u32) -> f32 {
    let selected = shading.frame.x;
    if selected == 0xffffffffu || owner == selected {
        return 0.0;
    }
    let radius = i32(shading.frame.z);
    let width = i32(camera.frame.x);
    let height = i32(camera.frame.y);
    for (var dy = -radius; dy <= radius; dy = dy + 1) {
        for (var dx = -radius; dx <= radius; dx = dx + 1) {
            if dx * dx + dy * dy > radius * radius {
                continue;
            }
            let x = i32(pixel.x) + dx;
            let y = i32(pixel.y) + dy;
            if x < 0 || y < 0 || x >= width || y >= height {
                continue;
            }
            if owners[u32(y * width + x)] == selected {
                return 1.0;
            }
        }
    }
    return 0.0;
}

// The draft read, as surface-analysis tools evaluate it: a face's angle from vertical along the
// pull, against the angle it needs to leave the mould. A face with enough draft is one colour; one
// without -- vertical, or undercut -- is the other; and the line between is blurred over a
// tolerance either side of the angle, so on a curved face it is a soft band rather than a contour
// that would read as a crease in the surface. The other mould half is the same read with the pull
// reversed. Read `e` of the table, which is a draft read.
fn draft_tint(n: vec3<f32>, e: u32) -> vec3<f32> {
    let read = shading.paints[e];
    let draft = degrees(asin(clamp(dot(n, read.dir.xyz), -1.0, 1.0)));
    let angle = read.params.x;
    let tolerance = max(read.params.y, 0.01);
    let enough = smoothstep(angle - tolerance, angle + tolerance, draft);
    return mix(read.origin.rgb, read.across.rgb, enough);
}

// A field plane's two sides, display values: the part's inside warm and the space about it cool,
// which is the pair every reader of a signed value already expects, and far enough apart in
// lightness to tell by that alone.
const FIELD_INSIDE: vec3<f32> = vec3<f32>(0.93, 0.58, 0.26);
const FIELD_OUTSIDE: vec3<f32> = vec3<f32>(0.30, 0.55, 0.86);

// A section's field plane at one pixel: the field's reading there as bands.
//
// **Bands of the reading, not of distance**, which is the point of looking: a band is
// `Camera.forward.w` millimetres of whatever the field says, so where the field is a true
// distance the bands are evenly that far apart, and where a body's value is divided to stay a
// lower bound they stand further apart by the divisor -- the understatement, seen. Alternate
// bands are a shade apart, every band has a line and every fifth a heavier one, and nought, the
// surface, is white.
//
// The lines are a pixel or two wide whatever the view, from how fast the reading changes between
// this pixel and its neighbours on the plane; where bands crowd to under a few pixels the lines
// fade out and leave the shades, rather than turning to noise.
fn field_slice(pixel: vec2<u32>, index: u32, g: vec4<f32>) -> vec3<f32> {
    let width = camera.frame.x;
    let height = camera.frame.y;
    let value = g.x;
    var across = 0.0;
    var down = 0.0;
    if pixel.x + 1u < width && owners[index + 1u] == FIELD_PLANE {
        across = gbuffer[index + 1u].x - value;
    } else if pixel.x > 0u && owners[index - 1u] == FIELD_PLANE {
        across = value - gbuffer[index - 1u].x;
    }
    if pixel.y + 1u < height && owners[index + width] == FIELD_PLANE {
        down = gbuffer[index + width].x - value;
    } else if pixel.y > 0u && owners[index - width] == FIELD_PLANE {
        down = value - gbuffer[index - width].x;
    }
    return field_paint(value, across, down);
}

// The colour of a field plane where it reads `value`, which rises `across` and `down` to the
// next pixel each way: warm inside and cool outside, a line at every band and a heavier one every
// fifth, the surface white.
fn field_paint(value: f32, across: f32, down: f32) -> vec3<f32> {
    let spacing = max(camera.forward.w, 1e-6);
    // Millimetres of reading a pixel, and so pixels a band.
    let rate = max(length(vec2<f32>(across, down)), spacing * 1e-4);
    let bands = value / spacing;
    let band = floor(bands);
    let odd = band - 2.0 * floor(band * 0.5) > 0.5;
    // Every other band a shade darker, evened out where the bands come too close to be told apart.
    let shade = mix(0.95, select(1.0, 0.9, odd), smoothstep(3.0, 6.0, spacing / rate));
    var color = select(FIELD_OUTSIDE, FIELD_INSIDE, value < 0.0) * shade;
    let to_line = abs(fract(bands + 0.5) - 0.5) * spacing / rate;
    let to_fifth = abs(fract(bands / 5.0 + 0.5) - 0.5) * 5.0 * spacing / rate;
    let line = (1.0 - smoothstep(0.5, 1.5, to_line)) * smoothstep(3.0, 6.0, spacing / rate);
    let fifth = (1.0 - smoothstep(1.0, 2.0, to_fifth)) * smoothstep(3.0, 6.0, 5.0 * spacing / rate);
    color = mix(color, color * 0.74, line);
    color = mix(color, color * 0.46, fifth);
    return mix(color, vec3<f32>(1.0), 1.0 - smoothstep(1.25, 2.25, abs(value) / rate));
}

const MAX_PAINTS: u32 = 8u;
const PAINT_ISOPHOTES: u32 = 1u;
const PAINT_HIGHLIGHTS: u32 = 2u;
const PAINT_CURVATURE: u32 = 3u;
const PAINT_DRAFT: u32 = 4u;

// What `line_value` answers where a surface has no line value at all: a face turned away from
// the highlight lights, whose normal never reaches them.
const NO_LINE: f32 = -3.0e38;

// Which read paints the body `owner`, or -1 for none: a body with no read is lit.
fn paint_of(owner: u32) -> i32 {
    let count = min(shading.paint_count.x, MAX_PAINTS);
    for (var i = 0u; i < count; i = i + 1u) {
        if shading.paints[i].head.y == owner {
            return i32(i);
        }
    }
    return -1;
}

// The angle between a normal and the isophote direction, in radians. Through `atan2` rather
// than `acos`, which loses most of its precision exactly where the lines are densest in angle
// per pixel -- round the pole, where the surface faces the direction.
fn isophote_angle(n: vec3<f32>, d: vec3<f32>) -> f32 {
    return atan2(length(cross(n, d)), dot(n, d));
}

// Where a point's normal, carried on, meets the plane of the highlight lights, as a distance
// across the lights in units of their spacing. That is the highlight line of the CAD literature
// (Beck, Farouki and Hinds, 1986): the points of a surface whose extended normal meets a straight
// light. The lights lie in one plane beyond the part, all running one way and evenly spaced
// across it, so the distance across is the whole of which light a point sees. It depends on where
// the point is as well as on its normal, which is what puts lines across a flat face, and on
// nothing about the camera, so the lines stay on the surface as it is turned. Only a normal that
// reaches the plane going forward sees a light: a face turned away has none, and nor does a point
// beyond the plane.
fn highlight_value(p: vec3<f32>, n: vec3<f32>, e: u32) -> f32 {
    let toward = shading.paints[e].dir.xyz;
    let origin = shading.paints[e].origin.xyz;
    let facing = dot(n, toward);
    let height = dot(origin - p, toward);
    if facing <= 1e-6 || height <= 0.0 {
        return NO_LINE;
    }
    let meets = p + n * (height / facing);
    return dot(meets - origin, shading.paints[e].across.xyz) / shading.paints[e].across.w;
}

// A line read's value at a hit, in lines: a line's centre wherever it is a whole number and a
// half. For isophotes the lines are the middles of `count` equal steps of the half-turn; for
// highlight lines they are the lights, which sit a half-spacing either side of the rig's middle.
fn line_value(pixel: vec2<u32>, g: vec4<f32>, e: u32) -> f32 {
    let n = normalize(g.xyz);
    if shading.paints[e].head.x == PAINT_HIGHLIGHTS {
        let ray = primary_ray(camera, pixel);
        return highlight_value(ray.origin + ray.dir * g.w, n, e);
    }
    return isophote_angle(n, shading.paints[e].dir.xyz) * shading.paints[e].params.x / PI;
}

// How much of a pixel a line of half-width `h` covers whose centre is `d` pixels from the
// pixel's: the overlap of the line with the pixel's own unit box.
fn line_overlap(d: f32, h: f32) -> f32 {
    return clamp(min(h, d + 0.5) - max(-h, d - 0.5), 0.0, 1.0);
}

// How far the read's value moves to the next pixel along one axis, in lines, or -1 where neither
// neighbour is the same body with a value of its own. The smaller of the two sides rather than
// their mean, so a pixel beside a crease or a silhouette reads the side that is still its own
// surface and keeps its line the width the rest are.
fn line_step(
    pixel: vec2<u32>,
    index: u32,
    owner: u32,
    value: f32,
    before: bool,
    after: bool,
    offset: vec2<u32>,
    stride: u32,
    e: u32,
) -> f32 {
    var step = 3.4e38;
    if before {
        let at = index - stride;
        let g = gbuffer[at];
        if g.w >= 0.0 && owners[at] == owner {
            let v = line_value(pixel - offset, g, e);
            if v > -1.0e38 {
                step = min(step, abs(v - value));
            }
        }
    }
    if after {
        let at = index + stride;
        let g = gbuffer[at];
        if g.w >= 0.0 && owners[at] == owner {
            let v = line_value(pixel + offset, g, e);
            if v > -1.0e38 {
                step = min(step, abs(v - value));
            }
        }
    }
    return select(step, -1.0, step > 3.0e38);
}

// A line read, painted in place of the light: the surface one grey, and a line of the other
// wherever the read's value is a whole number and a half. A line's width is held in pixels, not
// in the value, so it is as thin on a tight fillet as on a flat panel -- which takes how fast the
// value moves from pixel to pixel, read from the neighbours in the G-buffer. Where the lines come
// closer together than the pixels can show, they fade to the share of the surface they cover,
// which is what a picture with infinitely many samples would show there, rather than to a moire
// that would read as a ripple.
//
// **And a line is never more than a third of the gap it sits in.** At 256 isophotes a sphere a
// couple of hundred pixels across has its lines a pixel and a half apart, and lines as wide as
// that merge into a solid of the line's grey -- the whole part black, with nothing to read. Thinned
// to a third, dense lines fade to a darker grey instead, which says "too dense at this zoom"
// rather than looking like a surface with no lines on it at all.
fn line_paint(pixel: vec2<u32>, index: u32, g: vec4<f32>, e: u32) -> vec3<f32> {
    let asked = 0.5 * shading.paint_look.x;
    let surface = shading.paints[e].params.z;
    let line = shading.paints[e].params.w;
    let value = line_value(pixel, g, e);
    if value < -1.0e38 {
        return vec3<f32>(surface);
    }
    let width = camera.frame.x;
    let height = camera.frame.y;
    let owner = owners[index];
    let across = line_step(pixel, index, owner, value, pixel.x > 0u, pixel.x + 1u < width, vec2<u32>(1u, 0u), 1u, e);
    let down = line_step(pixel, index, owner, value, pixel.y > 0u, pixel.y + 1u < height, vec2<u32>(0u, 1u), width, e);
    if across < 0.0 && down < 0.0 {
        // A pixel alone on its body: nothing to read a width from, so no line.
        return vec3<f32>(surface);
    }
    // Lines per pixel, from whichever axes read.
    let rate = length(vec2<f32>(max(across, 0.0), max(down, 0.0)));
    // The nearest line's centre is a whole number away from this.
    let lines = value - 0.5;
    let off = abs(lines - round(lines));
    // Pixels between lines, and from this pixel to the nearest.
    let period = 1.0 / max(rate, 1e-7);
    let half_width = min(asked, period / 6.0);
    let d = off * period;
    let covered = min(line_overlap(d, half_width) + line_overlap(period - d, half_width), 1.0);
    let mean = min(2.0 * half_width / period, 1.0);
    let coverage = mix(mean, covered, smoothstep(1.5, 3.0, period));
    return vec3<f32>(mix(surface, line, coverage));
}

// How the surface moves and turns from this pixel to its neighbours along one axis: a step along
// the surface and the change of normal over it, or `ok` false where neither neighbour is this
// body. The step is taken on the tangent plane -- the neighbour's ray met with the plane through
// this hit -- rather than between two marched depths, which differ by the march's own tolerance
// and would put that tolerance into every curvature. Both sides when both read, which halves the
// error of the difference; the one side where the other turns more than four times as sharply,
// which is a crease or another face, so a curvature beside an edge is its own face's.
struct SurfaceStep {
    along: vec3<f32>,
    turn: vec3<f32>,
    ok: bool,
}

fn on_tangent_plane(q: vec2<u32>, p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let ray = primary_ray(camera, q);
    let facing = dot(ray.dir, n);
    let t = dot(p - ray.origin, n) / select(facing, -1e-6, abs(facing) < 1e-6);
    return ray.origin + ray.dir * t;
}

fn surface_step(
    pixel: vec2<u32>,
    index: u32,
    owner: u32,
    p: vec3<f32>,
    n: vec3<f32>,
    before: bool,
    after: bool,
    offset: vec2<u32>,
    stride: u32,
) -> SurfaceStep {
    var back = SurfaceStep(vec3<f32>(0.0), vec3<f32>(0.0), false);
    var ahead = SurfaceStep(vec3<f32>(0.0), vec3<f32>(0.0), false);
    if before {
        let g = gbuffer[index - stride];
        if g.w >= 0.0 && owners[index - stride] == owner {
            back = SurfaceStep(p - on_tangent_plane(pixel - offset, p, n), n - normalize(g.xyz), true);
        }
    }
    if after {
        let g = gbuffer[index + stride];
        if g.w >= 0.0 && owners[index + stride] == owner {
            ahead = SurfaceStep(on_tangent_plane(pixel + offset, p, n) - p, normalize(g.xyz) - n, true);
        }
    }
    if back.ok && ahead.ok {
        let b = length(back.turn);
        let a = length(ahead.turn);
        if a > 4.0 * b + 1e-6 {
            return back;
        }
        if b > 4.0 * a + 1e-6 {
            return ahead;
        }
        return SurfaceStep(back.along + ahead.along, back.turn + ahead.turn, true);
    }
    if ahead.ok {
        return ahead;
    }
    return back;
}

// The curvature colour, painted in place of the light: the shape operator solved from how the
// normal turns along the two steps to the neighbouring pixels, `S a = b` for each step `a` on the
// tangent plane and its turn `b`, symmetrised, and the measure asked for read off it -- positive
// where the surface bulges outward, as a ball's does. Coloured on the fixed scale: nought at the
// scale's middle, the limit and beyond at its ends.
fn curvature_paint(pixel: vec2<u32>, index: u32, g: vec4<f32>, e: u32) -> vec3<f32> {
    let width = camera.frame.x;
    let height = camera.frame.y;
    let owner = owners[index];
    let ray = primary_ray(camera, pixel);
    let p = ray.origin + ray.dir * g.w;
    let n = normalize(g.xyz);
    let sx = surface_step(pixel, index, owner, p, n, pixel.x > 0u, pixel.x + 1u < width, vec2<u32>(1u, 0u), 1u);
    let sy = surface_step(pixel, index, owner, p, n, pixel.y > 0u, pixel.y + 1u < height, vec2<u32>(0u, 1u), width);
    let flat_grey = vec3<f32>(shading.paints[e].params.z);
    if !sx.ok || !sy.ok {
        return flat_grey;
    }
    // A basis of the tangent plane.
    let e1 = normalize(sx.along - n * dot(sx.along, n));
    let e2 = cross(n, e1);
    // Columns: each step and each turn in that basis.
    let a = mat2x2<f32>(vec2<f32>(dot(sx.along, e1), dot(sx.along, e2)), vec2<f32>(dot(sy.along, e1), dot(sy.along, e2)));
    let b = mat2x2<f32>(vec2<f32>(dot(sx.turn, e1), dot(sx.turn, e2)), vec2<f32>(dot(sy.turn, e1), dot(sy.turn, e2)));
    let det_a = determinant(a);
    // Two steps that run the same way -- a face seen edge on -- span no plane to solve over.
    if abs(det_a) < 1e-12 * (dot(sx.along, sx.along) * dot(sy.along, sy.along) + 1e-30) {
        return flat_grey;
    }
    let a_inv = mat2x2<f32>(vec2<f32>(a[1][1], -a[0][1]), vec2<f32>(-a[1][0], a[0][0])) * (1.0 / det_a);
    let solved = b * a_inv;
    let off = 0.5 * (solved[0][1] + solved[1][0]);
    let s11 = solved[0][0];
    let s22 = solved[1][1];
    let mean = 0.5 * (s11 + s22);
    let gauss = s11 * s22 - off * off;
    let spread = sqrt(max(mean * mean - gauss, 0.0));
    var value = mean;
    switch shading.paints[e].head.z {
        case 0u: {
            value = sign(gauss) * sqrt(abs(gauss));
        }
        case 2u: {
            value = mean + spread;
        }
        case 3u: {
            value = mean - spread;
        }
        default: {}
    }
    let limit = max(shading.paints[e].params.x, 1e-12);
    // From nought at the scale's negative end to four at its positive end, over the ramp's five
    // stops.
    let at = (clamp(value / limit, -1.0, 1.0) + 1.0) * 2.0;
    let i = min(u32(floor(at)), 3u);
    return mix(shading.ramp[i].rgb, shading.ramp[i + 1u].rgb, at - f32(i));
}

// A body's read, painted in place of its light.
fn paint_body(pixel: vec2<u32>, index: u32, g: vec4<f32>, e: u32) -> vec3<f32> {
    if shading.paints[e].head.x == PAINT_CURVATURE {
        return curvature_paint(pixel, index, g, e);
    }
    return line_paint(pixel, index, g, e);
}

// How open the surface at this pixel is and how much of the key light reaches it: read where the
// march measured them, and otherwise filled in from the measured pixels about it (loop spec P5).
//
// **A bilateral fill, by the surface rather than by the depth.** A still marches the occlusion and
// the shadow for one pixel in each two-by-two block, so every other pixel lies between two or four
// that were measured, a pixel apart. Those count where they are the same surface as this one
// (`one_surface`), and they count equally, since they stand at equal distances. Only a pixel
// `occlude` marked `NO_READING` is filled, which it does where two or more of those agree; any
// other was marched as well, and holds its own reading as every measured pixel does.
//
// So the nearest below is only for a pixel `occlude` judged fillable and this pass, from the same
// numbers in another pipeline, does not -- a neighbour on the boundary of `one_surface` by a
// rounding, which is the nearest one to the plane anyway. Where nothing measured hit at all, the
// surface reads as open and lit, which is also what a still reads with no `occlude` to measure it.
// The measured pixel moves round its block from frame to frame (`MEASURED_CORNERS` in render.rs),
// so every pixel is measured itself in one frame of each four and the still's average holds that.
// How much of the catcher's light reaches the plane behind pixel `q`, or -1 where the pixel shows
// no catcher: the reading the occlusion pass left at a pixel that missed the part.
fn caught_light(q: vec2<u32>, at: u32) -> f32 {
    if gbuffer[at].w >= 0.0 || catcher_distance(camera, primary_ray(camera, q)) < 0.0 {
        return -1.0;
    }
    return clamp(unpack2x16float(extras[at]).y, 0.0, 1.0);
}

// **How much of the background shows behind `pixel` once the catcher's shadow is on it** (backlog
// item 164): one where there is no catcher this frame or no shadow, less by the plane's darkness
// where its lights are hidden from it, and faded out over the last quarter of the disc it is drawn
// over so the plane has no edge of its own.
//
// **At a pixel that hit the part, the plane behind it is read from a neighbour that missed.** The
// still blends a silhouette's edge with what is behind it by coverage, and the frame that hit has
// no reading of the plane of its own; taking the unshadowed background there drew a light rim
// wherever the part meets its shadow, which is where a shadow most often is.
fn backdrop_shade(pixel: vec2<u32>, index: u32, hit: bool) -> f32 {
    if camera.catcher_look.w < 0.5 || camera.key_light.w < 0.5 {
        return 1.0;
    }
    var lit = -1.0;
    var behind = pixel;
    if !hit {
        lit = caught_light(pixel, index);
    } else {
        let width = camera.frame.x;
        var sum = 0.0;
        var count = 0.0;
        for (var k = 0u; k < 4u; k = k + 1u) {
            var q = pixel;
            if k == 0u && pixel.x > 0u { q.x = pixel.x - 1u; }
            if k == 1u && pixel.x + 1u < width { q.x = pixel.x + 1u; }
            if k == 2u && pixel.y > 0u { q.y = pixel.y - 1u; }
            if k == 3u && pixel.y + 1u < camera.frame.y { q.y = pixel.y + 1u; }
            if all(q == pixel) {
                continue;
            }
            let read = caught_light(q, q.y * width + q.x);
            if read >= 0.0 {
                sum = sum + read;
                count = count + 1.0;
                behind = q;
            }
        }
        if count > 0.0 {
            lit = sum / count;
        }
    }
    if lit < 0.0 {
        return 1.0;
    }
    let ray = primary_ray(camera, behind);
    let at = ray.origin + ray.dir * catcher_distance(camera, ray);
    let rim = 1.0 - smoothstep(0.75 * camera.catcher_disc.w, camera.catcher_disc.w, length(at - camera.catcher_disc.xyz));
    return 1.0 - camera.catcher_look.x * (1.0 - lit) * rim;
}

// Whether the background is a light one, as in the day theme: the grid's ink is then dark and the
// backdrop's falloff gentle, neither of which a setting of its own has to say.
fn light_ground() -> bool {
    return dot(shading.background.rgb, vec3<f32>(1.0 / 3.0)) > 0.25;
}

// **A backdrop that falls off from a pool of light**, where `outline.w` asks for one: twice the
// background's colour a little above the middle, the colour itself half way out, two fifths of it
// at the corners. Placed by `image_uv`, so a picture drawn in tiles is one picture.
fn backdrop_gain(pixel: vec2<u32>) -> f32 {
    if shading.outline.w <= 0.0 {
        return 1.0;
    }
    let uv = image_uv(camera, f32(pixel.x) + 0.5, f32(pixel.y) + 0.5);
    let size = image_size(camera);
    let aspect = size.x / size.y;
    let out = length(vec2<f32>(uv.x * aspect, uv.y - 0.16)) / length(vec2<f32>(aspect, 1.0));
    if light_ground() {
        return mix(1.08, 1.0, smoothstep(0.0, 0.55, out)) * mix(1.0, 0.86, smoothstep(0.55, 1.0, out));
    }
    return mix(2.0, 1.0, smoothstep(0.0, 0.55, out)) * mix(1.0, 0.4, smoothstep(0.55, 1.0, out));
}

// The grid's ink, linear, on a dark background and on a light one.
const GRID_INK: vec3<f32> = vec3<f32>(0.30, 0.35, 0.44);
const GRID_INK_ON_LIGHT: vec3<f32> = vec3<f32>(0.03, 0.04, 0.06);

// Where the ray through `pixel` meets the grid's plane, in pitches along its two axes, and the
// distance along the ray; a distance below nought where it does not.
fn on_grid(pixel: vec2<u32>) -> vec3<f32> {
    let ray = primary_ray(camera, pixel);
    let along = shading.grid[1].xyz;
    let across = shading.grid[2].xyz;
    let normal = cross(along, across);
    let facing = dot(ray.dir, normal);
    if abs(facing) < 1e-6 {
        return vec3<f32>(0.0, 0.0, -1.0);
    }
    let t = dot(shading.grid[0].xyz - ray.origin, normal) / facing;
    let p = ray.origin + ray.dir * t - shading.grid[0].xyz;
    return vec3<f32>(vec2<f32>(dot(p, along), dot(p, across)) / shading.grid[0].w, t);
}

// How much of a pixel a set of lines a pitch apart covers, given the point in pitches and a
// pixel's width in them; faded out where the lines come closer than a few pixels.
fn grid_lines(at: vec2<f32>, width: vec2<f32>) -> f32 {
    let off = abs(fract(at + 0.5) - 0.5) / width;
    let cover = clamp(vec2<f32>(1.2) - off, vec2<f32>(0.0), vec2<f32>(1.0));
    let apart = cover * smoothstep(vec2<f32>(3.0), vec2<f32>(8.0), 1.0 / width);
    return max(apart.x, apart.y);
}

// How much of the grid's ink is on the background at `pixel`: a line a pixel wide, every fifth
// stronger and the two through the origin stronger again, all fading with distance from the eye.
fn grid_ink(pixel: vec2<u32>) -> f32 {
    if shading.grid[0].w <= 0.0 {
        return 0.0;
    }
    let here = on_grid(pixel);
    // The neighbours' points on the plane say how wide a pixel is there.
    let right = on_grid(pixel + vec2<u32>(1u, 0u));
    let below = on_grid(pixel + vec2<u32>(0u, 1u));
    if here.z <= 0.0 || right.z <= 0.0 || below.z <= 0.0 {
        return 0.0;
    }
    let width = max(abs(right.xy - here.xy) + abs(below.xy - here.xy), vec2<f32>(1e-6));
    let axis = clamp(vec2<f32>(1.2) - abs(here.xy) / width, vec2<f32>(0.0), vec2<f32>(1.0));
    let lines = max(0.06 * grid_lines(here.xy, width), 0.13 * grid_lines(here.xy / 5.0, width / 5.0));
    let ink = max(lines, 0.32 * max(axis.x, axis.y));
    return ink * (1.0 - smoothstep(shading.grid[1].w, shading.grid[2].w, here.z));
}

// **A faded field plane, painted over whatever is behind it**: its colour as displayed and how
// much of it shows, nought where no ray of this pixel came to one. The march leaves the two past
// the occlusion's words, and lets the ray go on behind the plane, so what is under this paint is
// the body or the background that is really there.
fn plane_over(pixel: vec2<u32>, index: u32) -> vec4<f32> {
    // Only a picture asked for this way has the words written.
    if !planes_fade() {
        return vec4<f32>(0.0);
    }
    let width = camera.frame.x;
    let height = camera.frame.y;
    let readings = width * height;
    let keeps = 2u * readings;
    let keep = bitcast<f32>(extras[keeps + index]);
    if keep <= 0.0 {
        return vec4<f32>(0.0);
    }
    let value = bitcast<f32>(extras[readings + index]);
    var across = 0.0;
    var down = 0.0;
    if pixel.x + 1u < width && extras[keeps + index + 1u] != 0u {
        across = bitcast<f32>(extras[readings + index + 1u]) - value;
    } else if pixel.x > 0u && extras[keeps + index - 1u] != 0u {
        across = value - bitcast<f32>(extras[readings + index - 1u]);
    }
    if pixel.y + 1u < height && extras[keeps + index + width] != 0u {
        down = bitcast<f32>(extras[readings + index + width]) - value;
    } else if pixel.y > 0u && extras[keeps + index - width] != 0u {
        down = value - bitcast<f32>(extras[readings + index - width]);
    }
    return vec4<f32>(field_paint(value, across, down), keep);
}

fn measured_light(pixel: vec2<u32>, index: u32, p: vec3<f32>, n: vec3<f32>, t: f32) -> vec2<f32> {
    let own = unpack2x16float(extras[index]);
    if own.x >= 0.0 {
        // Clamped, because the march leaves a fillet's seam scale here for `occlude` to read, and
        // a still whose `occlude` the driver refused would otherwise read it as brighter than open.
        return min(own, vec2<f32>(1.0, 1.0));
    }
    let measured = occlusion_pixels(camera);
    let width = camera.frame.x;
    let across = bracket(pixel.x, measured.offset.x, width);
    let down = bracket(pixel.y, measured.offset.y, camera.frame.y);
    let reach = pixel_footprint(camera, t);
    var sum = vec2<f32>(0.0);
    var count = 0.0;
    var nearest = vec2<f32>(1.0);
    var nearest_gap = 3.4e38;
    for (var j = 0u; j < down.z; j = j + 1u) {
        let y = select(down.x, down.y, j == 1u);
        for (var i = 0u; i < across.z; i = i + 1u) {
            let x = select(across.x, across.y, i == 1u);
            let at = y * width + x;
            let found = gbuffer[at];
            if found.w < 0.0 {
                continue;
            }
            let gap = plane_gap(camera, p, n, vec2<u32>(x, y), found);
            let value = unpack2x16float(extras[at]);
            if gap < nearest_gap {
                nearest_gap = gap;
                nearest = value;
            }
            if one_surface(gap, reach, n, found) {
                sum = sum + value;
                count = count + 1.0;
            }
        }
    }
    if count > 0.0 {
        return sum / count;
    }
    return nearest;
}

@compute @workgroup_size(8, 8, 1)
fn shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = camera.frame.x;
    let height = camera.frame.y;
    // The band to light, which trails the one the march just wrote by the outline's reach --
    // see `present_rows`. Packed into one word: the first row, then how many.
    let lit_first = shading.frame.w & 0xffffu;
    let lit_count = shading.frame.w >> 16u;
    let row = gid.y + lit_first;
    if gid.x >= width || gid.y >= lit_count || row >= height {
        return;
    }
    let pixel = vec2<u32>(gid.x, row);
    let index = row * width + gid.x;

    let g = gbuffer[index];
    let hit = g.w >= 0.0;
    // Backlog item 116: the normal painted instead of lit. Taken before the shade rather than
    // after it, so the lights, the dome, the clearcoat and the occlusion read are skipped and not
    // merely zeroed -- which is where this view being cheaper than a lit one comes from.
    let normals = shading.look.w > 0.5;
    // A body with a read on it is painted the same way, and wins over the normal view: the read
    // was asked for over whatever room was chosen. Both are data rather than light, so from here
    // on the two share every path a painted pixel takes past exposure and the tonemap. Per pixel,
    // since a read paints one body and the rest are lit.
    // A section's field plane, where the march left the field's reading in place of a normal:
    // data, like a read, and painted before anything that would take that word for a normal.
    let slice = hit && owners[index] == FIELD_PLANE;
    let read = select(-1, paint_of(owners[index]), hit);
    // **A draft read is laid over the body's light, not painted in its place**: the finish reads
    // through it, as it did when it was an overlay of the whole view. So its body is lit, and
    // tinted in display space at the end, where exposure cannot reach the colours.
    let draft = read >= 0 && shading.paints[u32(max(read, 0))].head.x == PAINT_DRAFT;
    let tint = select(-1, read, draft);
    let paint = select(read, -1, draft);
    let painted = normals || paint >= 0 || slice;
    // A saved image placed on another background later: a miss adds no colour and no coverage,
    // so what accumulates is premultiplied by coverage and is un-premultiplied at the end. The
    // lighting is untouched -- the dome still lights and reflects in the part; only the backdrop
    // behind the silhouette goes.
    let transparent = shading.background.w > 0.5;
    // Which channel rule this pixel is under, decided before its colour is: see the alpha below.
    let no_outline = shading.frame.x == 0xffffffffu;
    let covered = transparent || no_outline;
    // The background with the catcher's shadow on it, where there is one. A transparent picture
    // has no background to darken, so it carries no shadow either.
    let ground = mix(shading.background.rgb * backdrop_gain(pixel), select(GRID_INK, GRID_INK_ON_LIGHT, light_ground()), grid_ink(pixel));
    let backdrop_here = ground * backdrop_shade(pixel, index, hit);
    var color = select(backdrop_here, vec3<f32>(0.0), transparent);
    // How much of a field plane a ray rested on is there at this pixel; one everywhere else.
    var keep = 1.0;
    if hit {
        if slice {
            if planes_fade() {
                let ray = primary_ray(camera, pixel);
                keep = slice_keep(ray.origin + ray.dir * g.w);
            }
            // Painted colours are as displayed, so the two are mixed as displayed.
            //
            // **A sample that landed on the plane and one that missed it have to average into the
            // same pixel**, and at the rim a still holds both. Where the alpha is coverage, the
            // plane is that much of the pixel and the backdrop the rest, as at any silhouette; a
            // transparent picture has no backdrop and keeps the colour's share alone. Where the
            // alpha is the selection's outline, what is stored is the light of what is seen, as a
            // miss stores it. Mixed any other way, a pixel whose last sample missed is put
            // through the tonemap or the encode a second time, which drew the rim back dotted.
            let shown = field_slice(pixel, index, g);
            if covered {
                color = select(mix(backdrop_here, shown, keep), shown * keep, transparent);
            } else {
                color = decode_srgb(mix(encode_srgb(backdrop_here), shown, keep));
            }
        } else if paint >= 0 {
            color = paint_body(pixel, index, g, u32(paint));
        } else if normals {
            // The ordinary mapping, so +Z reads mid-blue and a face turning away darkens: the
            // same picture Fidget's viewer draws and this viewport drew before the lighting pass.
            color = 0.5 + 0.5 * normalize(g.xyz);
        } else {
            let ray = primary_ray(camera, pixel);
            let p = ray.origin + ray.dir * g.w;
            let n = normalize(g.xyz);
            let packed = measured_light(pixel, index, p, n, g.w);
            // The reflected hit first, shaded by the same function with no traced input of its
            // own -- one bounce, fully open and fully lit -- and then this pixel with its radiance
            // (item 54). Two calls in sequence because WGSL has no recursion; one function rather
            // than a second BRDF, so a reflected chrome part agrees with the chrome part itself.
            // The ray is rebuilt from the same inputs the march built it from, through the one
            // `reflected_direction`; a miss or an exhausted ray leaves nothing traced.
            var traced = vec3<f32>(0.0);
            var traced_w = 0.0;
            if camera.reflect.w > 0.5 {
                let found = reflections[index];
                if found.w >= 0.0 {
                    let dir = reflected_direction(camera, pixel, n, -ray.dir);
                    let q = reflect_origin(camera, p, n) + dir * found.w;
                    // The footprint widens with the whole path, which keeps the flake map's mip
                    // honest on the reflected surface.
                    traced = shade_surface(Surface(
                        q,
                        normalize(found.xyz),
                        -dir,
                        1.0,
                        1.0,
                        pixel_footprint(camera, g.w + found.w),
                        vec3<f32>(0.0),
                        0.0,
                    ));
                    traced_w = camera.reflect.y;
                }
            }
            color = shade_surface(Surface(
                p,
                n,
                -ray.dir,
                packed.x,
                packed.y,
                pixel_footprint(camera, g.w),
                traced,
                traced_w,
            ));
        }
    }
    // The outline reads the owners around this pixel. Every row it can reach has been marched
    // this frame: the band being lit stops short of the march's by the outline's radius.
    let edge = selection_edge(pixel, owners[index]);

    // A still accumulates: each frame is one more jittered sample of the same view, and the
    // running mean is the anti-aliased image. The outline's coverage rides along in the alpha,
    // so it is anti-aliased the same way instead of shimmering as the samples move. The first
    // frame simply writes.
    let accumulated = shading.frame.y;
    // **The alpha channel carries hit coverage whenever nothing is selected**, and the outline's
    // coverage only when something is: the two cannot share the channel, and a saved image
    // never has a selection (`Look::transparent` says so outright, and an export draws no
    // interface). Coverage is one for a hit and nought for a miss, which averages to the
    // silhouette's fractional edge over the jittered frames.
    let coverage = select(edge, select(0.0, keep, hit), covered);
    var mean = vec4<f32>(color, coverage);
    if accumulated > 0u {
        mean = mix(hdr[index], mean, 1.0 / (f32(accumulated) + 1.0));
    }
    hdr[index] = mean;

    if covered {
        // **The lit share and the backdrop's share are kept apart at an edge.** The samples that
        // hit averaged to a colour, which is tonemapped and encoded exactly as an interior hit
        // is; the samples that missed are the backdrop, which is never tonemapped (a miss keeps
        // the encode: the colour behind the silhouette is a colour, not light). Mixed *after* the
        // encode, by coverage, which is what placing a straight-alpha picture on that backdrop
        // does -- so the opaque render on a white ground and the transparent one laid on white
        // are the same bytes, and neither carries a rim. Tonemapping the mixture instead, as a
        // lone `hit` decided before, put the backdrop's share through AgX: dark enough to pass
        // on the viewport's own near-black, and a grey rim on a white ground.
        var lit = vec3<f32>(0.0);
        if mean.a > 0.0 {
            // The mean of the samples that hit: the backdrop's share taken out, or nought of
            // it when the picture is transparent and a miss added nothing.
            let backdrop = select(backdrop_here, vec3<f32>(0.0), transparent);
            lit = max((mean.rgb - (1.0 - mean.a) * backdrop) / mean.a, vec3<f32>(0.0));
            if !painted {
                lit = agx(lit * shading.look.y);
            }
        }
        var shown = select(encode_srgb(lit), lit, painted);
        // The tint goes on the lit share alone, before the backdrop is mixed in by coverage, so
        // a silhouette's edge is tinted as much as the body is there and the backdrop not at all
        // -- and a transparent picture carries it like any other colour of the body.
        if tint >= 0 {
            let e = u32(tint);
            shown = mix(shown, draft_tint(normalize(g.xyz), e), shading.paints[e].params.z);
        }
        let plane = plane_over(pixel, index);
        if transparent {
            let alpha = plane.a + mean.a * (1.0 - plane.a);
            let both = plane.rgb * plane.a + shown * mean.a * (1.0 - plane.a);
            textureStore(present, vec2<i32>(pixel), vec4<f32>(both / max(alpha, 1e-6), alpha));
            return;
        }
        // Where no sample hit, what accumulated is the background itself, floor shadow and all,
        // and its mean is shown: this frame's alone would leave the floor the one sample of a
        // still that is not averaged. An edge pixel takes this frame's, having no share of the
        // mean it can call the background's.
        let behind = select(backdrop_here, mean.rgb, mean.a <= 0.0);
        let over = mix(encode_srgb(behind), shown, mean.a);
        textureStore(present, vec2<i32>(pixel), vec4<f32>(mix(over, plane.rgb, plane.a), 1.0));
        return;
    }

    var display = mean.rgb;
    if hit && !painted {
        display = agx(mean.rgb * shading.look.y);
    }
    // Analysis and interface over the finished image, in display space where exposure cannot
    // reach them: the draft read first, the selection outline over everything.
    // **A normal is data, not light, so it is written as it is.** Exposure and AgX are skipped
    // above for the same reason, and the sRGB encode has to go with them: it would put mid-grey
    // at 0.74 and bend the ramp, so two faces 10 degrees apart would read further apart near
    // grazing than face on -- which is exactly the judgement this view exists to support. A miss
    // keeps the encode, because the background behind the silhouette is still a colour.
    var encoded = select(encode_srgb(display), display, hit && painted && !slice);
    if tint >= 0 {
        let e = u32(tint);
        encoded = mix(encoded, draft_tint(normalize(g.xyz), e), shading.paints[e].params.z);
    }
    let plane = plane_over(pixel, index);
    encoded = mix(encoded, plane.rgb, plane.a);
    encoded = mix(encoded, shading.outline.rgb, mean.a);
    textureStore(present, vec2<i32>(pixel), vec4<f32>(encoded, 1.0));
}
