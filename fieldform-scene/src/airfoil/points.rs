// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A section from coordinates: reading a file of points, and fitting curves to them.
//!
//! **A library section and a person's own file are one path** (the airfoil block spec §5): the
//! same reader and the same fit. [`read_coordinates`] turns the text of a file into one loop of
//! points, and [`Fitted`] turns the loop into the two sides an airfoil draws.
//!
//! **The fit passes as close as the rounding, and not through every point** (§5.2). A table is
//! printed to four or five places, so every point in it is off by up to half of the last digit,
//! and a curve made to pass through all of them has to wiggle to do it: the more stations a table
//! has, the worse, because the same rounding is spread over a shorter step. Measured on a 2412
//! written at 103 stations a side to four places, the slope of a curve through every point is out
//! by 0.74°, which shows as a ripple in a reflection. So the curve taken is the smoothest one
//! whose misses add up to what rounding alone would leave, and no more.
//!
//! **One curve for the whole loop, cut at its foremost place.** Two separate fits, one a side,
//! would meet at the nose at two slightly different angles and crease it. Cut from one curve, the
//! two sides agree there in direction and curvature because they are the same curve.

use super::spline::{self, Spline};

/// The fewest points a section may be given by (§5.1).
pub const FEWEST_POINTS: usize = 10;

/// The widest a tail may stand open, as a share of the chord (§5.1): wider is not a tail.
pub const WIDEST_TAIL: f64 = 0.10;

/// A coordinate file as read: one loop of points, and what the file says of itself.
#[derive(Debug, Clone, PartialEq)]
pub struct Coordinates {
    /// The file's title: its first line, where that line is not two numbers.
    pub title: Option<String>,
    /// The lines that began with `#`, without the mark: where a bundled section says which
    /// report it was taken from, and on what terms.
    pub comments: Vec<String>,
    /// The points, in the file's own units, as one loop: from the tail over the top, round the
    /// nose and back along the bottom to the tail. No point is given twice running.
    pub points: Vec<[f64; 2]>,
    /// Half of the step the heights were printed in, in the file's units: how far any one of
    /// them may be from where its author had it. The step is the last place printed, or more
    /// where every height is so many of it ([`printed_step`]).
    pub half_digit: f64,
}

impl Coordinates {
    /// What a comment line says after `key:`, as `# report: NASA TP-2969` says its report. The
    /// key is matched without regard to case.
    pub fn said(&self, key: &str) -> Option<&str> {
        self.comments.iter().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim().eq_ignore_ascii_case(key).then_some(value.trim())
        })
    }
}

/// Two numbers on a line, and how many places the second was printed to. `None` for a line that
/// is anything else.
fn two_numbers(line: &str) -> Option<([f64; 2], i32)> {
    let mut words = line.split(|c: char| c.is_whitespace() || c == ',' || c == ';').filter(|w| !w.is_empty());
    let (first, second) = (words.next()?, words.next()?);
    if words.next().is_some() {
        return None;
    }
    let read = |word: &str| word.parse::<f64>().ok().filter(|v| v.is_finite());
    Some(([read(first)?, read(second)?], places(second)))
}

/// How many places after the point a number was printed to: `0.01230` is five, and `1.23e-2`
/// four, since its last digit stands in the fourth place.
fn places(word: &str) -> i32 {
    let word = word.to_ascii_lowercase();
    let (mantissa, exponent) = match word.split_once('e') {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().unwrap_or(0)),
        None => (word.as_str(), 0),
    };
    let after = mantissa.split_once('.').map_or(0, |(_, fraction)| fraction.len() as i32);
    (after - exponent).max(0)
}

/// The step a column of heights was printed in: one of the last place they were printed to,
/// times the greatest whole number that goes into nearly every one of them there.
///
/// **A table says more of its rounding than how many places it has.** A report that prints
/// `.01040`, `.01590`, `.02420` has five places and four of them mean something: its heights
/// were rounded to the fourth, and are off by up to half of that, ten times what the fifth
/// place would say. One that prints `.00135`, `.00205`, `.00280` was rounded to five in the
/// fifth place. A fit told the smaller figure follows the rounding and ripples (the airfoil
/// block spec §5.2), so the step is taken from what the heights have in common.
///
/// **Nearly every one, and not every one**: all but one in [`OFF_THE_STEP`]. A report's table
/// can be in steps of a fourth place with two heights at the nose given to the fifth, or be
/// another table times 1.2 with three rows that are not; the rounding of such a table is its
/// many heights' and not its few. A file whose heights share nothing is at its last place.
///
/// A file written to more places than can be counted in is taken at its last place.
fn printed_step(heights: impl Iterator<Item = f64>, places: i32) -> f64 {
    let last = 10f64.powi(-places);
    // Beyond this a height times ten to the places is no longer an exact whole number.
    if places > 9 {
        return last;
    }
    // Each height as so many of the last place. Nought is so many of anything, and says nothing.
    let counts: Vec<u64> = heights.map(|height| (height.abs() / last).round() as u64).filter(|count| *count != 0).collect();
    let (Some(&most), spared) = (counts.iter().max(), counts.len() / OFF_THE_STEP) else {
        return last;
    };
    if most > MOST_COUNTED {
        // Too large to list the divisors of: what goes into every one, by Euclid.
        let common = counts.iter().fold(0u64, |mut common, &count| {
            let mut count = count;
            while count != 0 {
                (common, count) = (count, common % count);
            }
            common
        });
        return last * common.max(1) as f64;
    }
    // How many of the heights each whole number goes into.
    let mut goes_into: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    for &count in &counts {
        let mut divisor = 1;
        while divisor * divisor <= count {
            if count % divisor == 0 {
                *goes_into.entry(divisor).or_default() += 1;
                if divisor * divisor != count {
                    *goes_into.entry(count / divisor).or_default() += 1;
                }
            }
            divisor += 1;
        }
    }
    let common = goes_into.into_iter().filter(|(_, into)| into + spared >= counts.len()).map(|(divisor, _)| divisor).max();
    last * common.unwrap_or(1) as f64
}

/// One height in this many may be off the step the rest are printed in ([`printed_step`]).
const OFF_THE_STEP: usize = 20;

/// The largest count of last places whose divisors are listed: above it the step is what goes
/// into every height, with none spared ([`printed_step`]).
const MOST_COUNTED: u64 = 10_000_000;

/// Twice the area a closed loop of points goes round, positive when it goes round anticlockwise.
fn twice_area(points: &[[f64; 2]]) -> f64 {
    let n = points.len();
    (0..n).map(|i| points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1]).sum()
}

/// Which side of the line from `a` to `b` the point `c` lies on: positive to its left.
fn side_of(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// The first place a run of points crosses itself: the start of the earlier of the two steps
/// that cross. Steps that only touch, at a shared point or along a shared stretch, do not cross.
fn crossing(points: &[[f64; 2]]) -> Option<[f64; 2]> {
    let steps = points.len().saturating_sub(1);
    for i in 0..steps {
        let (a, b) = (points[i], points[i + 1]);
        for j in i + 2..steps {
            let (c, d) = (points[j], points[j + 1]);
            if side_of(a, b, c) * side_of(a, b, d) < 0.0 && side_of(c, d, a) * side_of(c, d, b) < 0.0 {
                return Some(a);
            }
        }
    }
    None
}

/// Reads the text of a coordinate file (§5.1).
///
/// Plain text, two numbers a line, usually with a title first. A line that starts with `#` is a
/// comment. Two layouts are read:
///
/// - **loop order**: the tail, over the top, round the nose, and back along the bottom;
/// - **two lists**: a line holding two counts, then the top from nose to tail, then the bottom
///   from nose to tail.
///
/// It is two lists when the first line of numbers holds two values that are both whole and above
/// 1, and the points that follow number exactly their sum; otherwise it is loop order. Either way
/// the result is one loop from the tail over the top, and a loop that runs the other way round is
/// turned about.
///
/// **Refused, saying which line or why**: fewer than ten points, a line that is not two numbers,
/// a loop that crosses itself, a tail open by more than a tenth of the chord, and points no
/// section can be fitted to. So a file this reads is a file an airfoil can draw.
pub fn read_coordinates(text: &str) -> Result<Coordinates, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut title = None;
    let mut comments = Vec::new();
    // Each line of numbers: its values and the places its height was printed to.
    let mut rows: Vec<([f64; 2], i32)> = Vec::new();
    let mut begun = false;
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            comments.push(comment.trim().to_string());
            continue;
        }
        match two_numbers(line) {
            Some(row) => rows.push(row),
            // The first line that is not numbers is the title; any later one is a mistake.
            None if !begun => title = Some(line.to_string()),
            None => return Err(format!("line {} is not two numbers: {line:?}", index + 1)),
        }
        begun = true;
    }

    let whole_count = |v: f64| v > 1.0 && v.fract() == 0.0;
    let two_lists = rows.first().is_some_and(|(counts, _)| {
        whole_count(counts[0]) && whole_count(counts[1]) && (counts[0] + counts[1]) as usize == rows.len() - 1
    });
    let (mut points, printed): (Vec<[f64; 2]>, Option<i32>) = if two_lists {
        let top = rows[0].0[0] as usize;
        let listed = &rows[1..];
        // The top is listed from the nose, and a loop goes over it from the tail.
        let looped = listed[..top].iter().rev().chain(&listed[top..]).map(|(point, _)| *point).collect();
        (looped, listed.iter().map(|(_, places)| *places).max())
    } else {
        (rows.iter().map(|(point, _)| *point).collect(), rows.iter().map(|(_, places)| *places).max())
    };
    // The nose is listed twice by two lists, and a closed tail by some loops.
    points.dedup();
    if points.len() < FEWEST_POINTS {
        return Err(format!("it holds {} points, and a section needs at least {FEWEST_POINTS}", points.len()));
    }
    let area = twice_area(&points);
    if area == 0.0 {
        return Err("its points go round no area".to_string());
    }
    if area < 0.0 {
        points.reverse();
    }

    let (least, most) = points.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p[0]), hi.max(p[0])));
    let chord = most - least;
    if chord.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err("its points are all at one place along the chord".to_string());
    }
    let (first, last) = (points[0], points[points.len() - 1]);
    if first[0] < least + 0.5 * chord || last[0] < least + 0.5 * chord {
        return Err(
            "its points do not start and end at the tail: a loop runs from the tail over the top, round the nose and back".to_string(),
        );
    }
    let open = (first[0] - last[0]).hypot(first[1] - last[1]) / chord;
    if open > WIDEST_TAIL {
        return Err(format!(
            "its tail is open by {:.0} % of the chord, and more than {:.0} % is not a tail",
            open * 100.0,
            WIDEST_TAIL * 100.0
        ));
    }
    if let Some(at) = crossing(&points) {
        return Err(format!("its outline crosses itself near {}, {}", at[0], at[1]));
    }
    let half_digit = 0.5 * printed_step(points.iter().map(|p| p[1]), printed.unwrap_or(0));
    // Fitted once here, so what is read is known to draw.
    Fitted::of(&points, half_digit)?;
    Ok(Coordinates { title, comments, points, half_digit })
}

/// The second derivative at every site of the natural cubic spline through `heights`: the
/// smoothest curve through them, which is the one that leaves and arrives without bending.
/// `steps` are the widths between sites, one fewer than the heights.
fn natural_seconds(steps: &[f64], heights: &[f64]) -> Vec<f64> {
    let n = steps.len();
    let mut seconds = vec![0.0; n + 1];
    if n < 2 {
        return seconds;
    }
    // One row an inner site, three entries a row: the step before, twice both, the step after.
    let rows = n - 1;
    let (mut diag, mut rhs) = (vec![0.0; rows], vec![0.0; rows]);
    for j in 1..n {
        diag[j - 1] = 2.0 * (steps[j - 1] + steps[j]);
        rhs[j - 1] = 6.0 * ((heights[j + 1] - heights[j]) / steps[j] - (heights[j] - heights[j - 1]) / steps[j - 1]);
    }
    for row in 1..rows {
        let m = steps[row] / diag[row - 1];
        diag[row] -= m * steps[row];
        rhs[row] -= m * rhs[row - 1];
    }
    for row in (0..rows).rev() {
        let after = if row + 1 < rows { steps[row + 1] * seconds[row + 2] } else { 0.0 };
        seconds[row + 1] = (rhs[row] - after) / diag[row];
    }
    seconds
}

/// The natural cubic spline through `through`, reaching each at the matching one of `sites`.
///
/// Its ends are left free rather than given a slope, which is the smoothest way through the
/// points and the one a smoothed fit already is: so the spline through the points a fit settled
/// on is that fit, exactly.
fn natural_through(sites: &[f64], through: &[[f64; 2]]) -> Spline {
    let n = sites.len() - 1;
    let steps: Vec<f64> = sites.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let (mut start, mut end) = ([0.0; 2], [0.0; 2]);
    for axis in 0..2 {
        let heights: Vec<f64> = through.iter().map(|p| p[axis]).collect();
        let seconds = natural_seconds(&steps, &heights);
        start[axis] = (heights[1] - heights[0]) / steps[0] - steps[0] * seconds[1] / 6.0;
        end[axis] = (heights[n] - heights[n - 1]) / steps[n - 1] + steps[n - 1] * seconds[n - 1] / 6.0;
    }
    spline::through(sites, through, start, end)
}

/// Where the smoothest curve near `points` passes at each of `sites`, when its squared misses
/// are allowed to add up to `allowed` and no more (Reinsch's smoothing spline).
///
/// **The first and the last point are met exactly.** They are the two ends of the tail, and a
/// tail that is closed in the file has to stay closed: left to the smoothing, the two ends would
/// each move a hair and a closed tail would open by a thousandth of a millimetre.
///
/// The curve is the natural cubic spline through what this returns ([`natural_through`]). With
/// nothing allowed it is the points themselves.
fn smoothed(sites: &[f64], points: &[[f64; 2]], allowed: f64) -> Vec<[f64; 2]> {
    let n = sites.len() - 1;
    if n < 3 || allowed.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return points.to_vec();
    }
    let per: Vec<f64> = sites.windows(2).map(|pair| 1.0 / (pair[1] - pair[0])).collect();
    // A point that may be missed counts for one, and an end, which may not, for nothing.
    let free = |i: usize| if i == 0 || i == n { 0.0 } else { 1.0 };
    // The unknowns are the curve's second derivative at each inner site. They solve a system
    // with five entries a row, `R + alpha B`: `R` measures how much the curve bends and `B` how
    // far bending it moves the points.
    let m = n - 1;
    let (mut r0, mut r1) = (vec![0.0; m], vec![0.0; m]);
    let (mut b0, mut b1, mut b2) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    let mut bend = vec![[0.0f64; 2]; m];
    for c in 0..m {
        let j = c + 1;
        let (before, after) = (per[j - 1], per[j]);
        r0[c] = (1.0 / before + 1.0 / after) / 3.0;
        b0[c] = free(j - 1) * before * before + free(j) * (before + after) * (before + after) + free(j + 1) * after * after;
        if c + 1 < m {
            r1[c] = 1.0 / after / 6.0;
            b1[c] = -free(j) * (before + after) * after - free(j + 1) * after * (after + per[j + 1]);
        }
        if c + 2 < m {
            b2[c] = free(j + 1) * after * per[j + 1];
        }
        for axis in 0..2 {
            bend[c][axis] = (points[j + 1][axis] - points[j][axis]) * after - (points[j][axis] - points[j - 1][axis]) * before;
        }
    }
    // How far each point is missed for a given weight on smoothness, and the sum of the squares.
    let misses = |alpha: f64| -> (f64, Vec<[f64; 2]>) {
        // `R + alpha B` as L D Lᵀ, L holding two rows below its diagonal.
        let (mut d, mut l1, mut l2) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        for i in 0..m {
            let mut diag = r0[i] + alpha * b0[i];
            if i >= 1 {
                diag -= l1[i - 1] * l1[i - 1] * d[i - 1];
            }
            if i >= 2 {
                diag -= l2[i - 2] * l2[i - 2] * d[i - 2];
            }
            d[i] = diag;
            if i + 1 < m {
                let mut below = r1[i] + alpha * b1[i];
                if i >= 1 {
                    below -= l1[i - 1] * l2[i - 1] * d[i - 1];
                }
                l1[i] = below / diag;
            }
            if i + 2 < m {
                l2[i] = alpha * b2[i] / diag;
            }
        }
        let mut seconds = vec![[0.0f64; 2]; m];
        for axis in 0..2 {
            let mut w = vec![0.0; m];
            for i in 0..m {
                let mut v = bend[i][axis];
                if i >= 1 {
                    v -= l1[i - 1] * w[i - 1];
                }
                if i >= 2 {
                    v -= l2[i - 2] * w[i - 2];
                }
                w[i] = v;
            }
            for i in (0..m).rev() {
                let mut v = w[i] / d[i];
                if i + 1 < m {
                    v -= l1[i] * seconds[i + 1][axis];
                }
                if i + 2 < m {
                    v -= l2[i] * seconds[i + 2][axis];
                }
                seconds[i][axis] = v;
            }
        }
        // The second derivative at site `i`, which is nought at both ends.
        let second = |i: usize, axis: usize| if i == 0 || i >= n { 0.0 } else { seconds[i - 1][axis] };
        let mut off = vec![[0.0f64; 2]; n + 1];
        let mut sum = 0.0;
        for i in 1..n {
            for axis in 0..2 {
                let moved = second(i - 1, axis) * per[i - 1] - second(i, axis) * (per[i - 1] + per[i]) + second(i + 1, axis) * per[i];
                off[i][axis] = alpha * moved;
                sum += off[i][axis] * off[i][axis];
            }
        }
        (sum, off)
    };
    // The misses grow with the weight, so the weight that leaves exactly what is allowed is
    // found between one that leaves less and one that leaves more.
    let mean = (sites[n] - sites[0]) / n as f64;
    let (mut lo, mut hi) = (0.0, mean * mean * mean);
    for _ in 0..200 {
        if misses(hi).0 >= allowed {
            break;
        }
        lo = hi;
        hi *= 8.0;
    }
    if lo == 0.0 {
        lo = hi / 8.0;
        for _ in 0..200 {
            if misses(lo).0 <= allowed {
                break;
            }
            hi = lo;
            lo /= 8.0;
        }
    }
    for _ in 0..100 {
        if hi / lo < 1.0 + 1e-10 {
            break;
        }
        let between = (lo * hi).sqrt();
        if misses(between).0 < allowed {
            lo = between;
        } else {
            hi = between;
        }
    }
    let (_, off) = misses(lo);
    points.iter().zip(off).map(|(p, o)| [p[0] - o[0], p[1] - o[1]]).collect()
}

/// Why a loop has no foremost place to be cut at.
const NO_NOSE: &str = "its points do not run from the tail round a nose and back";

/// Where a loop is furthest forward: the parameter at which it stops going toward the nose and
/// starts coming back, its direction there square to the chord (§5.2, step 3).
///
/// **On a site to within the arithmetic, it is the site.** A symmetric section has its nose
/// exactly on one, and a cut a hair to one side would leave a span too short to mean anything.
fn foremost(whole: &Spline, sites: &[f64]) -> Result<f64, String> {
    let n = sites.len() - 1;
    let forward = |u: f64| whole.at(u).1[0];
    let least = (0..=n)
        .min_by(|a, b| whole.point(sites[*a])[0].total_cmp(&whole.point(sites[*b])[0]))
        .expect("a loop has sites");
    if least == 0 || least == n {
        return Err(NO_NOSE.to_string());
    }
    let (mut lo, mut hi) =
        if forward(sites[least]) >= 0.0 { (sites[least - 1], sites[least]) } else { (sites[least], sites[least + 1]) };
    if forward(lo) > 0.0 || forward(hi) < 0.0 {
        return Err(NO_NOSE.to_string());
    }
    for _ in 0..80 {
        let between = 0.5 * (lo + hi);
        if forward(between) < 0.0 {
            lo = between;
        } else {
            hi = between;
        }
    }
    let found = 0.5 * (lo + hi);
    let near = if (found - sites[least]).abs() <= (found - sites[least + 1]).abs().min((found - sites[least - 1]).abs()) {
        sites[least]
    } else if found > sites[least] {
        sites[least + 1]
    } else {
        sites[least - 1]
    };
    Ok(if (near - found).abs() <= 1e-9 * (sites[n] - sites[0]) { near } else { found })
}

/// The height of a curve where it is at `x`, over a stretch of it, from `from` to `to`, that
/// runs one way along the chord. An `x` the stretch does not reach is read at its nearer end.
fn height_at(whole: &Spline, from: f64, to: f64, x: f64) -> f64 {
    let (start, end) = (whole.point(from), whole.point(to));
    let (least, most) = if start[0] <= end[0] { (start, end) } else { (end, start) };
    if x <= least[0] {
        return least[1];
    }
    if x >= most[0] {
        return most[1];
    }
    // Newton's step where it stays between the two bounds, and half the gap where it does not:
    // near the nose the curve runs square to the chord, and a step taken from its slope there
    // would leave the stretch.
    let (mut a, mut b) = (from, to);
    let ahead_at_a = start[0] > x;
    let mut u = a + (b - a) * ((x - start[0]) / (end[0] - start[0])).clamp(0.0, 1.0);
    let mut height = start[1];
    for _ in 0..60 {
        let (point, slope, _) = whole.at(u);
        height = point[1];
        let miss = point[0] - x;
        if miss.abs() <= 1e-15 || (b - a).abs() <= 1e-15 * (to - from).abs() {
            break;
        }
        if (miss > 0.0) == ahead_at_a {
            a = u;
        } else {
            b = u;
        }
        let step = u - miss / slope[0];
        u = if slope[0] != 0.0 && step > a.min(b) && step < a.max(b) { step } else { 0.5 * (a + b) };
    }
    height
}

/// A loop of points with one curve fitted to it, ready to be drawn at any thickness and with any
/// tail (§5.2).
///
/// In fractions of the chord: the points are scaled and shifted so that `x` runs from 0 to 1,
/// and are not turned, since how a section sits is its author's.
#[derive(Debug, Clone, PartialEq)]
pub struct Fitted {
    /// The parameter at each point: spaced by the square root of the distance between them.
    sites: Vec<f64>,
    /// Where the fitted curve passes at each site.
    at: Vec<[f64; 2]>,
    /// At each site, the height of the line halfway between the two sides at that `x`.
    mid: Vec<f64>,
    /// The fitted curve, tail to tail.
    whole: Spline,
    /// The parameter of its foremost place.
    nose: f64,
}

impl Fitted {
    /// Fits one curve to a loop of points whose heights were printed to within `half_digit`,
    /// both in the file's own units. The loop runs from the tail over the top, round the nose
    /// and back, as [`read_coordinates`] leaves it.
    pub fn of(points: &[[f64; 2]], half_digit: f64) -> Result<Fitted, String> {
        let mut points = points.to_vec();
        points.dedup();
        if points.len() < FEWEST_POINTS {
            return Err(format!("it holds {} points, and a section needs at least {FEWEST_POINTS}", points.len()));
        }
        let (least, most) = points.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p[0]), hi.max(p[0])));
        let chord = most - least;
        if !chord.is_finite() || chord <= 0.0 {
            return Err("its points are all at one place along the chord".to_string());
        }
        let points: Vec<[f64; 2]> = points.iter().map(|p| [(p[0] - least) / chord, p[1] / chord]).collect();
        let q = half_digit.abs() / chord;

        let mut sites = Vec::with_capacity(points.len());
        sites.push(0.0);
        for pair in points.windows(2) {
            let last = sites[sites.len() - 1];
            sites.push(last + (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]).sqrt());
        }
        // What rounding alone would leave: each coordinate of each point is off by up to `q`
        // either way, evenly, which is `q² / 3` a coordinate on average. The two ends are met
        // exactly, so they leave nothing.
        let allowed = 2.0 * (points.len() - 2) as f64 * q * q / 3.0;
        let at = smoothed(&sites, &points, allowed);
        let whole = natural_through(&sites, &at);
        let nose = foremost(&whole, &sites)?;
        let (start, end) = (sites[0], sites[sites.len() - 1]);
        let mid = sites
            .iter()
            .zip(&at)
            .map(|(site, point)| {
                let other = if *site < nose {
                    height_at(&whole, nose, end, point[0])
                } else if *site > nose {
                    height_at(&whole, start, nose, point[0])
                } else {
                    point[1]
                };
                0.5 * (point[1] + other)
            })
            .collect();
        Ok(Fitted { sites, at, mid, whole, nose })
    }

    /// The greatest thickness of the section as it was given, as a fraction of its chord.
    pub fn thickest(&self) -> f64 {
        self.at.iter().zip(&self.mid).map(|(point, mid)| 2.0 * (point[1] - mid).abs()).fold(0.0, f64::max)
    }

    /// The gap at the tail as it was given, as a fraction of the chord.
    pub fn tail_gap(&self) -> f64 {
        let (first, last) = (self.at[0], self.at[self.at.len() - 1]);
        (first[0] - last[0]).hypot(first[1] - last[1])
    }

    /// The two sides, each from nose to tail, and the greatest thickness, as fractions of the
    /// chord (§5.2, step 4).
    ///
    /// `scale` is the thickness asked for as a share of the section's own: each side is moved
    /// toward or away from the line halfway between the two at the same `x`. `gap` is the gap
    /// asked for at the tail, `None` for the section's own: it is opened or closed by a quarter
    /// power of `x`, which leaves the nose alone to four orders and moves the tail by all of it.
    ///
    /// **Neither changes where the curve is along the chord**, so the curve through the moved
    /// points is cut at the same place and has the same number of control points whatever is
    /// asked: a number can be dragged and nothing built on the airfoil is rebuilt for it.
    pub fn sides(&self, scale: f64, gap: Option<f64>) -> Result<(Spline, Spline, f64), String> {
        let n = self.sites.len() - 1;
        if scale == 1.0 && gap.is_none() {
            let (over, under) = self.whole.split(self.nose);
            return Ok((over.reversed().over_unit_range(), under.over_unit_range(), self.thickest()));
        }
        // Each point once the thickness is scaled: as far from the middle line as it was, times
        // the scale.
        let scaled = |i: usize| self.mid[i] + scale * (self.at[i][1] - self.mid[i]);
        // The gap is measured between the two ends, which need not be at one place along the
        // chord. What is asked for is that distance, so the heights are moved apart by what is
        // left of it once the distance along the chord is taken off.
        let along = self.at[0][0] - self.at[n][0];
        let widen = gap.map_or(0.0, |asked| {
            let apart = (asked * asked - along * along).max(0.0).sqrt();
            0.5 * (apart - (scaled(0) - scaled(n)))
        });
        let mut thickness = 0.0f64;
        let mut moved: Vec<[f64; 2]> = (0..=n)
            .map(|i| {
                let x = self.at[i][0];
                // Above the nose, below it, or the nose itself; and the tail of that side, where
                // the whole of the move is made.
                let (side, tail) = if self.sites[i] < self.nose {
                    (1.0, self.at[0][0])
                } else if self.sites[i] > self.nose {
                    (-1.0, self.at[n][0])
                } else {
                    (0.0, 1.0)
                };
                let reach = (x.max(0.0) / tail).powi(4) * widen;
                thickness = thickness.max(2.0 * (scale * (self.at[i][1] - self.mid[i]).abs() + reach));
                [x, scaled(i) + side * reach]
            })
            .collect();
        // A sharp tail is one point: where the two ends were not at one place along the chord
        // they would otherwise close in height and still stand apart.
        if gap == Some(0.0) {
            let tail = [0.5 * (moved[0][0] + moved[n][0]), 0.5 * (moved[0][1] + moved[n][1])];
            (moved[0], moved[n]) = (tail, tail);
        }
        let whole = natural_through(&self.sites, &moved);
        let nose = foremost(&whole, &self.sites)?;
        let (over, under) = whole.split(nose);
        Ok((over.reversed().over_unit_range(), under.over_unit_range(), thickness))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lens of two arcs, sharp at both ends: the simplest thing with a top, a bottom, a nose
    /// that is not smooth and a known thickness. `stations` a side.
    fn lens(stations: usize) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
        let x = |i: usize| i as f64 / (stations - 1) as f64;
        let top = (0..stations).map(|i| [x(i), 0.4 * x(i) * (1.0 - x(i))]).collect();
        let bottom = (0..stations).map(|i| [x(i), -0.2 * x(i) * (1.0 - x(i))]).collect();
        (top, bottom)
    }

    fn written(points: &[[f64; 2]]) -> String {
        points.iter().map(|p| format!("{:.5} {:.5}\n", p[0], p[1])).collect()
    }

    /// **Both layouts read to the same loop, and a loop run backwards is turned about** (§5.1).
    #[test]
    fn both_layouts_read_to_one_loop_from_the_tail_over_the_top() {
        let (top, bottom) = lens(12);
        let looped: Vec<[f64; 2]> = top.iter().rev().chain(bottom.iter().skip(1)).copied().collect();
        let as_loop = format!("A lens\n{}", written(&looped));
        let as_lists = format!("A lens\n12. 12.\n\n{}\n{}", written(&top), written(&bottom));
        let backwards = format!("A lens\n{}", written(&looped.iter().rev().copied().collect::<Vec<_>>()));
        let read = read_coordinates(&as_loop).expect("a loop reads");
        assert_eq!(read.title.as_deref(), Some("A lens"));
        assert_eq!(read.points.len(), 23, "tail to tail: the nose once, and the closed tail at both ends");
        assert_eq!(read.points[0], [1.0, 0.0], "from the tail");
        assert!(read.points[1][1] > 0.0, "over the top first");
        assert_eq!(read.half_digit, 0.5e-5, "half of the fifth place");
        assert_eq!(read_coordinates(&as_lists).expect("two lists read").points, read.points);
        assert_eq!(read_coordinates(&backwards).expect("a loop the other way reads").points, read.points);
        // Without a title, and with comments, commas and a mark at the head of the file.
        let bare = format!("\u{feff}# report: somewhere\n# terms: free\n{}", written(&looped).replace(' ', ", "));
        let read_bare = read_coordinates(&bare).expect("a bare file reads");
        assert_eq!(read_bare.title, None);
        assert_eq!(read_bare.points, read.points);
        assert_eq!(read_bare.said("Report"), Some("somewhere"));
        assert_eq!(read_bare.said("terms"), Some("free"));
        assert_eq!(read_bare.said("table"), None);
    }

    /// **What cannot be a section is refused, saying which line or why** (§5.1).
    #[test]
    fn a_file_that_is_no_section_is_refused_with_the_reason() {
        let (top, bottom) = lens(12);
        let looped: Vec<[f64; 2]> = top.iter().rev().chain(bottom.iter().skip(1)).copied().collect();
        let refused = |text: String| read_coordinates(&text).expect_err("refused");

        let few = written(&looped[..7]);
        assert!(refused(few).contains("7 points"), "fewer than ten");

        let mut lines: Vec<String> = written(&looped).lines().map(str::to_string).collect();
        lines.insert(0, "A lens".to_string());
        lines[5] = "0.5 oops".to_string();
        let why = refused(lines.join("\n"));
        assert!(why.contains("line 6") && why.contains("oops"), "{why}");
        lines[5] = "0.5 0.1 0.2".to_string();
        assert!(refused(lines.join("\n")).contains("line 6"), "three numbers are not two");

        // The top's middle pulled below the bottom: the outline goes through itself.
        let mut crossed = looped.clone();
        crossed[5][1] = -0.2;
        assert!(refused(written(&crossed)).contains("crosses itself"));

        // The bottom stopped short, so the tail stands open by far more than a tenth.
        let mut open = looped.clone();
        let last = open.len() - 1;
        open[last] = [1.0, -0.3];
        assert!(refused(written(&open)).contains("tail is open by"));

        // Begun at the nose, which is neither layout.
        let from_nose: Vec<[f64; 2]> = top.iter().chain(bottom.iter().rev().skip(1)).copied().collect();
        assert!(refused(written(&from_nose)).contains("start and end at the tail"));
    }

    /// **A smoothed curve misses its points by what it was allowed and no more, and meets both
    /// ends exactly.** With nothing allowed it is the points.
    #[test]
    fn a_smoothed_curve_misses_by_what_it_is_allowed() {
        let sites: Vec<f64> = (0..40).map(|i| i as f64 * 0.1).collect();
        // A smooth shape with a small saw on top, as rounding would leave.
        let points: Vec<[f64; 2]> = sites
            .iter()
            .enumerate()
            .map(|(i, u)| [*u, (u * 0.7).sin() + if i % 2 == 0 { 2e-3 } else { -2e-3 }])
            .collect();
        assert_eq!(smoothed(&sites, &points, 0.0), points);
        let allowed = 38.0 * 4e-6;
        let at = smoothed(&sites, &points, allowed);
        let missed: f64 = at.iter().zip(&points).map(|(a, p)| (a[0] - p[0]).powi(2) + (a[1] - p[1]).powi(2)).sum();
        assert!((missed / allowed - 1.0).abs() < 1e-6, "missed by {missed}, allowed {allowed}");
        assert_eq!((at[0], at[39]), (points[0], points[39]), "the ends are met");
        // The saw is gone: from one point to the next the smoothed heights turn as the shape
        // under the saw does, which is less than half of what the points did.
        let turning = |heights: &[[f64; 2]]| -> f64 {
            heights.windows(3).map(|w| (w[2][1] - 2.0 * w[1][1] + w[0][1]).abs()).sum()
        };
        let under: Vec<[f64; 2]> = sites.iter().map(|u| [*u, (u * 0.7).sin()]).collect();
        assert!(turning(&at) < turning(&under) * 1.05, "{} where the shape itself turns {}", turning(&at), turning(&under));
        assert!(turning(&points) > turning(&under) * 2.0, "and the saw was there to take out: {}", turning(&points));
    }

    /// **The natural spline through points leaves and arrives without bending**, and passes
    /// through each of them.
    #[test]
    fn the_natural_spline_meets_its_points_and_does_not_bend_at_its_ends() {
        let sites: Vec<f64> = (0..9).map(|i| (i as f64).powf(1.3)).collect();
        let points: Vec<[f64; 2]> = sites.iter().map(|u| [u.cos() * 3.0, (u * 0.5).sin()]).collect();
        let spline = natural_through(&sites, &points);
        for (u, want) in sites.iter().zip(&points) {
            let p = spline.point(*u);
            assert!((p[0] - want[0]).abs() < 1e-12 && (p[1] - want[1]).abs() < 1e-12, "at {u}");
        }
        for end in [sites[0], sites[8]] {
            let (_, _, second) = spline.at(end);
            assert!(second[0].abs() < 1e-9 && second[1].abs() < 1e-9, "bending at {end}: {second:?}");
        }
    }

    /// **A table's rounding is the step its heights are printed in**, which its places alone do
    /// not say: a fifth place that is always nought is a table rounded to the fourth, and one
    /// that is nought or five is rounded to five of the fifth.
    #[test]
    fn the_step_is_what_the_heights_have_in_common() {
        let (top, bottom) = lens(12);
        let looped: Vec<[f64; 2]> = top.iter().rev().chain(bottom.iter().skip(1)).copied().collect();
        let file = |write: &dyn Fn(f64) -> String| -> String {
            looped.iter().map(|p| format!("{:.5} {}\n", p[0], write(p[1]))).collect()
        };
        let read = |text: String| read_coordinates(&text).expect("it reads").half_digit;
        assert_eq!(read(file(&|y| format!("{y:.5}"))), 0.5e-5, "five places, all of them used");
        let fourth = read(file(&|y| format!("{y:.4}0")));
        assert!((fourth - 0.5e-4).abs() < 1e-12, "a fifth place that is always nought: {fourth}");
        let fives = read(file(&|y| format!("{:.5}", (y / 5e-5).round() * 5e-5)));
        assert!((fives - 2.5e-5).abs() < 1e-12, "a fifth place that is nought or five: {fives}");
        // The same heights in other units keep the step in those units.
        let larger = read(file(&|y| format!("{:.3}", (y * 100.0 / 5e-3).round() * 5e-3)));
        assert!((larger - 2.5e-3).abs() < 1e-12, "{larger}");
        assert_eq!(printed_step([0.5, 0.25].into_iter(), 12), 1e-12, "too many places to count in");
        assert_eq!(printed_step([0.0, 0.0].into_iter(), 3), 1e-3, "nothing but noughts");
        // A few heights off the step do not set it: forty in steps of six, and two that are not.
        let mostly = |odd: usize| (1..=40).map(|k| k as f64 * 6e-5).chain([0.01001, 0.01003, 0.01007].into_iter().take(odd));
        assert!((printed_step(mostly(2), 5) - 6e-5).abs() < 1e-12, "two in forty-two are spared");
        assert_eq!(printed_step(mostly(3), 5), 1e-5, "three are too many to spare");
        // Numbers too large to list the divisors of share what goes into every one of them.
        assert!((printed_step([123456.78, 0.02].into_iter(), 2) - 0.02).abs() < 1e-12);
    }

    /// **The places a number was printed to**, which is where its last digit stands.
    #[test]
    fn the_places_of_a_printed_number() {
        for (word, want) in [("0.01230", 5), ("1", 0), ("-.5", 1), ("1.23e-2", 4), ("1.5E2", 0), ("12.", 0)] {
            assert_eq!(places(word), want, "{word}");
        }
        assert_eq!(two_numbers("1.0000  -0.00126"), Some(([1.0, -0.00126], 5)));
        assert_eq!(two_numbers("1.0,0.5"), Some(([1.0, 0.5], 1)));
        assert_eq!(two_numbers("NACA 2412"), None);
        assert_eq!(two_numbers("1 2 3"), None);
        assert_eq!(two_numbers("nan 1"), None);
    }
}
