// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! `Camera::screen_rect`: the stretch of a frame a program is marched over when it draws only
//! the bodies in a box. A ray left out of it is a ray whose body is not drawn, so the one thing
//! it must never do is leave out a pixel whose ray meets the box.

use fieldform_gpu::Camera;
use nalgebra::{Point3, Vector3};

/// The ray through the middle of pixel `(x, y)`, as the camera's shader casts it.
fn ray(camera: &Camera, x: u32, y: u32, width: u32, height: u32) -> (Point3<f64>, Vector3<f64>) {
    let u = (f64::from(x) + 0.5) / f64::from(width) * 2.0 - 1.0;
    let v = 1.0 - (f64::from(y) + 0.5) / f64::from(height) * 2.0;
    let across = camera.right * (u * camera.half_height * camera.aspect) + camera.up * (v * camera.half_height);
    if camera.orthographic {
        (camera.eye + across, camera.forward)
    } else {
        (camera.eye, (camera.forward + across).normalize())
    }
}

/// Whether a ray meets a box, by its slabs.
fn meets(origin: Point3<f64>, dir: Vector3<f64>, lo: Point3<f64>, hi: Point3<f64>) -> bool {
    let (mut near, mut far) = (0.0_f64, f64::INFINITY);
    for axis in 0..3 {
        if dir[axis].abs() < 1e-12 {
            if origin[axis] < lo[axis] || origin[axis] > hi[axis] {
                return false;
            }
            continue;
        }
        let (a, b) = ((lo[axis] - origin[axis]) / dir[axis], (hi[axis] - origin[axis]) / dir[axis]);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    near <= far
}

#[test]
fn a_boxs_stretch_of_the_frame_holds_every_ray_that_meets_it() {
    let scene = (Point3::new(-60.0, -40.0, -30.0), Point3::new(90.0, 70.0, 50.0));
    let boxes = [
        (Point3::new(-5.0, -5.0, -10.0), Point3::new(5.0, 5.0, 10.0)),
        (Point3::new(60.0, 40.0, 20.0), Point3::new(88.0, 68.0, 48.0)),
        (Point3::new(-58.0, -38.0, -28.0), Point3::new(-40.0, 10.0, -20.0)),
        // Most of the scene, and a sliver.
        (Point3::new(-50.0, -30.0, -25.0), Point3::new(80.0, 60.0, 45.0)),
        (Point3::new(10.0, 10.0, 10.0), Point3::new(10.5, 40.0, 10.5)),
        // Off to one side of everything the camera frames.
        (Point3::new(900.0, 0.0, 0.0), Point3::new(910.0, 10.0, 10.0)),
    ];
    let mut smaller_than_the_frame = 0;
    for (width, height) in [(720, 405), (240, 135), (333, 211)] {
        for orthographic in [false, true] {
            let mut camera = Camera::framing(scene, f64::from(width) / f64::from(height));
            camera.orthographic = orthographic;
            for (lo, hi) in boxes {
                let (left, top, across, down) = camera.screen_rect((lo, hi), width, height);
                assert!(left % 8 == 0 && top % 8 == 0, "it begins on a tile");
                assert!(left + across <= width && top + down <= height, "it lies in the frame");
                smaller_than_the_frame += usize::from(across * down < width * height / 2);
                for y in 0..height {
                    for x in 0..width {
                        let inside = x >= left && x < left + across && y >= top && y < top + down;
                        if !inside {
                            let (origin, dir) = ray(&camera, x, y, width, height);
                            assert!(
                                !meets(origin, dir, lo, hi),
                                "pixel ({x}, {y}) of {width}x{height} meets the box {lo:?}..{hi:?} and is outside \
                                 ({left}, {top}, {across}, {down}); orthographic {orthographic}"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(smaller_than_the_frame > 12, "and it is worth having: {smaller_than_the_frame} stretches under half a frame");

    // A box with a corner behind the eye spans nothing useful: the whole frame.
    let camera = Camera::framing(scene, 16.0 / 9.0);
    let about_the_eye = (camera.eye - Vector3::repeat(5.0), camera.eye + Vector3::repeat(5.0));
    assert_eq!(camera.screen_rect(about_the_eye, 720, 405), (0, 0, 720, 405));
}
