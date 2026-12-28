// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! A point that lies exactly on a cone's surface has that face's normal, on the card.
//!
//! The cone's normal is the unit offset from the nearest feature, the slant or a cap, which on
//! the surface itself is nought and has no direction. In `f32` a hit lands there exactly often
//! enough to see: 28 of 325,000 hits of a vase whose body holds a cone came back with a normal
//! of nought, which `normalize` turns into a NaN that the lighting paints as whatever a NaN comes
//! to. The points below are chosen so the arithmetic is exact and the offset is nought, which
//! is the case the march found by accident.
//!
//! No adapter is a skip, said out loud, as in `the_shaded_pass_survives_every_lighting_path`.

use std::io::Write;

use fieldform_gpu::PRELUDE;

/// A cone about Z with radius 2 at `z = -1` and 1 at `z = +1`: the slant runs through
/// `(1.5, 0)` and `(1.25, 0.5)` in the (radial, axial) plane, and both are exact in `f32`.
const BOTTOM: f32 = 2.0;
const TOP: f32 = 1.0;
const HEIGHT: f32 = 2.0;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

/// `axis_cone_normal` at each point, read back from the card.
fn normals_on_the_card(device: &wgpu::Device, queue: &wgpu::Queue, points: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let source = format!(
        "{PRELUDE}\n\
         @group(0) @binding(0) var<storage, read> points: array<vec4<f32>>;\n\
         @group(0) @binding(1) var<storage, read_write> normals: array<vec4<f32>>;\n\
         @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
         \x20   let n = axis_cone_normal(points[id.x].xyz, {BOTTOM:?}, {TOP:?}, {HEIGHT:?});\n\
         \x20   normals[id.x] = vec4<f32>(n, 0.0);\n\
         }}\n"
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cone normal probe"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cone normal probe"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes = std::mem::size_of_val(points) as u64;
    let input = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("points"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&input, 0, bytemuck::cast_slice(points));
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("normals"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let back = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("normals back"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cone normal probe"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(points.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &back, 0, bytes);
    queue.submit(Some(encoder.finish()));
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).expect("the card answers");
    let read = bytemuck::cast_slice::<u8, [f32; 4]>(&back.slice(..).get_mapped_range()).to_vec();
    back.unmap();
    read
}

#[test]
fn a_point_on_a_cones_surface_has_its_faces_normal() {
    let Some((device, queue)) = device() else {
        let _ = writeln!(std::io::stderr(), "no GPU adapter: skipping the cone's normal on the card");
        return;
    };
    // The slant's outward normal in the (radial, axial) plane: square to the side, which runs
    // from (BOTTOM, -h) to (TOP, +h).
    let side = {
        let (r, z) = (HEIGHT, BOTTOM - TOP);
        let l = (r * r + z * z).sqrt();
        (r / l, z / l)
    };
    let cases: [([f32; 3], [f32; 3], &str); 7] = [
        ([1.5, 0.0, 0.0], [side.0, 0.0, side.1], "on the slant, half way up"),
        ([0.0, 1.5, 0.0], [0.0, side.0, side.1], "on the slant, turned a quarter"),
        ([1.25, 0.0, 0.5], [side.0, 0.0, side.1], "on the slant, three quarters up"),
        ([0.5, 0.0, 1.0], [0.0, 0.0, 1.0], "on the top cap"),
        ([1.0, 0.0, -1.0], [0.0, 0.0, -1.0], "on the bottom cap"),
        // Off the surface the answer was always right, and must stay what it was.
        ([1.75, 0.0, 0.0], [side.0, 0.0, side.1], "outside the slant"),
        ([0.0, 0.0, 1.5], [0.0, 0.0, 1.0], "above the top cap"),
    ];
    let points: Vec<[f32; 4]> = cases.iter().map(|(p, _, _)| [p[0], p[1], p[2], 0.0]).collect();
    let normals = normals_on_the_card(&device, &queue, &points);
    for ((_, want, what), got) in cases.iter().zip(&normals) {
        let apart = (0..3).map(|i| (got[i] - want[i]).abs()).fold(0.0_f32, f32::max);
        assert!(
            apart < 1e-5,
            "{what}: the card's normal is {:?}, the face's is {want:?}",
            &got[..3]
        );
    }
}
