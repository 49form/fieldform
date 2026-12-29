//! fieldform addition: what the B-rep export needs of the kernel. See `include/b_rep_export.hxx`,
//! which says why every one of these answers a null shape rather than throwing.
pub use inner::*;

#[cxx::bridge]
mod inner {
    unsafe extern "C++" {
        include!("opencascade-sys/include/b_rep_export.hxx");

        type TopoDS_Shape = crate::topo_ds::TopoDS_Shape;

        pub fn brep_edge_from_nurbs(
            degree: i32,
            xyz: &[f64],
            weights: &[f64],
            full_knots: &[f64],
        ) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_profile_face(edges: &TopoDS_Shape, tolerance: f64) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_prism(face: &TopoDS_Shape, dx: f64, dy: f64, dz: f64) -> UniquePtr<TopoDS_Shape>;

        #[allow(clippy::too_many_arguments)]
        pub fn brep_revolution(
            face: &TopoDS_Shape,
            ox: f64,
            oy: f64,
            oz: f64,
            ax: f64,
            ay: f64,
            az: f64,
            radians: f64,
        ) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_transform(shape: &TopoDS_Shape, rows: &[f64]) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_boolean(
            a: &TopoDS_Shape,
            b: &TopoDS_Shape,
            op: i32,
            fuzzy: f64,
        ) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_boolean_blended(
            a: &TopoDS_Shape,
            b: &TopoDS_Shape,
            op: i32,
            fuzzy: f64,
            radius: f64,
            chamfer: bool,
        ) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_last_seam_edges() -> i32;

        pub fn brep_soften_edges(
            shape: &TopoDS_Shape,
            radius: f64,
            chamfer: bool,
        ) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_unify(shape: &TopoDS_Shape) -> UniquePtr<TopoDS_Shape>;
        pub fn brep_closed_faces_halved(shape: &TopoDS_Shape) -> UniquePtr<TopoDS_Shape>;
        pub fn brep_revolutions_as_patches(shape: &TopoDS_Shape) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_is_valid(shape: &TopoDS_Shape) -> bool;
        pub fn brep_check_report(shape: &TopoDS_Shape) -> String;

        pub fn brep_volume(shape: &TopoDS_Shape) -> f64;

        pub fn brep_surface_census(shape: &TopoDS_Shape) -> Vec<i32>;

        #[allow(clippy::too_many_arguments)]
        pub fn brep_face_from_nurbs(
            degree_u: i32,
            degree_v: i32,
            count_u: i32,
            count_v: i32,
            xyz: &[f64],
            weights: &[f64],
            full_knots_u: &[f64],
            full_knots_v: &[f64],
            from_u: f64,
            to_u: f64,
        ) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_split(shape: &TopoDS_Shape, cutters: &TopoDS_Shape, fuzzy: f64) -> UniquePtr<TopoDS_Shape>;

        pub fn brep_offset_planar(faces: &TopoDS_Shape, distance: f64) -> UniquePtr<TopoDS_Shape>;
        pub fn brep_skin_after(shape: &TopoDS_Shape, tool: &TopoDS_Shape, op: i32, fuzzy: f64) -> UniquePtr<TopoDS_Shape>;
        pub fn brep_seam_points(a: &TopoDS_Shape, b: &TopoDS_Shape, op: i32, fuzzy: f64, spacing: f64) -> Vec<f64>;
        pub fn brep_face_group_count(faces: &TopoDS_Shape) -> i32;
        pub fn brep_face_group(faces: &TopoDS_Shape, index: i32) -> UniquePtr<TopoDS_Shape>;
        pub fn brep_area(shape: &TopoDS_Shape) -> f64;
        pub fn brep_loosest_tolerance(shape: &TopoDS_Shape) -> f64;

        pub fn brep_solid_from_faces(faces: &TopoDS_Shape, tolerance: f64) -> UniquePtr<TopoDS_Shape>;
    }
}
