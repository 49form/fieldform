// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The document model — what gets saved, scripted, and exchanged.
//!
//! Two structural decisions shape everything here, both settled in the architecture notes
//! (the commercial-readiness design note):
//!
//! **The two-layer model.** Cage editing is direct and destructive — the cage's current state
//! is the truth, nothing replays. Curves, parameters and the composition graph are parametric:
//! stored, and re-evaluated when their inputs change. Fields are the currency between them.
//!
//! **Lexical scope.** An object has exactly one owning scope, and a scope may reference its
//! own objects and any ancestor's — never a sibling's, never a descendant's. Acyclic by
//! construction. v1 has a single scope (the document); assemblies add levels later without a
//! format break, because [`Part`]s already declare named inputs for a parent to bind.
//!
//! Together those are why element identity never became necessary: nothing replays polygon
//! operations, so no node ever needs to re-find "face 7" after an edit. Vertices and faces
//! stay plain indices; only [`id`]'s few durable things get stable identities.

pub mod airfoil;
mod import;
mod place;
mod turn;
mod curve;
mod document;
mod ends;
mod expression;
mod written;
mod eye;
mod frame;
mod helix;
mod hole;
mod sweep;
mod surface_read;
mod lighting;
mod curve_slot;
mod outline;
mod corners;
mod law;
mod loft;
mod sides;
mod graph;
pub mod id;
mod material;
mod mesh;
mod ownership;
mod patch;
pub mod relation;
mod sketch;
mod surface_axis;
mod surface_point;
mod output;
mod section_cut;
mod comb;
mod notebook;
mod unit;

pub use curve::{Curve, CurveData, CurveError, JOINED_MM};
pub use relation::{CurveEnd, End, JointContinuity, Relation, RelationError, RelationRecord};
pub use surface_axis::{ResolvedSurfaceAxis, SurfaceAxis};
pub use sketch::{Laid, Sketch, ON_PLANE_MM};
pub use airfoil::{Airfoil, AirfoilError, AirfoilShape, AirfoilValues};
pub use surface_point::{across, Facing, Guide, GuideFrame, Solved, SurfacePoint};
pub use import::StepOptions;
pub use document::{
    Document, ExpressionError, EyeFlag, GraphLayout, ImportSettings, ImportSource, InputKind, InputPort,
    ListReadings, LockBroken, Nesting, NodeMeta, ParamValue, Parameter, ParameterError, Part, RenameError,
};
pub use expression::{
    BinOp, EvalError, Expr, Expression, Function, Highlight, Name, ParseError, Piece, Program, highlight_field,
    highlight_in, parse_error_end,
};
pub use written::{Written, WrittenClaim, WrittenDivisor};
pub use eye::{
    drawn_graph, draws_as_overlay_in, eye_flag_by, eye_flag_in, is_visible_among, is_visible_in,
    shown_ingredients_in,
};
pub use graph::{
    no_turn, Attractor, Turn,
    Axis, Banding, BooleanOp, CellMap, Continuity, Critical, Family, Graph,
    LatticeCell,
    Fillet, LatticePhase, Node, Operand, ParamRef, PatternKind, RampShape, RimEnds, Rims,
    UnknownNode, uniform_factor,
    Unrecognised,
    // The count resolver and its refusals. One way a `Node::Pattern`'s count becomes an integer,
    // reachable by every crate that reads one — see `pattern_count`.
    pattern_count, CountError, CountFit, PATTERN_COUNT_MAX,
    // What a pattern can do beyond repeating a body evenly — see `PatternOptions`.
    PatternOptions, PatternSecond, Spacing, FULL_TURN_DEGREES,
};
pub use ends::Ends;
pub use frame::Frame;
pub use helix::{thread_designation, CoilSection, CoilSize, Hand, THREAD_TABLE};
pub use hole::{
    clearance_hole, clearances_of, counterbore_for, countersink_for, thread_cleared_by, thread_size,
    Fit, HoleDepth, HoleKind, HoleTip, CLEARANCE_TABLE, COUNTERBORE_TABLE, COUNTERSINK_TABLE,
};
pub use sweep::{Section, Sweep};
pub use curve_slot::CurveSlot;
pub use outline::{Outline, WallEnds, WallSide};
pub use corners::{Corners, MITRE_LIMIT};
pub use law::{SweepLaw, Taper};
pub use loft::LoftSmooth;
pub use sides::{AngleSides, Sides};
pub use id::{
    AirfoilId, CageId, CurveId, ExportId, MeshId, NodeId, ParamId, PartId, QuadMeshId, RelationId,
    SaveImageId, SectionCutId, TessellationId, CombId, ReadId, NotebookSectionId, LightId,
};
pub use notebook::{
    Declared, ModelInput, Notebook, NotebookSection, SectionError, SectionMember, SectionRow, ANY, BODY, NEW_SECTION,
};
pub use surface_read::{CurvatureMeasure, ReadKind, SurfaceRead};
pub use lighting::{LightKind, LightRig, RigLight, ShadowPlane};
pub use section_cut::SectionCut;
pub use comb::{
    curvature_vector, fitted_scale, fitted_scale_outline, fitted_scale_path, path_backwards, read_comb,
    read_comb_path, read_outline_comb, CombReading, CombSection, CurvatureComb, JointReading, OutlineRun,
    OutlineSample, Tooth,
};
pub use output::{
    Capture, Export, ImageBackground, ImageFormat, ImageQuality, MeshDetail, MeshTolerance,
    SaveImage, Tessellation,
};
// `MaterialValues` is named by nothing outside, but the application is handed one in every
// `Preset::material` it turns into a `Material`, and a type another crate receives is one it
// should be able to name, which only the root can promise now that `material` is private.
pub use material::{Channel, Kind, Material, MaterialValues, Preset};

pub use patch::{
    square, Patch, PatchData, PatchDirection, PatchError, PatchPoint, PatchSide, Square, SquareCurves,
    SquareEdge, SquareError, PATCH_DEGREE_MAX, PATCH_DEGREE_MIN,
};
pub use place::Place;
pub use mesh::MeshData;
pub use ownership::{BlockKey, Ownership, OwnershipChange};
pub use unit::Unit;
