#pragma once
// fieldform addition (listed in vendor/OPENCASCADE_VENDOR.md): what the B-rep export needs of
// the kernel and upstream's binding does not offer.
//
// **Every function here answers a null shape instead of throwing.** A C++ exception that
// reaches Rust aborts the process, and an export tries constructions that are allowed to fail --
// a fillet the kernel cannot build, a boolean of surfaces that only touch -- where the right
// answer is the next thing to try, not a dead worker. So each body is one `try`, and "it did
// not work" comes back as a value.
#include "rust/cxx.h"
#include <BOPAlgo_Tools.hxx>
#include <BOPTools_AlgoTools.hxx>
#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepAlgoAPI_BooleanOperation.hxx>
#include <BRepAlgoAPI_Common.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepAlgoAPI_Fuse.hxx>
#include <BRepAlgoAPI_Splitter.hxx>
#include <BRepBuilderAPI_MakeEdge.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakeSolid.hxx>
#include <BRepBuilderAPI_Sewing.hxx>
#include <BRepBuilderAPI_Transform.hxx>
#include <BRepCheck.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepCheck_ListOfStatus.hxx>
#include <BRepCheck_Result.hxx>
#include <BRepFilletAPI_MakeChamfer.hxx>
#include <BRepFilletAPI_MakeFillet.hxx>
#include <BRepGProp.hxx>
#include <BRepLib.hxx>
#include <BRepOffsetAPI_MakeOffset.hxx>
#include <BRepPrimAPI_MakePrism.hxx>
#include <BRepPrimAPI_MakeRevol.hxx>
#include <BRep_Tool.hxx>
#include <GCPnts_AbscissaPoint.hxx>
#include <GProp_GProps.hxx>
#include <GeomAbs_Shape.hxx>
#include <GeomConvert_ApproxCurve.hxx>
#include <Geom_BSplineCurve.hxx>
#include <Geom_BSplineSurface.hxx>
#include <BRepTools_ReShape.hxx>
#include <BRepTools_WireExplorer.hxx>
#include <BRep_Builder.hxx>
#include <Geom_OffsetCurve.hxx>
#include <Geom_TrimmedCurve.hxx>
#include <ShapeAnalysis_FreeBounds.hxx>
#include <ShapeFix_Shape.hxx>
#include <ShapeAnalysis_ShapeTolerance.hxx>
#include <TopoDS_Compound.hxx>
#include <ShapeUpgrade_ShapeDivideClosed.hxx>
#include <BRepBuilderAPI_Copy.hxx>
#include <BRepTools.hxx>
#include <GeomConvert.hxx>
#include <Geom_RectangularTrimmedSurface.hxx>
#include <Geom_SurfaceOfRevolution.hxx>
#include <Geom2d_Curve.hxx>
#include <ShapeConstruct_ProjectCurveOnSurface.hxx>
#include <ShapeUpgrade_UnifySameDomain.hxx>
#include <TColStd_Array1OfInteger.hxx>
#include <TColStd_Array1OfReal.hxx>
#include <TColStd_Array2OfReal.hxx>
#include <TColgp_Array1OfPnt.hxx>
#include <TColgp_Array2OfPnt.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_HSequenceOfShape.hxx>
#include <TopTools_IndexedDataMapOfShapeListOfShape.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopTools_ListOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Wire.hxx>
#include <TopoDS_Vertex.hxx>
#include <TopoDS_Shape.hxx>
#include <map>
#include <sstream>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gp_Ax1.hxx>
#include <gp_Trsf.hxx>
#include <gp_Vec.hxx>
#include <memory>
#include <vector>

namespace fieldform_export {

inline std::unique_ptr<TopoDS_Shape> none() { return std::unique_ptr<TopoDS_Shape>(new TopoDS_Shape()); }
inline std::unique_ptr<TopoDS_Shape> some(const TopoDS_Shape &s) {
  return std::unique_ptr<TopoDS_Shape>(new TopoDS_Shape(s));
}

// A full knot vector, each knot written as often as it counts, as the distinct knots and how
// often each counts -- which is how the kernel keeps one.
inline void collapse(rust::Slice<const double> full, std::vector<double> &knots, std::vector<int> &mults) {
  for (double k : full) {
    if (!knots.empty() && std::abs(k - knots.back()) <= 1e-12 * (1.0 + std::abs(k))) {
      mults.back() += 1;
    } else {
      knots.push_back(k);
      mults.push_back(1);
    }
  }
}

inline double volume_of(const TopoDS_Shape &shape) {
  GProp_GProps props;
  BRepGProp::VolumeProperties(shape, props);
  return props.Mass();
}

// A solid the right way out: a sweep of a face whose normal runs against the sweep comes out
// inside out, and a negative volume is how that shows.
inline TopoDS_Shape outward(const TopoDS_Shape &shape) {
  return volume_of(shape) < 0.0 ? shape.Reversed() : shape;
}

// The number of seam edges the last blended boolean found, for the caller's report.
inline int &seam_count() {
  static int count = 0;
  return count;
}

} // namespace fieldform_export

// An edge along a NURBS curve, given the way a document keeps one: the degree, the poles as
// x, y, z runs, a weight for each, and the knot vector in full.
//
// **The curve itself, not a fit of it.** Clamped before it becomes an edge, since a knot vector
// that does not repeat at its ends is a curve the kernel reads but several of its algorithms
// handle badly; clamping inserts knots and moves nothing.
inline std::unique_ptr<TopoDS_Shape> brep_edge_from_nurbs(int degree, rust::Slice<const double> xyz,
                                                         rust::Slice<const double> weights,
                                                         rust::Slice<const double> full_knots) {
  using namespace fieldform_export;
  try {
    const int n = static_cast<int>(xyz.size() / 3);
    std::vector<double> k;
    std::vector<int> m;
    collapse(full_knots, k, m);
    TColgp_Array1OfPnt poles(1, n);
    TColStd_Array1OfReal w(1, n);
    for (int i = 0; i < n; ++i) {
      poles.SetValue(i + 1, gp_Pnt(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]));
      w.SetValue(i + 1, weights[i]);
    }
    TColStd_Array1OfReal knots(1, static_cast<int>(k.size()));
    TColStd_Array1OfInteger mults(1, static_cast<int>(k.size()));
    for (int i = 0; i < static_cast<int>(k.size()); ++i) {
      knots.SetValue(i + 1, k[i]);
      mults.SetValue(i + 1, m[i]);
    }
    Handle(Geom_BSplineCurve) curve = new Geom_BSplineCurve(poles, w, knots, mults, degree, Standard_False);
    curve->Segment(curve->FirstParameter(), curve->LastParameter());
    BRepBuilderAPI_MakeEdge make(curve);
    if (!make.IsDone()) {
      return none();
    }
    return some(make.Edge());
  } catch (...) {
    return none();
  }
}

// The flat face a loop of edges bounds. The edges come in any order and any direction, as a
// compound; ends within `tolerance` of each other are one corner. Null unless they make exactly
// one closed loop lying in a plane.
inline std::unique_ptr<TopoDS_Shape> brep_profile_face(const TopoDS_Shape &edges, double tolerance) {
  using namespace fieldform_export;
  try {
    Handle(TopTools_HSequenceOfShape) loose = new TopTools_HSequenceOfShape();
    for (TopExp_Explorer it(edges, TopAbs_EDGE); it.More(); it.Next()) {
      loose->Append(it.Current());
    }
    Handle(TopTools_HSequenceOfShape) wires = new TopTools_HSequenceOfShape();
    ShapeAnalysis_FreeBounds::ConnectEdgesToWires(loose, tolerance, Standard_False, wires);
    if (wires->Length() != 1) {
      return none();
    }
    TopoDS_Wire wire = TopoDS::Wire(wires->Value(1));
    if (!BRep_Tool::IsClosed(wire)) {
      return none();
    }
    BRepBuilderAPI_MakeFace make(wire, Standard_True);
    if (!make.IsDone()) {
      return none();
    }
    return some(make.Face());
  } catch (...) {
    return none();
  }
}

// A face carried along a vector.
inline std::unique_ptr<TopoDS_Shape> brep_prism(const TopoDS_Shape &face, double dx, double dy, double dz) {
  using namespace fieldform_export;
  try {
    BRepPrimAPI_MakePrism make(face, gp_Vec(dx, dy, dz), Standard_True);
    if (!make.IsDone()) {
      return none();
    }
    return some(outward(make.Shape()));
  } catch (...) {
    return none();
  }
}

// A face turned about an axis, by `radians`; a full turn or more is the whole solid.
inline std::unique_ptr<TopoDS_Shape> brep_revolution(const TopoDS_Shape &face, double ox, double oy, double oz,
                                                    double ax, double ay, double az, double radians) {
  using namespace fieldform_export;
  try {
    gp_Ax1 axis(gp_Pnt(ox, oy, oz), gp_Dir(ax, ay, az));
    const double whole = 2.0 * M_PI;
    if (radians >= whole - 1e-12) {
      BRepPrimAPI_MakeRevol make(face, axis, Standard_True);
      if (!make.IsDone()) {
        return none();
      }
      return some(outward(make.Shape()));
    }
    BRepPrimAPI_MakeRevol make(face, axis, radians, Standard_True);
    if (!make.IsDone()) {
      return none();
    }
    return some(outward(make.Shape()));
  } catch (...) {
    return none();
  }
}

// A shape moved by a similarity: twelve numbers, the three rows of `x' = M x + t`, where `M` is
// a rotation or a reflection times one positive scale. The kernel keeps a cylinder a cylinder
// under any of these, which a general matrix would not.
inline std::unique_ptr<TopoDS_Shape> brep_transform(const TopoDS_Shape &shape, rust::Slice<const double> m) {
  using namespace fieldform_export;
  try {
    gp_Trsf t;
    t.SetValues(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11]);
    BRepBuilderAPI_Transform make(shape, t, Standard_True);
    if (!make.IsDone()) {
      return none();
    }
    return some(make.Shape());
  } catch (...) {
    return none();
  }
}

namespace fieldform_export {
// `op`: 0 joins, 1 takes `b` from `a`, 2 keeps what both hold.
inline std::unique_ptr<BRepAlgoAPI_BooleanOperation> run_boolean(const TopoDS_Shape &a, const TopoDS_Shape &b,
                                                                 int op, double fuzzy) {
  std::unique_ptr<BRepAlgoAPI_BooleanOperation> algo;
  if (op == 0) {
    algo.reset(new BRepAlgoAPI_Fuse());
  } else if (op == 1) {
    algo.reset(new BRepAlgoAPI_Cut());
  } else {
    algo.reset(new BRepAlgoAPI_Common());
  }
  TopTools_ListOfShape args, tools;
  args.Append(a);
  tools.Append(b);
  algo->SetArguments(args);
  algo->SetTools(tools);
  if (fuzzy > 0.0) {
    algo->SetFuzzyValue(fuzzy);
  }
  algo->Build();
  if (!algo->IsDone() || algo->HasErrors()) {
    algo.reset();
  }
  return algo;
}
} // namespace fieldform_export

// Two shapes combined with a hard edge where they cross.
inline std::unique_ptr<TopoDS_Shape> brep_boolean(const TopoDS_Shape &a, const TopoDS_Shape &b, int op,
                                                 double fuzzy) {
  using namespace fieldform_export;
  try {
    auto algo = run_boolean(a, b, op, fuzzy);
    if (!algo) {
      return none();
    }
    return some(algo->Shape());
  } catch (...) {
    return none();
  }
}

// The same, with the edges the two crossed in rounded to `radius`, or cut to a chamfer of that
// leg. **The kernel's own rolling-ball fillet**, which is the document's blend only where the
// two surfaces cross square; the caller measures the result against the field to find out.
// Null when the kernel cannot build it. How many seam edges there were is kept for
// `brep_last_seam_edges`; with none the plain boolean is the answer.
inline std::unique_ptr<TopoDS_Shape> brep_boolean_blended(const TopoDS_Shape &a, const TopoDS_Shape &b, int op,
                                                         double fuzzy, double radius, bool chamfer) {
  using namespace fieldform_export;
  try {
    seam_count() = 0;
    auto algo = run_boolean(a, b, op, fuzzy);
    if (!algo) {
      return none();
    }
    TopoDS_Shape joined = algo->Shape();
    TopTools_IndexedMapOfShape present;
    TopExp::MapShapes(joined, TopAbs_EDGE, present);
    std::vector<TopoDS_Edge> seams;
    for (const TopoDS_Shape &edge : algo->SectionEdges()) {
      if (present.Contains(edge)) {
        seams.push_back(TopoDS::Edge(edge));
      }
    }
    seam_count() = static_cast<int>(seams.size());
    if (seams.empty()) {
      return some(joined);
    }
    if (chamfer) {
      BRepFilletAPI_MakeChamfer make(joined);
      for (const TopoDS_Edge &edge : seams) {
        make.Add(radius, edge);
      }
      make.Build();
      if (!make.IsDone()) {
        return none();
      }
      return some(make.Shape());
    }
    BRepFilletAPI_MakeFillet make(joined);
    for (const TopoDS_Edge &edge : seams) {
      make.Add(radius, edge);
    }
    make.Build();
    if (!make.IsDone()) {
      return none();
    }
    return some(make.Shape());
  } catch (...) {
    return none();
  }
}

inline int brep_last_seam_edges() { return fieldform_export::seam_count(); }

// Every sharp edge of a shape rounded, or chamfered: the edges two different faces meet in at
// an angle. A cylinder's seam and a sphere's pole are not edges of the solid and are left.
inline std::unique_ptr<TopoDS_Shape> brep_soften_edges(const TopoDS_Shape &shape, double radius, bool chamfer) {
  using namespace fieldform_export;
  try {
    BRepLib::EncodeRegularity(shape);
    TopTools_IndexedDataMapOfShapeListOfShape faces_of;
    TopExp::MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, faces_of);
    std::vector<TopoDS_Edge> sharp;
    for (int i = 1; i <= faces_of.Extent(); ++i) {
      const TopoDS_Edge edge = TopoDS::Edge(faces_of.FindKey(i));
      const TopTools_ListOfShape &faces = faces_of.FindFromIndex(i);
      if (faces.Extent() != 2 || BRep_Tool::Degenerated(edge)) {
        continue;
      }
      const TopoDS_Face one = TopoDS::Face(faces.First());
      const TopoDS_Face two = TopoDS::Face(faces.Last());
      if (one.IsSame(two)) {
        continue;
      }
      if (BRep_Tool::Continuity(edge, one, two) != GeomAbs_C0) {
        continue;
      }
      sharp.push_back(edge);
    }
    if (sharp.empty()) {
      return some(shape);
    }
    if (chamfer) {
      BRepFilletAPI_MakeChamfer make(shape);
      for (const TopoDS_Edge &edge : sharp) {
        make.Add(radius, edge);
      }
      make.Build();
      if (!make.IsDone()) {
        return none();
      }
      return some(make.Shape());
    }
    BRepFilletAPI_MakeFillet make(shape);
    for (const TopoDS_Edge &edge : sharp) {
      make.Add(radius, edge);
    }
    make.Build();
    if (!make.IsDone()) {
      return none();
    }
    return some(make.Shape());
  } catch (...) {
    return none();
  }
}

// Faces that lie on one surface merged into one, and edges on one curve likewise: what a union
// of two halves leaves behind is a line across a face that means nothing.
inline std::unique_ptr<TopoDS_Shape> brep_unify(const TopoDS_Shape &shape) {
  using namespace fieldform_export;
  try {
    ShapeUpgrade_UnifySameDomain unify(shape, Standard_True, Standard_True, Standard_False);
    unify.Build();
    return some(unify.Shape());
  } catch (...) {
    return none();
  }
}

// Every face that closes on itself cut in two: a whole turn of a cylinder or of a revolution
// meets itself along a seam, and is cut along the seam and half way round. A reader that keeps
// no seams has to cut such a face somewhere, and where is its own business; cut here, the
// file says where. The surfaces are untouched.
inline std::unique_ptr<TopoDS_Shape> brep_closed_faces_halved(const TopoDS_Shape &shape) {
  using namespace fieldform_export;
  try {
    ShapeUpgrade_ShapeDivideClosed divide(shape);
    divide.SetNbSplitPoints(1);
    divide.Perform();
    return some(divide.Result());
  } catch (...) {
    return none();
  }
}

// Every face on a surface of revolution that goes less than the whole way round, laid on a
// rational B-spline patch of its own that covers what the face covers and no more. A half of a
// fuselage is then a surface that ends where the face does, along its own sides, and not a
// piece of a surface that closes on itself with the face's side on its seam: a reader that
// keeps to B-splines need not turn the revolution into one itself, nor decide which side of
// the seam a side of the face is on. The shape of the surface is the same; how a point is
// reckoned round it is not, so each edge's curve on the surface is found again from the edge's
// own curve. A copy is changed and the shape given is left alone.
inline std::unique_ptr<TopoDS_Shape> brep_revolutions_as_patches(const TopoDS_Shape &shape) {
  using namespace fieldform_export;
  try {
    BRepBuilderAPI_Copy copier(shape, Standard_True, Standard_False);
    TopoDS_Shape out = copier.Shape();
    BRep_Builder builder;
    for (TopExp_Explorer faces(out, TopAbs_FACE); faces.More(); faces.Next()) {
      TopoDS_Face face = TopoDS::Face(faces.Current());
      TopLoc_Location place;
      Handle(Geom_Surface) basis = BRep_Tool::Surface(face, place);
      if (basis.IsNull() || !place.IsIdentity()) {
        continue;
      }
      if (basis->IsKind(STANDARD_TYPE(Geom_RectangularTrimmedSurface))) {
        basis = Handle(Geom_RectangularTrimmedSurface)::DownCast(basis)->BasisSurface();
      }
      if (!basis->IsKind(STANDARD_TYPE(Geom_SurfaceOfRevolution))) {
        continue;
      }
      Standard_Real u0, u1, v0, v1;
      BRepTools::UVBounds(face, u0, u1, v0, v1);
      if (u1 - u0 > 2.0 * M_PI - 1e-9 || u1 - u0 < 1e-9 || v1 - v0 < 1e-12) {
        continue;
      }
      Handle(Geom_RectangularTrimmedSurface) cut = new Geom_RectangularTrimmedSurface(basis, u0, u1, v0, v1);
      Handle(Geom_BSplineSurface) patch = GeomConvert::SurfaceToBSplineSurface(cut);
      if (patch.IsNull()) {
        return none();
      }
      Handle(ShapeConstruct_ProjectCurveOnSurface) project = new ShapeConstruct_ProjectCurveOnSurface;
      project->Init(patch, 1e-7);
      std::vector<std::pair<TopoDS_Edge, Handle(Geom2d_Curve)>> laid;
      for (TopExp_Explorer edges(face, TopAbs_EDGE); edges.More(); edges.Next()) {
        TopoDS_Edge edge = TopoDS::Edge(edges.Current());
        Standard_Real first, last;
        Handle(Geom_Curve) curve = BRep_Tool::Curve(edge, first, last);
        Handle(Geom2d_Curve) on;
        if (curve.IsNull() || BRep_Tool::Degenerated(edge)) {
          // A side closed to a point has no curve of its own: its line across the surface
          // stays, the patch running between the same numbers as the face did.
          Standard_Real from, to;
          on = BRep_Tool::CurveOnSurface(edge, face, from, to);
        } else if (!project->Perform(curve, first, last, on)) {
          return none();
        }
        if (on.IsNull()) {
          return none();
        }
        laid.push_back(std::make_pair(edge, on));
      }
      builder.UpdateFace(face, patch, TopLoc_Location(), BRep_Tool::Tolerance(face));
      for (auto &one : laid) {
        builder.UpdateEdge(one.first, one.second, face, BRep_Tool::Tolerance(one.first));
        if (!BRep_Tool::Degenerated(one.first)) {
          builder.SameParameter(one.first, Standard_False);
          BRepLib::SameParameter(one.first, 1e-7);
        }
      }
    }
    return some(out);
  } catch (...) {
    return none();
  }
}

// Whether the kernel's own checker passes the shape: closed shells, edges on their faces,
// nothing crossing itself.
inline bool brep_is_valid(const TopoDS_Shape &shape) {
  try {
    if (shape.IsNull()) {
      return false;
    }
    BRepCheck_Analyzer check(shape);
    return check.IsValid();
  } catch (...) {
    return false;
  }
}

// What the kernel's checker holds against a shape, in its own words: each complaint with the
// kind of thing it is about and how many of them, and nothing when it passes. "Invalid" alone
// does not say whether a face crosses itself or two edges were joined a hair too far apart.
inline rust::String brep_check_report(const TopoDS_Shape &shape) {
  try {
    if (shape.IsNull()) {
      return rust::String("no shape");
    }
    BRepCheck_Analyzer check(shape);
    if (check.IsValid()) {
      return rust::String("");
    }
    static const char *kinds[] = {"compound", "compsolid", "solid", "shell", "face", "wire", "edge", "vertex", "shape"};
    std::map<std::string, int> seen;
    const auto note = [&seen](const TopoDS_Shape &about, const BRepCheck_ListOfStatus &list) {
      for (BRepCheck_ListIteratorOfListOfStatus it(list); it.More(); it.Next()) {
        if (it.Value() == BRepCheck_NoError) {
          continue;
        }
        std::ostringstream name;
        BRepCheck::Print(it.Value(), name);
        std::string said = name.str();
        while (!said.empty() && (said.back() == '\n' || said.back() == '\r' || said.back() == ' ')) {
          said.pop_back();
        }
        seen[std::string(kinds[about.ShapeType()]) + " " + said] += 1;
      }
    };
    TopTools_IndexedMapOfShape all;
    TopExp::MapShapes(shape, all);
    for (int i = 1; i <= all.Extent(); ++i) {
      const TopoDS_Shape &sub = all(i);
      const Handle(BRepCheck_Result) &result = check.Result(sub);
      if (result.IsNull()) {
        continue;
      }
      note(sub, result->Status());
      for (result->InitContextIterator(); result->MoreShapeInContext(); result->NextShapeInContext()) {
        note(sub, result->StatusOnShape());
      }
    }
    std::string out;
    for (const auto &entry : seen) {
      if (!out.empty()) {
        out += "; ";
      }
      out += entry.first + " x" + std::to_string(entry.second);
    }
    return rust::String(out.empty() ? "invalid, with no complaint against any part" : out);
  } catch (...) {
    return rust::String("the checker itself failed");
  }
}

// The volume the shape encloses, and not-a-number when it cannot be read.
//
// Integrated until each face's share is within a millionth of itself. The kernel's quick
// integral, which is what tells a solid from its inside-out twin above, was a hundredth of a
// percent out on a fuselage with wings -- as much as the whole of what was being measured, the
// material a blend adds.
inline double brep_volume(const TopoDS_Shape &shape) {
  try {
    GProp_GProps props;
    BRepGProp::VolumeProperties(shape, props, 1e-6);
    return props.Mass();
  } catch (...) {
    return std::nan("");
  }
}

// How many faces lie on each kind of surface, in the kernel's own order: plane, cylinder, cone,
// sphere, torus, Bezier, B-spline, revolution, extrusion, offset, other.
inline rust::Vec<std::int32_t> brep_surface_census(const TopoDS_Shape &shape) {
  rust::Vec<std::int32_t> counts;
  for (int i = 0; i < 11; ++i) {
    counts.push_back(0);
  }
  try {
    for (TopExp_Explorer it(shape, TopAbs_FACE); it.More(); it.Next()) {
      BRepAdaptor_Surface surface(TopoDS::Face(it.Current()), Standard_False);
      int kind = static_cast<int>(surface.GetType());
      if (kind < 0 || kind > 10) {
        kind = 10;
      }
      counts[kind] += 1;
    }
  } catch (...) {
  }
  return counts;
}

// A face on a NURBS surface, bounded by the surface's own four sides. Poles run `u` outermost:
// pole `(i, j)` is at `(i * count_v + j) * 3`. `weights` is empty for a surface with none.
inline std::unique_ptr<TopoDS_Shape> brep_face_from_nurbs(int degree_u, int degree_v, int count_u, int count_v,
                                                         rust::Slice<const double> xyz,
                                                         rust::Slice<const double> weights,
                                                         rust::Slice<const double> full_knots_u,
                                                         rust::Slice<const double> full_knots_v, double from_u,
                                                         double to_u) {
  using namespace fieldform_export;
  try {
    std::vector<double> ku, kv;
    std::vector<int> mu, mv;
    collapse(full_knots_u, ku, mu);
    collapse(full_knots_v, kv, mv);
    TColgp_Array2OfPnt poles(1, count_u, 1, count_v);
    TColStd_Array2OfReal w(1, count_u, 1, count_v);
    for (int i = 0; i < count_u; ++i) {
      for (int j = 0; j < count_v; ++j) {
        const size_t at = static_cast<size_t>(i * count_v + j);
        poles.SetValue(i + 1, j + 1, gp_Pnt(xyz[3 * at], xyz[3 * at + 1], xyz[3 * at + 2]));
        w.SetValue(i + 1, j + 1, weights.empty() ? 1.0 : weights[at]);
      }
    }
    TColStd_Array1OfReal knots_u(1, static_cast<int>(ku.size())), knots_v(1, static_cast<int>(kv.size()));
    TColStd_Array1OfInteger mults_u(1, static_cast<int>(ku.size())), mults_v(1, static_cast<int>(kv.size()));
    for (int i = 0; i < static_cast<int>(ku.size()); ++i) {
      knots_u.SetValue(i + 1, ku[i]);
      mults_u.SetValue(i + 1, mu[i]);
    }
    for (int i = 0; i < static_cast<int>(kv.size()); ++i) {
      knots_v.SetValue(i + 1, kv[i]);
      mults_v.SetValue(i + 1, mv[i]);
    }
    Handle(Geom_BSplineSurface) surface =
        new Geom_BSplineSurface(poles, w, knots_u, knots_v, mults_u, mults_v, degree_u, degree_v);
    // Cut to a run of `u`, when one is given: a loop's sheet is built a little past both ends
    // of the loop so that it is smooth across them, and only the loop itself is the face.
    if (to_u > from_u) {
      Standard_Real u1, u2, v1, v2;
      surface->Bounds(u1, u2, v1, v2);
      surface->Segment(from_u, to_u, v1, v2);
      // A loop's sheet comes back to where it began, but only to the arithmetic's last few
      // digits, and the kernel calls a surface closed at 1e-7. Left alone the face is a tube
      // with a slit down it a millionth of a millimetre wide: it cuts nothing in two and
      // sews to nothing. So where the two ends are the same row to a micron, they are made
      // the same row.
      const Standard_Integer last = surface->NbUPoles();
      bool same = true;
      for (Standard_Integer j = 1; j <= surface->NbVPoles(); ++j) {
        same = same && surface->Pole(1, j).Distance(surface->Pole(last, j)) < 1e-3;
      }
      if (same) {
        for (Standard_Integer j = 1; j <= surface->NbVPoles(); ++j) {
          surface->SetPole(last, j, surface->Pole(1, j));
        }
      }
    }
    BRepBuilderAPI_MakeFace make(surface, 1e-7);
    if (!make.IsDone()) {
      return none();
    }
    return some(make.Face());
  } catch (...) {
    return none();
  }
}

namespace fieldform_export {
// A shape with each edge that lies on an offset curve -- a curve defined as another curve moved
// sideways -- put on a B-spline within a millionth of a millimetre of it instead. The kernel
// leaves a parallel of a conic that way, and neither a STEP file nor a surface swept from it
// can say what it is: the writer leaves the reference empty.
inline TopoDS_Shape without_offset_curves(const TopoDS_Shape &shape) {
  Handle(BRepTools_ReShape) reshape = new BRepTools_ReShape();
  BRep_Builder builder;
  bool any = false;
  for (TopExp_Explorer it(shape, TopAbs_EDGE); it.More(); it.Next()) {
    const TopoDS_Edge edge = TopoDS::Edge(it.Current());
    Standard_Real first = 0.0, last = 0.0;
    Handle(Geom_Curve) curve = BRep_Tool::Curve(edge, first, last);
    if (curve.IsNull()) {
      continue;
    }
    Handle(Geom_Curve) basis = curve;
    while (basis->IsKind(STANDARD_TYPE(Geom_TrimmedCurve))) {
      basis = Handle(Geom_TrimmedCurve)::DownCast(basis)->BasisCurve();
    }
    if (!basis->IsKind(STANDARD_TYPE(Geom_OffsetCurve))) {
      continue;
    }
    Handle(Geom_TrimmedCurve) piece = new Geom_TrimmedCurve(curve, first, last);
    GeomConvert_ApproxCurve approx(piece, 1e-6, GeomAbs_C2, 400, 8);
    if (!approx.HasResult()) {
      continue;
    }
    Handle(Geom_BSplineCurve) spline = approx.Curve();
    TopoDS_Vertex from, to;
    TopExp::Vertices(edge, from, to);
    if (from.IsNull() || to.IsNull()) {
      continue;
    }
    builder.UpdateVertex(from, 1e-5);
    builder.UpdateVertex(to, 1e-5);
    BRepBuilderAPI_MakeEdge make(spline, from, to, spline->FirstParameter(), spline->LastParameter());
    if (!make.IsDone()) {
      continue;
    }
    TopoDS_Edge fresh = make.Edge();
    fresh.Orientation(edge.Orientation());
    reshape->Replace(edge, fresh);
    any = true;
  }
  return any ? reshape->Apply(shape) : shape;
}
} // namespace fieldform_export

// Planar faces grown or shrunk in their own plane: the parallel of each face's outline at
// `distance`, inward when negative, with arcs round the corners an outward one opens. What
// comes back is a compound of the faces the parallels bound, and an empty one where a face
// shrank to nothing, which is an answer and not a failure.
inline std::unique_ptr<TopoDS_Shape> brep_offset_planar(const TopoDS_Shape &faces, double distance) {
  using namespace fieldform_export;
  try {
    BRep_Builder builder;
    TopoDS_Compound all;
    builder.MakeCompound(all);
    for (TopExp_Explorer it(faces, TopAbs_FACE); it.More(); it.Next()) {
      BRepOffsetAPI_MakeOffset offset(TopoDS::Face(it.Current()), GeomAbs_Arc);
      offset.Perform(distance);
      if (!offset.IsDone()) {
        return none();
      }
      if (offset.Shape().IsNull()) {
        continue;
      }
      const TopoDS_Shape wires = without_offset_curves(offset.Shape());
      TopoDS_Shape made;
      if (!BOPAlgo_Tools::WiresToFaces(wires, made) || made.IsNull()) {
        continue;
      }
      for (TopExp_Explorer face(made, TopAbs_FACE); face.More(); face.Next()) {
        builder.Add(all, face.Current());
      }
    }
    return some(all);
  } catch (...) {
    return none();
  }
}

// The pieces of a shape's own faces that are still on the result of taking `tool` from it
// (`op` 1) or of keeping what the two hold in common (`op` 2): its skin as far as the operation
// left it, and none of the faces the operation laid bare. The kernel's own record of what
// became of each face says which is which, so nothing is judged by where it lies.
inline std::unique_ptr<TopoDS_Shape> brep_skin_after(const TopoDS_Shape &shape, const TopoDS_Shape &tool, int op,
                                                    double fuzzy) {
  using namespace fieldform_export;
  try {
    BRep_Builder builder;
    TopoDS_Compound all;
    builder.MakeCompound(all);
    // **A solid at a time.** A shape that is several solids touching along an edge -- a
    // revolve whose profile crosses its own axis is one -- came back from the kernel with
    // nothing in common with anything when it was asked whole.
    std::vector<TopoDS_Shape> parts;
    for (TopExp_Explorer solids(shape, TopAbs_SOLID); solids.More(); solids.Next()) {
      parts.push_back(solids.Current());
    }
    if (parts.empty()) {
      parts.push_back(shape);
    }
    for (const TopoDS_Shape &part : parts) {
      auto algo = run_boolean(part, tool, op, fuzzy);
      if (!algo) {
        return none();
      }
      TopTools_IndexedMapOfShape present;
      TopExp::MapShapes(algo->Shape(), TopAbs_FACE, present);
      TopTools_IndexedMapOfShape seen;
      for (TopExp_Explorer it(part, TopAbs_FACE); it.More(); it.Next()) {
        const TopoDS_Shape &face = it.Current();
        if (seen.Contains(face)) {
          continue;
        }
        seen.Add(face);
        if (algo->IsDeleted(face)) {
          continue;
        }
        const TopTools_ListOfShape &pieces = algo->Modified(face);
        if (pieces.IsEmpty()) {
          if (present.Contains(face)) {
            builder.Add(all, present.FindKey(present.FindIndex(face)));
          }
          continue;
        }
        for (const TopoDS_Shape &piece : pieces) {
          if (present.Contains(piece)) {
            builder.Add(all, present.FindKey(present.FindIndex(piece)));
          }
        }
      }
    }
    return some(all);
  } catch (...) {
    return none();
  }
}

// Where two solids' skins cross on the result of combining them, as the kernel found it: each
// run of seam edges joined end to end and walked in order. What comes back is one list of
// numbers, a run after a run: how many points, whether the run closes on itself (1 or 0), and
// then the points, three numbers each, about `spacing` apart. Empty when the boolean failed.
inline rust::Vec<double> brep_seam_points(const TopoDS_Shape &a, const TopoDS_Shape &b, int op, double fuzzy,
                                          double spacing) {
  using namespace fieldform_export;
  rust::Vec<double> out;
  try {
    auto algo = run_boolean(a, b, op, fuzzy);
    if (!algo) {
      return out;
    }
    TopTools_IndexedMapOfShape present;
    TopExp::MapShapes(algo->Shape(), TopAbs_EDGE, present);
    Handle(TopTools_HSequenceOfShape) edges = new TopTools_HSequenceOfShape();
    for (const TopoDS_Shape &edge : algo->SectionEdges()) {
      if (present.Contains(edge)) {
        edges->Append(edge);
      }
    }
    if (edges->IsEmpty()) {
      return out;
    }
    Handle(TopTools_HSequenceOfShape) wires;
    ShapeAnalysis_FreeBounds::ConnectEdgesToWires(edges, 1e-6, Standard_False, wires);
    if (wires.IsNull()) {
      return out;
    }
    for (int w = 1; w <= wires->Length(); ++w) {
      const TopoDS_Wire wire = TopoDS::Wire(wires->Value(w));
      std::vector<gp_Pnt> points;
      for (BRepTools_WireExplorer walk(wire); walk.More(); walk.Next()) {
        const TopoDS_Edge edge = walk.Current();
        BRepAdaptor_Curve curve(edge);
        const double from = curve.FirstParameter(), to = curve.LastParameter();
        const double length = GCPnts_AbscissaPoint::Length(curve, from, to);
        const int steps = std::max(1, static_cast<int>(std::ceil(length / std::max(spacing, 1e-6))));
        const bool backward = edge.Orientation() == TopAbs_REVERSED;
        // Every point but the edge's last, which is the next edge's first.
        for (int i = 0; i < steps; ++i) {
          const double along = static_cast<double>(i) / steps;
          const double u = backward ? to + (from - to) * along : from + (to - from) * along;
          points.push_back(curve.Value(u));
        }
        if (!walk.More()) {
          break;
        }
      }
      if (points.size() < 2) {
        continue;
      }
      // The end of the last edge, which closes the run when it is where the first began.
      TopoDS_Vertex first, last;
      TopExp::Vertices(wire, first, last);
      const bool closed = !first.IsNull() && !last.IsNull() && first.IsSame(last);
      if (!closed && !last.IsNull()) {
        points.push_back(BRep_Tool::Pnt(last));
      }
      out.push_back(static_cast<double>(points.size()));
      out.push_back(closed ? 1.0 : 0.0);
      for (const gp_Pnt &p : points) {
        out.push_back(p.X());
        out.push_back(p.Y());
        out.push_back(p.Z());
      }
    }
    return out;
  } catch (...) {
    return rust::Vec<double>();
  }
}

// Faces gathered into the groups that hang together by a shared side: how many groups there
// are, and each one as a compound.
inline int brep_face_group_count(const TopoDS_Shape &faces) {
  try {
    TopTools_ListOfShape blocks;
    BOPTools_AlgoTools::MakeConnexityBlocks(faces, TopAbs_EDGE, TopAbs_FACE, blocks);
    return blocks.Extent();
  } catch (...) {
    return 0;
  }
}

inline std::unique_ptr<TopoDS_Shape> brep_face_group(const TopoDS_Shape &faces, int index) {
  using namespace fieldform_export;
  try {
    TopTools_ListOfShape blocks;
    BOPTools_AlgoTools::MakeConnexityBlocks(faces, TopAbs_EDGE, TopAbs_FACE, blocks);
    int at = 0;
    for (const TopoDS_Shape &block : blocks) {
      if (at++ == index) {
        return some(block);
      }
    }
    return none();
  } catch (...) {
    return none();
  }
}

// The area of a shape's faces, or a negative number when it cannot be measured.
inline double brep_area(const TopoDS_Shape &shape) {
  try {
    GProp_GProps props;
    BRepGProp::SurfaceProperties(shape, props);
    return props.Mass();
  } catch (...) {
    return -1.0;
  }
}

// The loosest tolerance any vertex, edge or face of a shape carries: how far apart the kernel
// itself says two things it calls joined may be. A sewn solid is as good as this number.
inline double brep_loosest_tolerance(const TopoDS_Shape &shape) {
  try {
    ShapeAnalysis_ShapeTolerance tolerance;
    return tolerance.Tolerance(shape, 1);
  } catch (...) {
    return -1.0;
  }
}

// A shape cut into pieces by faces that cross it: every piece is kept, as a compound.
inline std::unique_ptr<TopoDS_Shape> brep_split(const TopoDS_Shape &shape, const TopoDS_Shape &cutters,
                                               double fuzzy) {
  using namespace fieldform_export;
  try {
    BRepAlgoAPI_Splitter split;
    TopTools_ListOfShape args, tools;
    args.Append(shape);
    for (TopExp_Explorer it(cutters, TopAbs_FACE); it.More(); it.Next()) {
      tools.Append(it.Current());
    }
    split.SetArguments(args);
    split.SetTools(tools);
    if (fuzzy > 0.0) {
      split.SetFuzzyValue(fuzzy);
    }
    split.Build();
    if (!split.IsDone() || split.HasErrors()) {
      return none();
    }
    return some(split.Shape());
  } catch (...) {
    return none();
  }
}

// The solid a set of faces encloses once their shared sides are sewn, within `tolerance`. Null
// unless they close into one shell; how many sides were left unshared is then what
// `brep_last_seam_edges` answers, which is the first thing to know about a shell that did not.
inline std::unique_ptr<TopoDS_Shape> brep_solid_from_faces(const TopoDS_Shape &faces, double tolerance) {
  using namespace fieldform_export;
  try {
    BRepBuilderAPI_Sewing sew(tolerance);
    for (TopExp_Explorer it(faces, TopAbs_FACE); it.More(); it.Next()) {
      sew.Add(it.Current());
    }
    sew.Perform();
    seam_count() = sew.NbFreeEdges();
    TopoDS_Shape sewn = sew.SewedShape();
    TopExp_Explorer shells(sewn, TopAbs_SHELL);
    if (!shells.More()) {
      return none();
    }
    TopoDS_Shell shell = TopoDS::Shell(shells.Current());
    shells.Next();
    if (shells.More() || !BRep_Tool::IsClosed(shell)) {
      return none();
    }
    BRepBuilderAPI_MakeSolid make(shell);
    if (!make.IsDone()) {
      return none();
    }
    const TopoDS_Shape solid = outward(make.Solid());
    // Sewing joins two edges by keeping one and laying it on the other's face, and on a
    // closed surface -- the wall of a bore -- it can lay it a whole turn out, which the
    // checker then reads as a wire crossing itself. The kernel's own healing puts that right;
    // it is asked only when the checker has refused the solid, and its answer is taken only if
    // it is one solid the checker passes.
    if (!BRepCheck_Analyzer(solid).IsValid()) {
      Handle(ShapeFix_Shape) heal = new ShapeFix_Shape(solid);
      heal->Perform();
      const TopoDS_Shape healed = heal->Shape();
      if (!healed.IsNull()) {
        TopExp_Explorer solids(healed, TopAbs_SOLID);
        if (solids.More()) {
          const TopoDS_Shape first = solids.Current();
          solids.Next();
          if (!solids.More() && BRepCheck_Analyzer(first).IsValid()) {
            return some(outward(first));
          }
        }
      }
    }
    return some(solid);
  } catch (...) {
    return none();
  }
}
