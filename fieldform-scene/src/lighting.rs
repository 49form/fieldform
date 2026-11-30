// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 49form
//! The light-and-shadow block: the document's own lights, and the plane their shadows fall on.
//!
//! **One block, one shadow plane, up to five lights** (the owner, 2026-11-27, backlog item 164).
//! Without it the view lights the part with its three studio lights, which are the view's and not
//! the document's. Making the block brings those three into the document as they are -- so the
//! picture does not change until something in it does -- and lets lights fixed in the world be
//! added beside them, each of which casts a shadow on the plane. The studio lights stay turned
//! with the view, as they always were, and cast nothing on it (ruled 2026-11-28); deleting the
//! block hands the lighting back to the view, as it was.
//!
//! **A record of the document, never a node.** It lights everything and composes nothing, so it
//! sits beside the sections, the combs and the surface reads: saved, undone like any edit, with a
//! row and an eye, and with every number a `ParamRef` so that each can be a variable. Where a
//! light is and which way the plane faces are a [`Place`] and a [`Frame`], the types every other
//! block takes them in, so a light can sit on a Point block and the plane can be a Plane block.
//! "This software isn't about rendering", so it stays this small on purpose.

use serde::{Deserialize, Serialize};

use crate::graph::ParamRef;
use crate::id::LightId;
use crate::{Frame, Place};

fn is_false(b: &bool) -> bool {
    !*b
}

/// The document's lights and the plane their shadows fall on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightRig {
    /// The lights, the view's three studio lights first as the block found them. At most
    /// [`LightRig::MAX_LIGHTS`].
    pub lights: Vec<RigLight>,
    /// The plane the point lights' shadows fall on.
    pub plane: ShadowPlane,
    /// Hidden by its eye: the view lights the part with its own lights, as if there were no block.
    #[serde(default, skip_serializing_if = "is_false")]
    pub hidden: bool,
}

/// One light of the rig.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigLight {
    /// What the document knows it by, whatever it is called.
    pub id: LightId,
    /// A name given to it, or `None` for its kind's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Where it shines from.
    pub kind: LightKind,
    /// Its colour, linear RGB, each from nought.
    pub colour: [ParamRef; 3],
    /// How bright: its radiance is the colour times this. Nought turns it off.
    pub intensity: ParamRef,
}

/// Where a light shines from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "light", rename_all = "snake_case", deny_unknown_fields)]
pub enum LightKind {
    /// One of the view's studio lights: a direction toward it in the camera's own frame -- to
    /// the right, up, and back toward the viewer -- so it turns with the view as the view's own
    /// lights always have. Casts no shadow on the plane.
    Studio {
        /// Toward the light, as (right, up, back). Need not be unit.
        toward: [ParamRef; 3],
    },
    /// A light fixed in the world, at a place, dimming with distance. Casts a shadow on the plane.
    Point {
        /// Where it is.
        at: Place,
        /// How far it reaches: it dims smoothly to nothing at this distance, in millimetres.
        /// Nought means it does not dim at all.
        reach: ParamRef,
    },
}

/// The plane the point lights' shadows fall on. It catches shadows and shows nothing else, so the
/// background stays the background, and it sizes itself to what it is under.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowPlane {
    /// Where it is and which way it faces: the shadow falls on the side the axis points to.
    pub frame: Frame,
    /// How dark a full shadow is, from nought (none) to one (black).
    pub darkness: ParamRef,
    /// The shadow's falloff in millimetres, one number for both of its meanings (the owner,
    /// 2026-11-27): how soft its edge is, and how far from the part it fades away.
    pub falloff: ParamRef,
}

impl LightRig {
    /// The most lights a rig holds, the studio lights among them.
    pub const MAX_LIGHTS: usize = 5;

    /// A rig holding the view's three studio lights exactly as the view lights a part -- the
    /// numbers `fieldform_gpu`'s own studio rig is built from, so making the block changes nothing
    /// in the picture -- and a plane at the origin facing up.
    pub fn studio() -> Self {
        let studio = |toward: [f64; 3], colour: [f64; 3], intensity: f64| RigLight {
            id: LightId::new(),
            name: None,
            kind: LightKind::Studio { toward: toward.map(ParamRef::Literal) },
            colour: colour.map(ParamRef::Literal),
            intensity: ParamRef::Literal(intensity),
        };
        Self {
            lights: vec![
                studio(Self::KEY, [1.0, 0.98, 0.95], 1.8),
                studio(Self::FILL, [0.9, 0.94, 1.0], 0.45),
                studio(Self::RIM, [1.0, 1.0, 1.0], 1.1),
            ],
            plane: ShadowPlane {
                frame: Frame::default(),
                darkness: ParamRef::Literal(0.6),
                falloff: ParamRef::Literal(5.0),
            },
            hidden: false,
        }
    }

    /// The key light over the viewer's left shoulder, as (right, up, back).
    pub const KEY: [f64; 3] = [-0.5, 0.75, 0.6];
    /// The fill, dimmer and low on the right.
    pub const FILL: [f64; 3] = [0.85, 0.1, 0.55];
    /// The rim, behind and above, so the silhouette catches an edge.
    pub const RIM: [f64; 3] = [0.25, 0.6, -0.7];

    /// A point light at `at`, white, as bright as the key, reaching `reach` millimetres.
    pub fn point(at: Place, reach: f64) -> RigLight {
        RigLight {
            id: LightId::new(),
            name: None,
            kind: LightKind::Point { at, reach: ParamRef::Literal(reach) },
            colour: [ParamRef::Literal(1.0); 3],
            intensity: ParamRef::Literal(1.8),
        }
    }

    /// The light with this id.
    pub fn light(&self, id: LightId) -> Option<&RigLight> {
        self.lights.iter().find(|l| l.id == id)
    }

    /// Every number the rig reads, for a caller that checks or rewrites references.
    pub fn param_refs(&self) -> Vec<ParamRef> {
        let mut out = Vec::new();
        for light in &self.lights {
            match &light.kind {
                LightKind::Studio { toward } => out.extend(toward),
                LightKind::Point { at, reach } => {
                    if let Place::At(xyz) = at {
                        out.extend(xyz);
                    }
                    out.push(*reach);
                }
            }
            out.extend(light.colour);
            out.push(light.intensity);
        }
        if let Frame::At { origin, axis } = &self.plane.frame {
            out.extend(origin);
            out.extend(axis);
        }
        out.push(self.plane.darkness);
        out.push(self.plane.falloff);
        out
    }
}

impl RigLight {
    /// What a light is called when nobody has named it: its kind, and for a studio light which
    /// of the three it started as.
    pub fn default_name(&self, index: usize) -> String {
        match (&self.kind, index) {
            (LightKind::Studio { .. }, 0) => "Key light".to_string(),
            (LightKind::Studio { .. }, 1) => "Fill light".to_string(),
            (LightKind::Studio { .. }, 2) => "Rim light".to_string(),
            (LightKind::Studio { .. }, _) => "Studio light".to_string(),
            (LightKind::Point { .. }, _) => "Point light".to_string(),
        }
    }

    /// Whether it is fixed in the world, and so casts a shadow on the plane.
    pub fn is_point(&self) -> bool {
        matches!(self.kind, LightKind::Point { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A rig survives being written and read**, every kind of light and the plane with it.
    #[test]
    fn a_rig_reads_back_as_it_was_written() {
        let mut rig = LightRig::studio();
        rig.lights.push(LightRig::point(Place::at(10.0, -20.0, 80.0), 500.0));
        rig.hidden = true;
        let text = serde_json::to_string(&rig).unwrap();
        let back: LightRig = serde_json::from_str(&text).unwrap();
        assert_eq!(back, rig);
        assert!(text.contains("\"light\":\"studio\"") && text.contains("\"light\":\"point\""), "{text}");
    }

    /// **The studio rig is the view's own**: three studio lights and no point light, so making
    /// the block changes nothing in the picture and casts nothing on the plane.
    #[test]
    fn the_studio_rig_holds_the_views_three_lights_and_casts_nothing() {
        let rig = LightRig::studio();
        assert_eq!(rig.lights.len(), 3);
        assert!(rig.lights.iter().all(|l| !l.is_point()));
        assert!(rig.lights.len() < LightRig::MAX_LIGHTS);
    }
}
