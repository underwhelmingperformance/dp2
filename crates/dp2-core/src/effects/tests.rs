// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

use assert_matches::assert_matches;
use pretty_assertions::assert_eq;
use rstest::rstest;

use super::helpers::{box_blur_rgb8, parse_hex_rgb};
use crate::{
    Anaglyph3dConfig, Anaglyph3dEffect, AnaglyphStrength, BackdropStyle, BackgroundBlurConfig,
    BackgroundBlurEffect, BackgroundReplaceConfig, BackgroundReplaceEffect, BuiltInEffect,
    Colormap, ColourPopConfig, ColourPopEffect, ColourPopStyle, ContourSpacing, ContourStyle,
    DepthContoursConfig, DepthContoursEffect, DepthFogConfig, DepthFogEffect, DepthMap,
    DepthMapConfig, DepthMapEffect, DepthOfFieldConfig, DepthOfFieldEffect, DepthRange,
    DepthRelightConfig, DepthRelightEffect, Dimensions, EffectConfig, EffectDescriptor,
    EffectError, EffectGroup, EffectId, EffectRegistry, FogDensity, FogTint, FrameEffect,
    InvalidValue, PixelFormat, RelightPreset, SplitViewConfig, SplitViewEffect, VideoFrame,
    auto_subject_depth_meters,
};

fn test_scene() -> Result<(VideoFrame, DepthMap), Box<dyn std::error::Error>> {
    let dims = Dimensions::new(8, 6)?;
    let mut rgb = Vec::with_capacity(8 * 6 * 3);
    let mut depth_vals = Vec::with_capacity(8 * 6);
    for y in 0..6_u32 {
        for x in 0..8_u32 {
            // Left half is near foreground (1.0 m, bright red/orange);
            // right half is far background (5.0 m, alternating blue/green
            // pattern).
            if x < 4 {
                rgb.extend_from_slice(&[240, 80, 30]);
                depth_vals.push(1.0);
            } else if (x + y) % 2 == 0 {
                rgb.extend_from_slice(&[20, 40, 220]);
                depth_vals.push(5.0);
            } else {
                rgb.extend_from_slice(&[20, 200, 40]);
                depth_vals.push(5.0);
            }
        }
    }
    let frame = VideoFrame::from_rgb8(dims, PixelFormat::Rgba8, 100, 7, &rgb)?;
    let depth = DepthMap::new(dims, depth_vals, 500.0)?;
    Ok((frame, depth))
}

#[rstest]
#[case::with_a_hash("#1b3a57", Ok([0x1b, 0x3a, 0x57]))]
#[case::without_a_hash("00b140", Ok([0x00, 0xb1, 0x40]))]
#[case::too_short("#1b3a5", Err(()))]
#[case::not_hexadecimal("#1b3a5g", Err(()))]
fn parses_a_six_digit_hexadecimal_colour(#[case] hex: &str, #[case] expected: Result<[u8; 3], ()>) {
    assert_eq!(
        parse_hex_rgb(hex),
        expected.map_err(|()| InvalidValue::new(hex, "a #RRGGBB colour"))
    );
}

#[rstest]
#[case::neighbours(1, &[53, 88, 127, 58, 90, 109, 86, 94, 113, 94, 101, 101, 119, 101, 99, 129, 112, 92])]
#[case::beyond_edges(4, &[84, 104, 106, 85, 105, 105, 88, 105, 105, 88, 106, 103, 92, 106, 103, 92, 107, 102])]
fn box_blur_repeats_edge_pixels(
    #[case] radius: usize,
    #[case] expected: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    let pixels = [
        0, 80, 255, 20, 100, 0, 70, 95, 150, 120, 50, 80, 100, 20, 85, 230, 240, 70,
    ];

    assert_eq!(
        box_blur_rgb8(&pixels, Dimensions::new(2, 3)?, radius),
        expected
    );
    Ok(())
}

#[test]
fn background_blur_keeps_foreground_sharp_and_blurs_background()
-> Result<(), Box<dyn std::error::Error>> {
    let (frame, depth) = test_scene()?;
    let effect = BackgroundBlurEffect::new(&BackgroundBlurConfig {
        blur_radius: 2,
        threshold_meters: Some(2.5),
    })?;
    let out = effect.apply(&frame, Some(&depth))?;
    let out_rgb = out.to_rgb8()?;

    // Near foreground pixel (x=1, y=2) stays vivid red-orange.
    let fg_idx = (2 * 8 + 1) * 3;
    assert_eq!(&out_rgb[fg_idx..fg_idx + 3], &[240, 80, 30]);

    // Far background pixel (x=6, y=3) blends the blue/green checkerboard.
    let bg_idx = (3 * 8 + 6) * 3;
    assert!(out_rgb[bg_idx + 1] > 60 && out_rgb[bg_idx + 1] < 190);
    assert!(out_rgb[bg_idx + 2] > 60 && out_rgb[bg_idx + 2] < 200);
    Ok(())
}

#[test]
fn depth_of_field_keeps_focused_plane_sharp() -> Result<(), Box<dyn std::error::Error>> {
    let (frame, depth) = test_scene()?;
    let effect = DepthOfFieldEffect::new(&DepthOfFieldConfig {
        blur_radius: 2,
        focus_meters: Some(1.0),
    })?;
    let out = effect.apply(&frame, Some(&depth))?;
    let out_rgb = out.to_rgb8()?;

    let fg_idx = (2 * 8 + 1) * 3;
    assert_eq!(&out_rgb[fg_idx..fg_idx + 3], &[240, 80, 30]);

    let bg_idx = (3 * 8 + 6) * 3;
    assert_ne!(&out_rgb[bg_idx..bg_idx + 3], &[20, 200, 40]);
    Ok(())
}

#[test]
fn background_replace_swaps_far_pixels_with_chroma_colour() -> Result<(), Box<dyn std::error::Error>>
{
    let (frame, depth) = test_scene()?;
    let effect = BackgroundReplaceEffect::new(&BackgroundReplaceConfig {
        backdrop: BackdropStyle::Solid([0, 177, 64]),
        threshold_meters: Some(2.5),
    })?;
    let out = effect.apply(&frame, Some(&depth))?;
    let out_rgb = out.to_rgb8()?;

    let fg_idx = (2 * 8 + 1) * 3;
    assert_eq!(&out_rgb[fg_idx..fg_idx + 3], &[240, 80, 30]);

    let bg_idx = (2 * 8 + 6) * 3;
    assert_eq!(&out_rgb[bg_idx..bg_idx + 3], &[0, 177, 64]);
    Ok(())
}

#[test]
fn colour_pop_keeps_foreground_colour_and_desaturates_background()
-> Result<(), Box<dyn std::error::Error>> {
    let (frame, depth) = test_scene()?;
    let effect = ColourPopEffect::new(&ColourPopConfig {
        style: ColourPopStyle::Monochrome,
        threshold_meters: Some(2.5),
    })?;
    let out = effect.apply(&frame, Some(&depth))?;
    let out_rgb = out.to_rgb8()?;

    let fg_idx = (2 * 8 + 1) * 3;
    assert_eq!(&out_rgb[fg_idx..fg_idx + 3], &[240, 80, 30]);

    let bg_idx = (2 * 8 + 6) * 3;
    assert_eq!(out_rgb[bg_idx], out_rgb[bg_idx + 1]);
    assert_eq!(out_rgb[bg_idx + 1], out_rgb[bg_idx + 2]);
    Ok(())
}

#[test]
fn depth_fog_fades_distant_pixels_toward_fog_tint() -> Result<(), Box<dyn std::error::Error>> {
    let (frame, depth) = test_scene()?;
    let effect = DepthFogEffect::new(DepthFogConfig {
        density: FogDensity::Heavy,
        tint: FogTint::Mist,
    });
    let out = effect.apply(&frame, Some(&depth))?;
    let out_rgb = out.to_rgb8()?;

    let fg_idx = (2 * 8 + 1) * 3;
    assert_eq!(&out_rgb[fg_idx..fg_idx + 3], &[240, 80, 30]);

    // Distant blue/green pixel should pull strongly toward light mist [206,
    // 218, 232].
    let bg_idx = (2 * 8 + 6) * 3;
    assert!(out_rgb[bg_idx] > 150);
    Ok(())
}

#[test]
fn split_view_preserves_left_half_and_renders_depth_on_right()
-> Result<(), Box<dyn std::error::Error>> {
    let (frame, depth) = test_scene()?;
    let effect = SplitViewEffect::new(SplitViewConfig {
        colormap: Colormap::Grayscale,
    });
    let out = effect.apply(&frame, Some(&depth))?;
    let out_rgb = out.to_rgb8()?;

    let original = [240, 80, 30];
    let divider = [245, 248, 255];
    let far = [0, 0, 0];
    let expected_row: Vec<u8> = [
        original, original, original, divider, divider, far, far, far,
    ]
    .concat();
    assert_eq!(&out_rgb[2 * 8 * 3..3 * 8 * 3], expected_row.as_slice());
    Ok(())
}

#[test]
fn auto_subject_depth_uses_centre_and_whole_frame_percentiles()
-> Result<(), Box<dyn std::error::Error>> {
    let dims = Dimensions::new(4, 4)?;
    let values: Vec<f32> = (1..=16_u8).map(f32::from).collect();
    let depth = DepthMap::new(dims, values, 500.0)?;

    assert_eq!(auto_subject_depth_meters(&depth), (7.0, 13.0));
    Ok(())
}

#[test]
fn contours_relight_and_anaglyph_produce_valid_frames() -> Result<(), Box<dyn std::error::Error>> {
    let (frame, depth) = test_scene()?;
    let contours = DepthContoursEffect::new(DepthContoursConfig {
        style: ContourStyle::Lidar,
        spacing: ContourSpacing::Fine,
    });
    let relight = DepthRelightEffect::new(DepthRelightConfig {
        preset: RelightPreset::Neon,
    });
    let anaglyph = Anaglyph3dEffect::new(Anaglyph3dConfig {
        strength: AnaglyphStrength::Strong,
    });

    for effect in [
        Box::new(contours) as Box<dyn FrameEffect>,
        Box::new(relight),
        Box::new(anaglyph),
    ] {
        let out = effect.apply(&frame, Some(&depth))?;
        assert_eq!(
            (out.dimensions(), out.format(), out.sequence()),
            (frame.dimensions(), frame.format(), frame.sequence())
        );
    }
    Ok(())
}

#[rstest]
#[case::dof("depth-of-field")]
#[case::bg_blur("background-blur")]
#[case::bg_replace("background-replace")]
#[case::colour_pop("colour-pop")]
#[case::fog("depth-fog")]
#[case::contours("depth-contours")]
#[case::relight("depth-relight")]
#[case::anaglyph("anaglyph-3d")]
#[case::split("split-view")]
fn registry_rejects_unknown_parameter_keys(#[case] id: &str) {
    let registry = EffectRegistry::with_builtin_effects();
    let result = registry
        .build(&EffectConfig::Custom {
            id: EffectId::new(id),
            parameters: BTreeMap::from([("blur_raduis".to_owned(), "30".to_owned())]),
        })
        .map(|_| ());

    assert_eq!(
        result,
        Err(EffectError::UnknownParameter {
            effect: EffectId::new(id),
            key: "blur_raduis".into(),
        })
    );
}

#[rstest]
#[case::dof("depth-of-field")]
#[case::bg_blur("background-blur")]
#[case::bg_replace("background-replace")]
#[case::colour_pop("colour-pop")]
#[case::fog("depth-fog")]
#[case::contours("depth-contours")]
#[case::relight("depth-relight")]
#[case::anaglyph("anaglyph-3d")]
#[case::split("split-view")]
fn registry_builds_and_applies_each_builtin_effect(
    #[case] id: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let (frame, depth) = test_scene()?;
    let registry = EffectRegistry::with_builtin_effects();
    let effect = registry.build(&EffectConfig::Custom {
        id: EffectId::new(id),
        parameters: BTreeMap::new(),
    })?;
    assert!(effect.requires_depth());
    assert_matches!(
        effect.apply(&frame, None),
        Err(EffectError::MissingDepthMap)
    );
    let out = effect.apply(&frame, Some(&depth))?;
    assert_eq!(out.dimensions(), frame.dimensions());
    Ok(())
}

#[test]
fn builtin_effects_list_their_groups_and_parameters() {
    let registry = EffectRegistry::with_builtin_effects();
    let listed: Vec<(String, Option<EffectGroup>, Vec<String>)> = registry
        .descriptors()
        .into_iter()
        .map(|descriptor| {
            (
                descriptor.id.to_string(),
                descriptor.group,
                descriptor
                    .parameters
                    .into_iter()
                    .map(|parameter| parameter.key)
                    .collect(),
            )
        })
        .collect();

    let expected: Vec<(String, Option<EffectGroup>, Vec<String>)> = [
        ("anaglyph-3d", Some(EffectGroup::Scene), &["strength"][..]),
        (
            "background-blur",
            Some(EffectGroup::Background),
            &["blur_radius", "threshold_meters"],
        ),
        (
            "background-replace",
            Some(EffectGroup::Background),
            &["background", "threshold_meters"],
        ),
        (
            "colour-pop",
            Some(EffectGroup::Background),
            &["style", "threshold_meters"],
        ),
        (
            "depth-contours",
            Some(EffectGroup::Scene),
            &["style", "spacing"],
        ),
        ("depth-fog", Some(EffectGroup::Scene), &["tint", "density"]),
        (
            "depth-map",
            Some(EffectGroup::DepthView),
            &["colormap", "invert"],
        ),
        (
            "depth-of-field",
            Some(EffectGroup::Background),
            &["focus_meters", "blur_radius"],
        ),
        ("depth-relight", Some(EffectGroup::Scene), &["preset"]),
        ("passthrough", None, &[]),
        ("split-view", Some(EffectGroup::DepthView), &["colormap"]),
    ]
    .into_iter()
    .map(|(id, group, keys)| {
        (
            id.to_owned(),
            group,
            keys.iter().map(|key| (*key).to_owned()).collect(),
        )
    })
    .collect();
    assert_eq!(listed, expected);
}

#[rstest]
#[case::dof("depth-of-field")]
#[case::bg_blur("background-blur")]
#[case::bg_replace("background-replace")]
#[case::colour_pop("colour-pop")]
#[case::fog("depth-fog")]
#[case::contours("depth-contours")]
#[case::relight("depth-relight")]
#[case::anaglyph("anaglyph-3d")]
#[case::split("split-view")]
fn every_offered_parameter_value_builds(#[case] id: &str) {
    let registry = EffectRegistry::with_builtin_effects();
    let descriptor = registry
        .descriptors()
        .into_iter()
        .find(|descriptor| descriptor.id.as_str() == id)
        .expect("the effect is registered");

    let rejected: Vec<(String, String, String)> = descriptor
        .parameters
        .iter()
        .flat_map(|parameter| {
            let mut values = parameter.values();
            values.push(&parameter.default);
            values
                .into_iter()
                .map(|value| (parameter.key.clone(), value.to_owned()))
        })
        .filter_map(|(key, value)| {
            let config = EffectConfig::Custom {
                id: EffectId::new(id),
                parameters: BTreeMap::from([(key.clone(), value.clone())]),
            };
            registry
                .build(&config)
                .err()
                .map(|err| (key, value, err.to_string()))
        })
        .collect();
    assert_eq!(rejected, Vec::new());
}

#[rstest]
#[case::blur_radius(
    "background-blur",
    "blur_radius",
    "100",
    "a whole number of pixels from 1 to 64"
)]
#[case::distance(
    "depth-of-field",
    "focus_meters",
    "-1",
    "a positive number of meters or auto"
)]
#[case::colour(
    "background-replace",
    "background",
    "pink",
    "gradient or a #RRGGBB colour"
)]
fn rejected_values_name_the_effect_parameter_and_accepted_values(
    #[case] id: &str,
    #[case] key: &str,
    #[case] value: &str,
    #[case] expected: &str,
) {
    let registry = EffectRegistry::with_builtin_effects();
    let result = registry
        .build(&EffectConfig::Custom {
            id: EffectId::new(id),
            parameters: BTreeMap::from([(key.to_owned(), value.to_owned())]),
        })
        .map(|_| ());

    assert_eq!(
        result,
        Err(EffectError::InvalidParameter {
            effect: EffectId::new(id),
            key: key.into(),
            value: value.into(),
            expected: expected.into(),
        })
    );
}

/// The effect that `built_in` describes.
fn effect_for(built_in: &BuiltInEffect) -> Result<Box<dyn FrameEffect>, EffectError> {
    Ok(match built_in {
        BuiltInEffect::DepthMap(config) => Box::new(DepthMapEffect::new(config)),
        BuiltInEffect::DepthOfField(config) => Box::new(DepthOfFieldEffect::new(config)?),
        BuiltInEffect::BackgroundBlur(config) => Box::new(BackgroundBlurEffect::new(config)?),
        BuiltInEffect::BackgroundReplace(config) => Box::new(BackgroundReplaceEffect::new(config)?),
        BuiltInEffect::ColourPop(config) => Box::new(ColourPopEffect::new(config)?),
        BuiltInEffect::DepthFog(config) => Box::new(DepthFogEffect::new(*config)),
        BuiltInEffect::DepthContours(config) => Box::new(DepthContoursEffect::new(*config)),
        BuiltInEffect::DepthRelight(config) => Box::new(DepthRelightEffect::new(*config)),
        BuiltInEffect::Anaglyph3d(config) => Box::new(Anaglyph3dEffect::new(*config)),
        BuiltInEffect::SplitView(config) => Box::new(SplitViewEffect::new(*config)),
    })
}

#[rstest]
#[case::depth_map(BuiltInEffect::DepthMap(DepthMapConfig {
    colormap: Colormap::Magma,
    range: DepthRange::new(0.5, 4.0).ok(),
    invert: true,
}))]
#[case::depth_of_field(BuiltInEffect::DepthOfField(DepthOfFieldConfig {
    blur_radius: 7,
    focus_meters: Some(1.25),
}))]
#[case::background_blur(BuiltInEffect::BackgroundBlur(BackgroundBlurConfig {
    blur_radius: 9,
    threshold_meters: Some(2.0),
}))]
#[case::background_replace(BuiltInEffect::BackgroundReplace(BackgroundReplaceConfig {
    backdrop: BackdropStyle::Solid([1, 2, 3]),
    threshold_meters: Some(3.5),
}))]
#[case::colour_pop(BuiltInEffect::ColourPop(ColourPopConfig {
    style: ColourPopStyle::Sepia,
    threshold_meters: Some(1.5),
}))]
#[case::depth_fog(BuiltInEffect::DepthFog(DepthFogConfig {
    density: FogDensity::Heavy,
    tint: FogTint::Cyber,
}))]
#[case::depth_contours(BuiltInEffect::DepthContours(DepthContoursConfig {
    style: ContourStyle::Blueprint,
    spacing: ContourSpacing::Wide,
}))]
#[case::depth_relight(BuiltInEffect::DepthRelight(DepthRelightConfig {
    preset: RelightPreset::Noir,
}))]
#[case::anaglyph(BuiltInEffect::Anaglyph3d(Anaglyph3dConfig {
    strength: AnaglyphStrength::Strong,
}))]
#[case::split_view(BuiltInEffect::SplitView(SplitViewConfig {
    colormap: Colormap::Viridis,
}))]
fn built_in_effects_describe_their_configuration(
    #[case] built_in: BuiltInEffect,
) -> Result<(), EffectError> {
    assert_eq!(effect_for(&built_in)?.built_in(), Some(built_in));
    Ok(())
}

/// An effect that renames the effect it wraps.
struct Renamed(Box<dyn FrameEffect>);

impl FrameEffect for Renamed {
    fn descriptor(&self) -> EffectDescriptor {
        EffectDescriptor {
            name: "Renamed".into(),
            ..self.0.descriptor()
        }
    }

    fn apply(
        &self,
        input: &VideoFrame,
        depth: Option<&DepthMap>,
    ) -> Result<VideoFrame, EffectError> {
        self.0.apply(input, depth)
    }
}

#[test]
fn the_registry_decorates_every_effect_that_it_builds() -> Result<(), EffectError> {
    let registry =
        EffectRegistry::with_builtin_effects().with_decorator(|effect| Box::new(Renamed(effect)));

    let names: Vec<String> = [
        EffectConfig::Passthrough,
        EffectConfig::DepthMap(DepthMapConfig::default()),
    ]
    .iter()
    .map(|config| {
        registry
            .build(config)
            .map(|effect| effect.descriptor().name)
    })
    .collect::<Result<_, _>>()?;

    assert_eq!(names, vec!["Renamed".to_owned(), "Renamed".to_owned()]);
    Ok(())
}
