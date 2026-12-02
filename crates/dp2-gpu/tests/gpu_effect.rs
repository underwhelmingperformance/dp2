// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Built-in effects wrapped in `GpuEffect` against the same effects on the
//! CPU.

use std::sync::Arc;

use dp2_core::{
    Anaglyph3dConfig, Anaglyph3dEffect, AnaglyphStrength, BackdropStyle, BackgroundBlurConfig,
    BackgroundBlurEffect, BackgroundReplaceConfig, BackgroundReplaceEffect, BuiltInEffect,
    CaptureFormat, CapturedFrame, Colormap, ColourPopConfig, ColourPopEffect, ColourPopStyle,
    ContourSpacing, ContourStyle, CpuImporter, DepthContoursConfig, DepthContoursEffect,
    DepthFogConfig, DepthFogEffect, DepthMap, DepthMapConfig, DepthMapEffect, DepthOfFieldConfig,
    DepthOfFieldEffect, DepthRelightConfig, DepthRelightEffect, Dimensions, EffectConfig,
    EffectError, EffectRegistry, FogDensity, FogTint, FrameEffect, FrameImporter, LumaPyramid,
    MotionCompensation, MotionField, OutputPreviewDemand, PipelineController, PixelFormat,
    PreviewWidth, RelightPreset, SinkInfo, SplitViewConfig, SplitViewEffect, VideoFrame,
    downsample_preview,
};
use dp2_gpu::{GpuEffect, GpuEffectOptions, GpuImporter, GpuPolicy, LazyGpuContext};
use pretty_assertions::assert_eq;
use rstest::rstest;

/// The largest difference in a channel that the passes' tests allow.
const TOLERANCE: u8 = 1;

/// Deterministic pixel bytes and depths for a scene with a near band across
/// the middle and unusable depths mixed in.
fn scene(width: usize, height: usize) -> (Vec<u8>, Vec<f32>) {
    let mut state: u32 = 0x0bad_cafe;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state.to_be_bytes()[0]
    };
    let pixels = (0..width * height * 4).map(|_| next()).collect();
    let depths = (0..width * height)
        .map(|index| {
            let row = index / width;
            let noise = f32::from(next()) / 255.0;
            match index % 31 {
                3 => 0.0,
                11 => f32::NAN,
                _ if row > height / 3 && row < height * 2 / 3 => 0.8 + noise,
                _ => 2.5 + noise * 8.0,
            }
        })
        .collect();
    (pixels, depths)
}

/// The CPU effect that `built_in` describes.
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

fn mismatches(expected: &[u8], actual: &[u8]) -> Vec<(usize, u8, u8)> {
    expected
        .iter()
        .zip(actual)
        .enumerate()
        .filter(|(_, (cpu, gpu))| cpu.abs_diff(**gpu) > TOLERANCE)
        .map(|(index, (cpu, gpu))| (index, *cpu, *gpu))
        .collect()
}

#[rstest]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn wrapped_effects_match_the_cpu_effects(
    #[values(
        BuiltInEffect::DepthMap(DepthMapConfig {
            colormap: Colormap::Viridis,
            range: None,
            invert: false,
        }),
        BuiltInEffect::DepthOfField(DepthOfFieldConfig {
            blur_radius: 6,
            focus_meters: None,
        }),
        BuiltInEffect::BackgroundBlur(BackgroundBlurConfig {
            blur_radius: 6,
            threshold_meters: None,
        }),
        BuiltInEffect::BackgroundReplace(BackgroundReplaceConfig {
            backdrop: BackdropStyle::Gradient,
            threshold_meters: None,
        }),
        BuiltInEffect::ColourPop(ColourPopConfig {
            style: ColourPopStyle::Monochrome,
            threshold_meters: None,
        }),
        BuiltInEffect::DepthFog(DepthFogConfig {
            density: FogDensity::Medium,
            tint: FogTint::Golden,
        }),
        BuiltInEffect::DepthContours(DepthContoursConfig {
            style: ContourStyle::Overlay,
            spacing: ContourSpacing::Medium,
        }),
        BuiltInEffect::DepthRelight(DepthRelightConfig {
            preset: RelightPreset::Studio,
        }),
        BuiltInEffect::Anaglyph3d(Anaglyph3dConfig {
            strength: AnaglyphStrength::Strong,
        }),
        BuiltInEffect::SplitView(SplitViewConfig {
            colormap: Colormap::Turbo,
        })
    )]
    built_in: BuiltInEffect,
    #[values(PixelFormat::Rgba8, PixelFormat::Bgra8)] format: PixelFormat,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(45, 30)?;
    let (pixels, depths) = scene(45, 30);
    let frame = VideoFrame::packed(dimensions, format, 7, 3, pixels)?;
    let depth = DepthMap::new(dimensions, depths, 500.0)?;
    let expected = effect_for(&built_in)?.apply(&frame, Some(&depth))?;

    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let wrapped = GpuEffect::wrap(&context, effect_for(&built_in)?);
    let actual = wrapped.apply(&frame, Some(&depth))?;

    assert_eq!(
        (
            actual.device().is_some(),
            actual.dimensions(),
            actual.format(),
            actual.timestamp_ns(),
            actual.sequence(),
            mismatches(expected.data()?, actual.data()?)
        ),
        (
            true,
            expected.dimensions(),
            expected.format(),
            expected.timestamp_ns(),
            expected.sequence(),
            Vec::new()
        )
    );
    Ok(())
}

#[rstest]
#[case::fog(BuiltInEffect::DepthFog(DepthFogConfig::default()))]
#[case::background_blur(BuiltInEffect::BackgroundBlur(BackgroundBlurConfig {
    blur_radius: 6,
    threshold_meters: None,
}))]
#[case::depth_map(BuiltInEffect::DepthMap(DepthMapConfig::default()))]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn wrapped_effects_read_imported_gpu_frames(
    #[case] built_in: BuiltInEffect,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(45, 30)?;
    let (pixels, depths) = scene(45, 30);
    let captured = CapturedFrame::new(dimensions, CaptureFormat::Rgba, &pixels, 0, 7, 3);
    let depth = DepthMap::new(dimensions, depths, 500.0)?;
    let expected = effect_for(&built_in)?.apply(&CpuImporter.import(&captured)?, Some(&depth))?;

    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let imported = GpuImporter::new(Arc::clone(&context)).import(&captured)?;
    let actual =
        GpuEffect::wrap(&context, effect_for(&built_in)?).apply(&imported, Some(&depth))?;

    assert_eq!(
        (
            imported.device().is_some(),
            actual.device().is_some(),
            mismatches(expected.data()?, actual.data()?)
        ),
        (true, true, Vec::new())
    );
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn outputs_keep_their_pixels_while_later_frames_are_processed()
-> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(45, 30)?;
    let (pixels, depths) = scene(45, 30);
    let inverted: Vec<u8> = pixels.iter().map(|byte| byte ^ 0xff).collect();
    let first = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 1, pixels)?;
    let second = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 2, inverted)?;
    let depth = DepthMap::new(dimensions, depths, 500.0)?;
    let built_in = BuiltInEffect::DepthFog(DepthFogConfig::default());
    let cpu = effect_for(&built_in)?;
    let expected = (
        cpu.apply(&first, Some(&depth))?,
        cpu.apply(&second, Some(&depth))?,
    );

    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let wrapped = GpuEffect::wrap(&context, effect_for(&built_in)?);
    let first_output = wrapped.apply(&first, Some(&depth))?;
    let second_output = wrapped.apply(&second, Some(&depth))?;

    assert_eq!(
        (
            mismatches(expected.0.data()?, first_output.data()?),
            mismatches(expected.1.data()?, second_output.data()?)
        ),
        (Vec::new(), Vec::new())
    );
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn outputs_keep_their_imported_inputs_until_the_gpu_has_read_them()
-> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(45, 30)?;
    let (pixels, depths) = scene(45, 30);
    let inverted: Vec<u8> = pixels.iter().map(|byte| byte ^ 0xff).collect();
    let first = CapturedFrame::new(dimensions, CaptureFormat::Rgba, &pixels, 0, 0, 1);
    let second = CapturedFrame::new(dimensions, CaptureFormat::Rgba, &inverted, 0, 0, 2);
    let depth = DepthMap::new(dimensions, depths, 500.0)?;
    let built_in = BuiltInEffect::DepthFog(DepthFogConfig::default());
    let expected = effect_for(&built_in)?.apply(&CpuImporter.import(&first)?, Some(&depth))?;

    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let importer = GpuImporter::new(Arc::clone(&context));
    let wrapped = GpuEffect::wrap(&context, effect_for(&built_in)?);
    let first_input = importer.import(&first)?;
    let first_buffer = format!("{:?}", first_input.device());
    let output = wrapped.apply(&first_input, Some(&depth))?;
    drop(first_input);
    // The importer reuses a buffer once no frame refers to it.
    let second_input = importer.import(&second)?;
    let second_buffer = format!("{:?}", second_input.device());

    assert_eq!(
        (
            second_buffer == first_buffer,
            mismatches(expected.data()?, output.data()?)
        ),
        (false, Vec::new())
    );
    Ok(())
}

#[rstest]
#[case::fog(BuiltInEffect::DepthFog(DepthFogConfig::default()))]
#[case::background_blur(BuiltInEffect::BackgroundBlur(BackgroundBlurConfig {
    blur_radius: 6,
    threshold_meters: None,
}))]
#[case::relight(BuiltInEffect::DepthRelight(DepthRelightConfig {
    preset: RelightPreset::Studio,
}))]
#[case::depth_map(BuiltInEffect::DepthMap(DepthMapConfig::default()))]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn wrapped_effects_resize_a_depth_map_of_the_models_size(
    #[case] built_in: BuiltInEffect,
    #[values((20, 15), (64, 48))] depth_size: (u32, u32),
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(45, 30)?;
    let (pixels, _) = scene(45, 30);
    let frame = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 1, pixels)?;
    let (_, mut depths) = scene(depth_size.0 as usize, depth_size.1 as usize);
    depths[5] = f32::INFINITY;
    // A corner where every sample is unusable and one is infinite.
    depths[0] = f32::INFINITY;
    depths[1] = 0.0;
    let model_sized = DepthMap::new(
        Dimensions::new(depth_size.0, depth_size.1)?,
        depths.clone(),
        500.0,
    )?;
    let reversed = DepthMap::new(
        model_sized.dimensions(),
        depths.into_iter().rev().collect(),
        500.0,
    )?;
    let cpu = effect_for(&built_in)?;
    // The second frame uses the same depth map as the first, and the fourth
    // a map of the frame's own size.
    let maps = [
        model_sized.clone(),
        model_sized,
        reversed.clone(),
        reversed.at(dimensions),
    ];
    let expected = maps
        .iter()
        .map(|map| cpu.apply(&frame, Some(map)))
        .collect::<Result<Vec<_>, _>>()?;

    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let wrapped = GpuEffect::wrap(&context, effect_for(&built_in)?);
    let actual = maps
        .iter()
        .map(|map| wrapped.apply(&frame, Some(map)))
        .collect::<Result<Vec<_>, _>>()?;

    let on_the_gpu: Vec<bool> = actual
        .iter()
        .map(|frame| frame.device().is_some())
        .collect();
    let differences = expected
        .iter()
        .zip(&actual)
        .map(|(cpu, gpu)| Ok(mismatches(cpu.data()?, gpu.data()?)))
        .collect::<Result<Vec<_>, dp2_core::FrameError>>()?;
    assert_eq!(
        (on_the_gpu, differences),
        (vec![true; 4], vec![Vec::new(); 4])
    );
    Ok(())
}

/// An RGBA scene with deterministic detail at four scales, as a photograph
/// has, moved by `shift` pixels to the right and down.
fn moving_scene(dimensions: Dimensions, shift: i32) -> Vec<u8> {
    let block = |x: i32, y: i32, scale: i32| {
        let cell = x
            .div_euclid(scale)
            .cast_unsigned()
            .wrapping_mul(0x9e37_79b9)
            ^ y.div_euclid(scale)
                .cast_unsigned()
                .wrapping_mul(0x85eb_ca6b)
            ^ scale.cast_unsigned().wrapping_mul(0x27d4_eb2f);
        (cell.wrapping_mul(0xc2b2_ae35) ^ (cell >> 15)).to_be_bytes()
    };
    (0..dimensions.height().cast_signed())
        .flat_map(|y| (0..dimensions.width().cast_signed()).map(move |x| (x - shift, y - shift)))
        .flat_map(|(x, y)| {
            let mut pixel = [0_u32; 3];
            for scale in [4, 8, 16, 32] {
                for (channel, byte) in pixel.iter_mut().zip(&block(x, y, scale)[1..]) {
                    *channel += u32::from(*byte);
                }
            }
            let [red, green, blue] = pixel.map(|sum| u8::try_from(sum / 4).unwrap_or(u8::MAX));
            [red, green, blue, 255]
        })
        .collect()
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn an_effect_moves_a_depth_map_with_the_scene_while_motion_compensation_is_on()
-> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(160, 96)?;
    let frame = |sequence: u64, shift| {
        VideoFrame::packed(
            dimensions,
            PixelFormat::Rgba8,
            0,
            sequence,
            moving_scene(dimensions, shift),
        )
    };
    let (first, second) = (frame(1, 0)?, frame(2, 6)?);
    // The left half of the first frame is near and the right half is far.
    let map = DepthMap::new(
        dimensions,
        (0..dimensions.pixel_count())
            .map(|index| if index % 160 < 80 { 1.0 } else { 3.0 })
            .collect(),
        500.0,
    )?
    .describing(1);
    // A fixed threshold, so the output depends on each pixel's depth only.
    let built_in = BuiltInEffect::ColourPop(ColourPopConfig {
        style: ColourPopStyle::Monochrome,
        threshold_meters: Some(2.0),
    });
    let cpu = effect_for(&built_in)?;
    let field = MotionField::between(&LumaPyramid::new(&second)?, &LumaPyramid::new(&first)?)
        .ok_or("the frames have different sizes")?;
    let expected_first = cpu.apply(&first, Some(&map))?;
    let expected_moved = cpu.apply(&second, Some(&field.warp(&map)))?;
    let expected_stale = cpu.apply(&second, Some(&map))?;

    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let setting = MotionCompensation::new(true);
    let options = GpuEffectOptions {
        preview_demand: None,
        motion_compensation: Some(setting.clone()),
    };
    let wrapped = GpuEffect::wrap_with(&context, &options, effect_for(&built_in)?);
    let on_the_first = wrapped.apply(&first, Some(&map))?;
    let moved = wrapped.apply(&second, Some(&map))?;
    setting.set(false);
    let stale = wrapped.apply(&second, Some(&map))?;

    assert_eq!(
        (
            mismatches(expected_first.data()?, on_the_first.data()?),
            mismatches(expected_moved.data()?, moved.data()?),
            mismatches(expected_stale.data()?, stale.data()?),
            expected_moved.data()? == expected_stale.data()?,
        ),
        (Vec::new(), Vec::new(), Vec::new(), false)
    );
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn an_effect_makes_thumbnails_only_while_the_output_preview_is_watched()
-> Result<(), Box<dyn std::error::Error>> {
    // A frame wider than a thumbnail, so the pass has a thumbnail to make.
    let dimensions = Dimensions::new(704, 8)?;
    let (pixels, depths) = scene(704, 8);
    let frame = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 1, pixels)?;
    let depth = DepthMap::new(dimensions, depths, 500.0)?;
    let built_in = BuiltInEffect::DepthFog(DepthFogConfig::default());
    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let demand = OutputPreviewDemand::default();
    let options = GpuEffectOptions {
        preview_demand: Some(demand.clone()),
        motion_compensation: None,
    };
    let wrapped = GpuEffect::wrap_with(&context, &options, effect_for(&built_in)?);
    let has_thumbnail = |frame: &VideoFrame| {
        frame
            .device()
            .and_then(dp2_core::DeviceFrame::thumbnail)
            .is_some()
    };

    let unwatched = wrapped.apply(&frame, Some(&depth))?;
    let watch = demand.watch();
    let watched = wrapped.apply(&frame, Some(&depth))?;
    drop(watch);
    let after_the_watch = wrapped.apply(&frame, Some(&depth))?;

    assert_eq!(
        [&unwatched, &watched, &after_the_watch].map(has_thumbnail),
        [false, true, false]
    );
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn each_new_depth_map_reaches_the_gpu() -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(45, 30)?;
    let (pixels, depths) = scene(45, 30);
    // Fog depends on depth relative to the scene, and scaling every depth
    // leaves it unchanged, so the second map reverses the depths.
    let reversed: Vec<f32> = depths.iter().rev().copied().collect();
    let frame = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 1, pixels)?;
    let near = DepthMap::new(dimensions, depths, 500.0)?;
    let far = DepthMap::new(dimensions, reversed, 500.0)?;
    let built_in = BuiltInEffect::DepthFog(DepthFogConfig::default());
    let cpu = effect_for(&built_in)?;
    let expected = [
        cpu.apply(&frame, Some(&near))?,
        cpu.apply(&frame, Some(&far))?,
        cpu.apply(&frame, Some(&near))?,
    ];

    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let wrapped = GpuEffect::wrap(&context, effect_for(&built_in)?);
    let actual = [
        wrapped.apply(&frame, Some(&near))?,
        wrapped.apply(&frame, Some(&far))?,
        wrapped.apply(&frame, Some(&near))?,
    ];

    let differences = expected
        .iter()
        .zip(&actual)
        .map(|(cpu, gpu)| Ok(mismatches(cpu.data()?, gpu.data()?)))
        .collect::<Result<Vec<_>, dp2_core::FrameError>>()?;
    assert_eq!(differences, vec![Vec::new(), Vec::new(), Vec::new()]);
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn previews_of_gpu_output_read_its_thumbnail() -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(1280, 720)?;
    let (pixels, depths) = scene(1280, 720);
    let frame = VideoFrame::packed(dimensions, PixelFormat::Rgba8, 0, 1, pixels)?;
    let depth = DepthMap::new(dimensions, depths, 500.0)?;
    let built_in = BuiltInEffect::DepthFog(DepthFogConfig::default());

    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let output = GpuEffect::wrap(&context, effect_for(&built_in)?).apply(&frame, Some(&depth))?;
    let thumbnail = output
        .device()
        .and_then(dp2_core::DeviceFrame::thumbnail)
        .map(|thumbnail| thumbnail.dimensions());
    let from_thumbnail = downsample_preview(&output, PreviewWidth::THUMBNAIL)?;
    let host_copy = VideoFrame::packed(
        dimensions,
        PixelFormat::Rgba8,
        0,
        1,
        output.data()?.to_vec(),
    )?;
    let from_full_frame = downsample_preview(&host_copy, PreviewWidth::THUMBNAIL)?;

    // A diff of two previews of this size would not fit in memory, so the
    // pixels are compared as a count of differing bytes.
    let differing = from_thumbnail
        .rgba
        .iter()
        .zip(&from_full_frame.rgba)
        .filter(|(thumbnail, full)| thumbnail != full)
        .count();
    assert_eq!(
        (
            thumbnail,
            from_thumbnail.dimensions,
            from_thumbnail.sequence,
            from_thumbnail.rgba.len(),
            differing
        ),
        (
            Some(Dimensions::new(640, 360)?),
            from_full_frame.dimensions,
            from_full_frame.sequence,
            from_full_frame.rgba.len(),
            0
        )
    );
    Ok(())
}

#[rstest]
#[case::upload(CaptureFormat::Rgba)]
#[case::software_decoded_jpeg(CaptureFormat::Mjpeg)]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn previews_of_gpu_input_read_its_thumbnail(
    #[case] format: CaptureFormat,
) -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(1280, 720)?;
    let (rgba, _) = scene(1280, 720);
    let pixels = if format == CaptureFormat::Mjpeg {
        let rgb: Vec<_> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[r, g, b, _]| [r, g, b])
            .collect();
        let mut jpeg = Vec::new();
        jpeg_encoder::Encoder::new(&mut jpeg, 90).encode(
            &rgb,
            1280,
            720,
            jpeg_encoder::ColorType::Rgb,
        )?;
        jpeg
    } else {
        rgba
    };
    let captured = CapturedFrame::new(dimensions, format, &pixels, 0, 7, 3);
    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let builder = PipelineController::builder(
        EffectRegistry::with_builtin_effects(),
        EffectConfig::Passthrough,
        SinkInfo {
            name: "out".into(),
            description: "Output".into(),
        },
    );
    let importer = Arc::new(
        GpuImporter::new(context).with_input_preview_demand(builder.input_preview_demand()),
    );
    let controller = builder.build()?;
    let prepare = || Arc::clone(&importer).prepare_import(&captured);
    let thumbnail_dimensions = |frame: &VideoFrame| {
        frame
            .device()
            .expect("the imported frame is on the GPU")
            .thumbnail()
            .map(|thumbnail| thumbnail.dimensions())
    };
    let before = thumbnail_dimensions(&prepare()?.finish()?);
    let first_viewer = controller.lease_input()?;
    let second_viewer = controller.lease_input()?;
    let first = prepare()?;
    drop(first_viewer);
    let second = prepare()?;
    let frame = first.finish()?;
    let still_watched = thumbnail_dimensions(&second.finish()?);
    drop(second_viewer);
    let after = thumbnail_dimensions(&prepare()?.finish()?);

    let actual = downsample_preview(&frame, PreviewWidth::THUMBNAIL)?;
    let expected = downsample_preview(&CpuImporter.import(&captured)?, PreviewWidth::THUMBNAIL)?;

    let differing = actual
        .rgba
        .iter()
        .zip(&expected.rgba)
        .filter(|(gpu, cpu)| gpu != cpu)
        .count();
    assert_eq!(
        (
            [before, thumbnail_dimensions(&frame), still_watched, after],
            actual.dimensions,
            actual.sequence,
            actual.rgba.len(),
            differing
        ),
        (
            [
                None,
                Some(expected.dimensions),
                Some(expected.dimensions),
                None
            ],
            expected.dimensions,
            expected.sequence,
            expected.rgba.len(),
            0
        )
    );
    Ok(())
}

#[test]
#[ignore = "needs a Vulkan device; `nix flake check` runs it on lavapipe"]
fn frames_that_the_gpu_does_not_read_use_the_cpu() -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = Dimensions::new(6, 4)?;
    let pixels: Vec<u8> = (0..6 * 4 * 3)
        .map(|index| u8::try_from(index % 251).unwrap_or(0))
        .collect();
    let frame = VideoFrame::packed(dimensions, PixelFormat::Rgb8, 0, 0, pixels)?;
    let depth = DepthMap::new(dimensions, vec![2.0; 24], 500.0)?;
    let built_in = BuiltInEffect::DepthFog(DepthFogConfig::default());
    let expected = effect_for(&built_in)?.apply(&frame, Some(&depth))?;

    let context = Arc::new(LazyGpuContext::new(GpuPolicy::Any));
    let actual = GpuEffect::wrap(&context, effect_for(&built_in)?).apply(&frame, Some(&depth))?;

    assert_eq!(actual, expected);
    Ok(())
}
