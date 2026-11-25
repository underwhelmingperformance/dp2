<!--
SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# dp2

Turn any webcam (or looping video file) on Linux into a depth-aware virtual
camera.

`dp2` estimates real 3D distance for every pixel in your camera feed using
[Depth Pro 2][depth-pro-2], applies live visual effects, and publishes the
result as a standard virtual camera that works in Firefox, Chrome, OBS, Zoom,
Discord, and any other PipeWire-compatible application.

Control everything from the GNOME top bar: preview your virtual camera live,
switch effects and options on the fly, pick a camera or video clip, and change
model sizes without restarting your call.

[depth-pro-2]: https://github.com/apple-aiml-research/ml-depth-pro-2

## Live demo

Watch `dp2` running in a GNOME 50 desktop session, switching through the
built-in effects with the live virtual camera window alongside the top-bar menu:

![GNOME Shell live demo switching through depth effects][demo-screencast]

[demo-screencast]: docs/demos/gnome-demo.webp

## Controlling dp2 from GNOME

Click the camera icon in the GNOME top bar to open a live preview of your
virtual camera and switch effects, models, or input sources at any time. The
background service starts automatically when you turn the camera on, import a
video, or choose an effect from the menu. The **Virtual Camera** switch in the
menu turns the virtual camera off and on again.

|              Grouped effect menu               |              Depth Pro 2 model sizes              |
| :--------------------------------------------: | :-----------------------------------------------: |
| ![Effect menu in GNOME Shell][shot-effect-nav] | ![Model picker in GNOME Shell][shot-model-picker] |

[shot-effect-nav]: docs/demos/gnome-effects-menu.png
[shot-model-picker]: docs/demos/gnome-models-menu.png

## Effects

Every effect below adapts to your scene automatically, and each one exposes
tuning options directly in the GNOME menu or from the command line.

### Background Blur

Keeps you sharp while softly blurring everything behind you. The depth cutoff
adapts automatically to the foreground subject, or you can pick a fixed distance
(`1.5 m`, `2.5 m`, or `4.0 m`) and blur strength (`Soft`, `Medium`, or
`Strong`).

![Background Blur effect in GNOME Shell][shot-bg-blur]

[shot-bg-blur]: docs/demos/gnome-effect-background-blur.png

### Portrait Bokeh

Simulates a shallow-depth-of-field camera lens: objects near the focus plane
stay crisp, while anything closer or farther fades progressively into smooth
bokeh. Leave **Focus Distance** on `Auto` to track the central subject, or lock
it to `Near`, `Mid`, or `Far`.

![Portrait Bokeh effect in GNOME Shell][shot-bokeh]

[shot-bokeh]: docs/demos/gnome-effect-portrait-bokeh.png

### Virtual Background

Replaces everything behind the subject with a soft-edged backdrop: a warm
`Sunset` gradient, `Studio` blue, `Dark` slate, or `Chroma Key` green for
compositing in OBS without a physical green screen.

![Virtual Background effect in GNOME Shell][shot-virtual-bg]

[shot-virtual-bg]: docs/demos/gnome-effect-virtual-background.png

### Colour Pop

Keeps the foreground subject in full colour while turning the background into
high-contrast `Monochrome`, warm `Sepia`, or a subtly `Dimmed` backdrop.

![Colour Pop effect in GNOME Shell][shot-colour-pop]

[shot-colour-pop]: docs/demos/gnome-effect-colour-pop.png

### Atmospheric Fog

Fades distant parts of your room or scene into exponential haze based on true
distance. Choose between `Mist`, `Golden Hour`, and `Cyber` tints with `Light`,
`Medium`, or `Heavy` density.

![Atmospheric Fog effect in GNOME Shell][shot-fog]

[shot-fog]: docs/demos/gnome-effect-atmospheric-fog.png

### Lidar Contours

Draws glowing topographic elevation rings across the 3D scene like a lidar
scanner. Switch between `Overlay` (rings over your live camera), `Lidar Dark`,
and `Blueprint` with `Fine`, `Medium`, or `Wide` ring spacing.

![Lidar Contours effect in GNOME Shell][shot-contours]

[shot-contours]: docs/demos/gnome-effect-lidar-contours.png

### Depth Relighting

Computes 3D surface orientation from the depth map and lights your scene with
virtual directional lights. Pick from `Neon` (dual magenta and cyan side
lights), `Studio` key light, `Warm Rim`, or high-contrast `Noir`.

![Depth Relighting effect in GNOME Shell][shot-relight]

[shot-relight]: docs/demos/gnome-effect-depth-relighting.png

### 3D Anaglyph

Turns a single ordinary webcam into a stereoscopic red-cyan 3D camera using
depth-based horizontal disparity. Put on a pair of classic red-cyan 3D glasses
and tune **3D Depth** between `Subtle`, `Medium`, and `Strong`.

![3D Anaglyph effect in GNOME Shell][shot-anaglyph]

[shot-anaglyph]: docs/demos/gnome-effect-anaglyph-3d.png

### Depth Map

Visualises the live metric depth estimate directly using `Turbo`, `Viridis`,
`Magma`, or `Greyscale` palettes, with an **Invert Depth** toggle.

![Depth Map effect in GNOME Shell][shot-depth-map]

[shot-depth-map]: docs/demos/gnome-effect-depth-map.png

### Split View

Shows your original camera on the left and the live colour-mapped depth view on
the right, separated by a crisp centre divider.

![Split View effect in GNOME Shell][shot-split-view]

[shot-split-view]: docs/demos/gnome-effect-split-view.png

### Passthrough

Sends your original camera feed straight through untouched and skips depth
estimation altogether, dropping CPU and GPU usage when you want a normal camera.

![Passthrough effect in GNOME Shell][shot-passthrough]

[shot-passthrough]: docs/demos/gnome-effect-passthrough.png

## Getting started

### On NixOS

Add `dp2` to your flake inputs and enable the module to install the virtual
camera service and the GNOME Shell extension together:

```nix
{
  imports = [inputs.dp2.nixosModules.default];

  services.dp2 = {
    enable = true;
    installGnomeExtension = true;
  };
}
```

A Home Manager module (`inputs.dp2.homeManagerModules.default`) is also
provided. Once enabled, turn on the **Depth Pro 2 Camera** extension in GNOME
Extensions, open the top-bar menu, and choose your webcam or any video file.

The Model menu marks models that are not downloaded yet. Selecting one downloads
it from Hugging Face into `~/.cache/dp2/models`, shows the progress in the menu,
and checks the file against its published SHA-256 before using it. The previous
model keeps running until the new one has loaded, and the menu offers to cancel
a download in progress. `dp2` checks for enough free disk space before it starts
a download. **Refresh Models** downloads a cached model again only when Hugging
Face publishes a different version.

If the first download of a model fails, for example because you are offline or
low on disk space, the menu marks the model **Download Failed**. If a refresh
fails, `dp2` keeps using the cached version and the menu marks the model
**Update Failed**. An interrupted or cancelled download keeps its partial file
in the cache, and the next download of the same version continues where it
stopped. `dp2` deletes a partial file that has not been resumed for seven days.
The menu's **Remove** items delete a downloaded model, or a partial download,
that is not in use.

Effects that need depth can be chosen once a model has loaded. Until then, the
start-up effect publishes no frames and the virtual camera does not appear. With
`--no-auto-download`, the menu lists the models that are not downloaded but
disables them, and downloaded models can still be removed.

The **Virtual Camera** switch releases your webcam and removes the virtual
camera. `dp2` keeps running with its effect and model loaded, so switching the
camera back on is quick. To stop `dp2` completely, run `dp2 shutdown`. The next
request from the menu or the command line starts it again.

To use an NVIDIA or AMD GPU on NixOS, pass a GPU-enabled ONNX Runtime package
via `services.dp2.onnxruntimePackage` (for example
`pkgs.onnxruntime.override { cudaSupport = true; }`). `dp2` detects CUDA, ROCm,
MIGraphX, OpenVINO, WebGPU, and CoreML automatically and falls back to CPU when
no GPU runtime is present.

### From the command line

You can also run and control `dp2` from a terminal:

```sh
nix run github:underwhelmingperformance/dp2 -- --help
```

Common commands while `dp2` is running:

```sh
dp2 status
dp2 list-effects
dp2 set-effect custom background-blur --param blur_radius=10
dp2 set-effect custom colour-pop --param style=monochrome
dp2 set-effect depth-map --colormap viridis
dp2 set-effect passthrough
dp2 import-video /path/to/clip.webm
dp2 list-models
dp2 set-model s-stream4
dp2 refresh-models
dp2 list-jobs
dp2 cancel-job 3
dp2 watch-job 3   # follow a job started elsewhere until it ends
dp2 remove-model b
dp2 stop          # release the camera and remove the virtual camera
dp2 start         # open the camera again
dp2 shutdown      # exit the daemon
```

`dp2 download-model s` downloads a model into the same cache without a running
daemon. A running daemon finds the model there the next time you select it. If
the daemon is downloading the same model at the same time, `download-model`
fails with an error saying that another process is downloading it.

`--hub-endpoint` (or `DP2_HUB_ENDPOINT`) points downloads at a Hugging Face
mirror instead of `https://huggingface.co`.

## Performance notes

Frame rate depends on your hardware and chosen Depth Pro 2 model size:

| Hardware and mode                     | Typical frame rate | Notes                                                           |
| ------------------------------------- | ------------------ | --------------------------------------------------------------- |
| CPU only (Depth Pro 2 Small, 640×480) | 2 to 4 FPS         | Around 2 FPS in a software VM, 3 to 4 FPS on a fast desktop CPU |
| NVIDIA GPU (ONNX Runtime CUDA FP16)   | 85 to 114 FPS      | Around 87 FPS in streaming mode on an RTX 3090                  |
| Passthrough                           | Native camera FPS  | Skips depth estimation completely                               |

## Contributing and internals

For crate layout, architecture, Varlink protocol details, test suites, and
development workflows, see [docs/architecture.md][arch-doc].

[arch-doc]: docs/architecture.md

## Licence

`dp2` is free software distributed under the GNU General Public License v3.0 or
later (`GPL-3.0-or-later`). Depth Pro 2 ONNX model weights are distributed
separately under Apple's Machine Learning Research Model License.
