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

Turn the camera on and choose an effect from GNOME's Quick Settings, with a live
preview of what apps receive. The Depth Camera Settings application picks the
camera or video clip, the effect's options and the depth model, without
restarting your call.

[depth-pro-2]: https://github.com/apple-aiml-research/ml-depth-pro-2

## Live demo

Watch `dp2` running in a GNOME 50 desktop session, switching through the
built-in effects with the live virtual camera window alongside the Quick
Settings menu:

![GNOME Shell live demo switching through depth effects][demo-screencast]

[demo-screencast]: docs/demos/gnome-demo.webp

## Controlling dp2 from GNOME

The **Depth Camera** toggle in Quick Settings turns the virtual camera on and
off, and its subtitle names the effect. Its menu shows a live preview of the
virtual camera and lists the effects. While depth runs on the CPU, or cannot
keep up with the camera, a warning under the preview suggests what would help. A
camera icon appears in the top bar while the camera sends video.

**Depth Camera Settings**, at the end of the menu, opens the settings
application. Its Effects page has the output preview and the effect's options,
its Input page has the camera's own preview, the cameras and video files, and
its Models page downloads, uses and removes depth models, and has the **Follow
Movement** switch. The GNOME extension starts the background service when you
log in, and opening the settings starts it too. `dp2` remembers your camera,
effect and model, and starts with them the next time.

You can leave the camera switched on. While no app uses it, `dp2` releases your
webcam after ten seconds, and opens it again when an app starts using the
camera. `dp2` loads the depth model when an app first uses the camera, and
unloads it after five minutes without use. The model takes a few seconds to
load, and until it has loaded the effect treats the whole picture as background
and the menu says that the model is loading. If the camera was on when you
logged out, apps list it again after you log in, and your webcam stays off until
one of them uses the camera.

|                     Quick Settings menu                     |                        Settings: Effects                        |                       Settings: Models                        |
| :---------------------------------------------------------: | :-------------------------------------------------------------: | :-----------------------------------------------------------: |
| ![Depth Camera menu in Quick Settings][shot-quick-settings] | ![Effects page of Depth Camera Settings][shot-settings-effects] | ![Models page of Depth Camera Settings][shot-settings-models] |

[shot-quick-settings]: docs/demos/gnome-effects-menu.png
[shot-settings-effects]: docs/demos/gnome-settings-effects.png
[shot-settings-models]: docs/demos/gnome-models-menu.png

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
provided. Both install the settings application unless `installSettings` is
`false`. Once enabled, turn on the **Depth Camera** extension in GNOME
Extensions and open Quick Settings.

CI builds every commit on `main` and publishes the packages to a binary cache.
Add the cache to your Nix configuration so that Nix downloads `dp2` and does not
compile it:

```nix
{
  nix.settings = {
    extra-substituters = ["https://cupboard.supply/t/dp2"];
    extra-trusted-public-keys = ["cupboard-dp2-1:nDn8OwRf0co4hkiMvs+FLcwEYCZ+/Pz9QG1tdho1GKQ="];
  };
}
```

The cache has the packages as `dp2`'s own flake builds them. If you make `dp2`'s
`nixpkgs` input follow yours, Nix builds different packages, which the cache
does not have. Each commit on `main` is also published to [FlakeHub][flakehub]
as `https://flakehub.com/f/underwhelmingperformance/dp2/*`.

[flakehub]: https://flakehub.com/flake/underwhelmingperformance/dp2

Until a depth model is downloaded, the menu offers to set up depth effects: it
downloads the Small model from Hugging Face into `~/.cache/dp2/models`. Each
version of `dp2` downloads one fixed version of each model and checks the file
against the SHA-256 that `dp2` itself contains, so a change on Hugging Face does
not reach your machine unasked. The top-bar indicator shows the download's
progress. The settings' Models page offers the Small and Base models, **Steady
Depth**, which smooths depth over several frames at some cost in speed and
memory, and **Allow Model Downloads**. The previous model keeps running until a
new one has loaded, and a download in progress can be cancelled. `dp2` checks
for enough free disk space before it starts a download. **Check Now** asks
Hugging Face for newer versions of the models that you have and downloads the
ones that changed. `dp2` then stays on those versions until you check again.

If a download fails, for example because you are offline or low on disk space,
the indicator shows a badge until you open the menu, and a notification appears
if the menu was closed. If a refresh fails, `dp2` keeps using the cached
version. An interrupted or cancelled download keeps its partial file in the
cache, and the next download of the same version continues where it stopped.
`dp2` deletes a partial file that has not been resumed for seven days.

Effects that need depth can be chosen once a model has loaded. While the model
loads, the camera already works: the effect treats the whole picture as
background, so Background Blur blurs everything and Virtual Background shows
only its backdrop, and the real effect takes over when the first depth estimate
arrives. With `--no-auto-download`, downloads stay off and the settings cannot
turn them on.

Turning the toggle off releases your webcam and removes the virtual camera.
`dp2` keeps running with its effect and model loaded, so turning it back on is
quick. To stop `dp2` completely, run `dp2 shutdown`. The next request from Quick
Settings, the settings application or the command line starts it again.

WirePlumber 0.5.19 and later normally discover hardware cameras only while the
user has an active local seat session. A lingering user service can start at
boot before that session exists. If dp2 sees an empty camera list and logind
reports no active local session, both UIs explain that camera discovery may
require a local sign-in. Imported videos remain available.

For a deliberate headless setup, set
`services.dp2.allowCamerasWithoutActiveSeat = true` in either module. This sets
WirePlumber's [camera seat monitoring][wireplumber-camera-seat] to `disabled`.
The NixOS module sets this policy system-wide. The Home Manager module sets it
for the configured user. Clients with the necessary permissions can reach
hardware cameras without an active seat. The option leaves device permissions to
the system.

[wireplumber-camera-seat]:
  https://pipewire.pages.freedesktop.org/wireplumber/daemon/configuration/video.html#logind-integration

To use an NVIDIA or AMD GPU on NixOS, pass a GPU-enabled ONNX Runtime package
via `services.dp2.onnxruntimePackage` (for example
`pkgs.onnxruntime.override { cudaSupport = true; }`). `dp2` detects CUDA,
MIGraphX, OpenVINO, WebGPU, and CoreML automatically and falls back to CPU when
no GPU runtime is present.

Two more GPU runtimes come as plugins: AMD's MIGraphX, and WebGPU, which runs on
any GPU with a Vulkan driver. The NixOS and Home Manager modules register the
packaged plugins with `services.dp2.executionProviders.migraphx.enable` and
`services.dp2.executionProviders.webgpu.enable`. Both options default to
`false`. Set `services.dp2.executionProvider` to `migraphx` or `webgpu` to
select a provider explicitly. [The architecture notes][plugins-doc] describe how
to register a plugin library by hand.

[plugins-doc]: docs/architecture.md#execution-provider-plugins

The MIGraphX package supports AMD `gfx1152` and `gfx1151` on x86-64 Linux. Set
`services.dp2.executionProviders.migraphx.gpuTarget` for the host GPU. On NixOS,
add accounts that run the daemon outside an active local session to
`services.dp2.executionProviders.migraphx.users`. The NixOS module grants those
accounts membership in the `render` group. With Home Manager, the host must
grant the user access to `/dev/kfd` and the GPU's render node.

MIGraphX compiles a model before its first frame, which takes a few minutes.
`dp2` keeps the compiled program in `$XDG_CACHE_HOME/dp2/compiled`, or in the
directory given by `--compiled-model-dir`, so later loads of the same model skip
the compilation.

On MIGraphX, CUDA and WebGPU, `dp2` also prepares a half-precision copy of each
model the first time that the model runs, checks that its depth matches the
original, and switches to it. Depth starts on the original model at once and
becomes faster when the copy is ready.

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
dp2 set-motion-compensation off  # apply each depth map as it is
dp2 set-standby-after 60         # release the webcam after a minute without use
dp2 set-release-model-after never  # keep the depth model loaded
dp2 stop          # release the camera and remove the virtual camera
dp2 start         # open the camera again
dp2 shutdown      # exit the daemon
```

`dp2 download-model s` asks the daemon to download a model without switching to
it, and waits for the download to finish. The daemon makes the model active only
if no model is active yet. The daemon is the only process that writes the model
cache.

`--hub-endpoint` (or `DP2_HUB_ENDPOINT`) sets the base URL for model downloads.
It defaults to `https://huggingface.co` and accepts a Hugging Face mirror URL.

## Performance notes

The virtual camera always runs at your camera's own frame rate. Depth is
estimated at its own rate, and each frame uses the newest depth map, so a slower
depth model shows as depth that trails fast movement, not as a slower camera.
With **Follow Movement** on, which is the default, the effects on a GPU move
each depth map along with the picture until the next map arrives, so the cut
around a moving subject trails less. How often depth updates depends on your
hardware and the model:

| Hardware and mode                                         | Depth updates per second | Notes                                      |
| --------------------------------------------------------- | ------------------------ | ------------------------------------------ |
| CPU only (Depth Pro 2 Small)                              | 2 to 4                   | Around 2 in a software VM                  |
| AMD Radeon 860M, integrated (MIGraphX, Depth Pro 2 Small) | About 40                 | With Steady Depth and a 16:9 camera        |
| NVIDIA GPU (ONNX Runtime CUDA FP16)                       | 85 to 114                | Around 87 with Steady Depth on an RTX 3090 |
| Passthrough                                               | None                     | Skips depth estimation completely          |

`dp2` fits the depth model to the shape of your camera's picture. A widescreen
camera therefore gets depth sooner than a 4:3 camera: on the Radeon 860M above,
a 4:3 camera gets about 27 updates per second. `dp2 run --model-grid exported`
turns this off.

## Contributing and internals

For crate layout, architecture, Varlink protocol details, test suites, and
development workflows, see [docs/architecture.md][arch-doc].
[docs/ci.md][ci-doc] describes what CI builds and how to add a check.

[arch-doc]: docs/architecture.md
[ci-doc]: docs/ci.md

## Licence

`dp2` is free software distributed under the GNU General Public License v3.0 or
later (`GPL-3.0-or-later`). Depth Pro 2 ONNX model weights are distributed
separately under Apple's Machine Learning Research Model License.
