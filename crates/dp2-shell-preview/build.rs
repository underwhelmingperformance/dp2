// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

//! Generates the Cogl bindings for the installed Mutter API.

#[cfg(target_os = "linux")]
fn main() {
    use std::{env, path::PathBuf};

    #[derive(Debug)]
    struct EnumVariants;

    impl bindgen::callbacks::ParseCallbacks for EnumVariants {
        fn enum_variant_behavior(
            &self,
            _enum_name: Option<&str>,
            variant: &str,
            _value: bindgen::callbacks::EnumVariantValue,
        ) -> Option<bindgen::callbacks::EnumVariantCustomBehavior> {
            if matches!(
                variant,
                "COGL_PIXEL_FORMAT_RGBA_8888_PRE"
                    | "COGL_PIXEL_FORMAT_BGRA_8888_PRE"
                    | "COGL_PIXEL_FORMAT_RGB_888"
                    | "COGL_PIXEL_FORMAT_BGR_888"
                    | "COGL_EGL_IMAGE_FLAG_NONE"
                    | "G_IO_IN"
                    | "G_IO_ERR"
                    | "G_IO_HUP"
                    | "G_IO_NVAL"
            ) {
                return None;
            }
            Some(bindgen::callbacks::EnumVariantCustomBehavior::Hide)
        }
    }

    let (api, cogl) = [51, 18, 17, 16]
        .into_iter()
        .find_map(|api| {
            pkg_config::probe_library(&format!("mutter-cogl-{api}"))
                .ok()
                .map(|cogl| (api, cogl))
        })
        .expect("install the Cogl development files for GNOME Shell 48 to 51");
    for path in &cogl.link_paths {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", path.display());
    }
    println!("cargo:rustc-check-cfg=cfg(cogl_renderer_egl)");
    if api == 51 {
        println!("cargo:rustc-cfg=cogl_renderer_egl");
    }

    let glib = pkg_config::probe_library("glib-2.0").expect("install the GLib development files");
    let mtk = pkg_config::Config::new()
        .cargo_metadata(false)
        .probe(&format!("mutter-mtk-{api}"))
        .expect("install the Mutter Toolkit development files");
    let clang_args = cogl
        .include_paths
        .iter()
        .chain(&glib.include_paths)
        .chain(&mtk.include_paths)
        .map(|path| format!("-I{}", path.display()));
    let display_api = if api == 51 {
        "cogl_(context_get_renderer|renderer_egl_(get_type|get_edisplay))"
    } else {
        "cogl_context_get_egl_display"
    };
    bindgen::Builder::default()
        .header_contents(
            "dp2-cogl.h",
            "#define HAVE_EGL 1\n#define COGL_ENABLE_EXPERIMENTAL_API\n#include <EGL/egl.h>\n#include <cogl/cogl.h>\n#include <glib-unix.h>",
        )
        .clang_args(clang_args)
        .allowlist_function("cogl_(context_(flush|get_type)|texture_(get_type|set_region)|texture_2d_new_(from_egl_image|with_size))")
        .allowlist_function(display_api)
        .allowlist_function("g_unix_fd_add_full")
        .allowlist_var("COGL_(PIXEL_FORMAT_(RGBA_8888_PRE|BGRA_8888_PRE|RGB_888|BGR_888)|EGL_IMAGE_FLAG_NONE)")
        .blocklist_type("GType|gsize")
        .raw_line("use glib::ffi::GType;")
        .opaque_type("_.*")
        .derive_debug(false)
        .generate_comments(false)
        .layout_tests(false)
        .prepend_enum_name(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .parse_callbacks(Box::new(EnumVariants))
        .generate()
        .expect("bind Cogl and the GLib Unix FD source")
        .write_to_file(PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR")).join("cogl.rs"))
        .expect("write Cogl bindings");
}

#[cfg(not(target_os = "linux"))]
fn main() {}
