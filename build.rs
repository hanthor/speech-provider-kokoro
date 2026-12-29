// SPDX-License-Identifier: GPL-3.0-or-later
//
//   MODEL_DIR         default directory with the Kokoro .onnx and voices*.bin
//   ONNXRUNTIME_LIB   path of libonnxruntime.so loaded at run time
//   ESPEAK_DATA_DIR   espeak-ng-data directory (empty: eSpeak NG's default)
//
// The first two and the third can be overridden with KOKORO_MODEL_PATH,
// KOKORO_ONNXRUNTIME and KOKORO_ESPEAK_DATA.

use std::{env, fs, path::PathBuf};

fn main() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for (var, file, default) in [
        ("MODEL_DIR", "model_path.txt", "kokoro"),
        ("ONNXRUNTIME_LIB", "onnxruntime_path.txt", ""),
        ("ESPEAK_DATA_DIR", "espeak_data_path.txt", ""),
    ] {
        let value = env::var(var).unwrap_or_else(|_| default.to_string());
        fs::write(out_dir.join(file), value).unwrap();
        println!("cargo::rerun-if-env-changed={var}");
    }
    // The system espeak-ng may ship only the runtime soname, without the development symlink.
    println!("cargo::rustc-link-arg=-l:libespeak-ng.so.1");
    println!("cargo::rerun-if-changed=build.rs");
}
