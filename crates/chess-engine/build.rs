// SPDX-License-Identifier: GPL-3.0-or-later

fn main() {
    #[cfg(windows)]
    {
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
            let icon_path = "../../assets/bytal.ico";
            println!("cargo:rerun-if-changed={icon_path}");
            let mut res = winresource::WindowsResource::new();
            res.set_icon(icon_path);
            res.set("ProductName", "Bytal Engine");
            res.set("FileDescription", "Bytal Engine — Compact Aggressive Rust UCI Chess Engine");
            res.set("LegalCopyright", "Copyright (c) 2026 kyretip (GPL-3.0-or-later)");
            if let Err(err) = res.compile() {
                panic!("failed to compile Windows icon resource: {err}");
            }
        }
    }
}
