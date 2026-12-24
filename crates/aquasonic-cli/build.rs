fn main() {
    println!("cargo:rerun-if-changed=../../assets/logo.ico");

    #[cfg(windows)]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("../../assets/logo.ico")
            .set("ProductName", "AquaSonic")
            .set(
                "FileDescription",
                "AquaSonic Bioacoustics & Marine PAM Command-Line Interface",
            )
            .set("FileVersion", "1.0.0.0")
            .set("ProductVersion", "1.0.0.0")
            .set("CompanyName", "Anbu Saravanan")
            .set("LegalCopyright", "Copyright (c) 2027 Anbu Saravanan (MIT)");
        res.compile()
            .expect("Failed to compile Win32 icon and version resource for aquasonic");
    }
}
