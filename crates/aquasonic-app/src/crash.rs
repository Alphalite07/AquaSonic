use chrono::Utc;
use std::backtrace::Backtrace;
use std::fs;
use std::path::PathBuf;

/// Directory for persistent AquaSonic crash logs (never fails silently like standalone MATLAB apps!).
pub fn crash_log_dir() -> PathBuf {
    let base = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join("aquasonic_logs");
    if fs::create_dir_all(&dir).is_ok() {
        return dir;
    }
    let fallback = std::env::temp_dir().join("aquasonic_logs");
    let _ = fs::create_dir_all(&fallback);
    fallback
}

/// Install a global panic guard that writes a full stack trace to disk AND pops up a native OS error dialog.
pub fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        // Millis + pid: two crashes in the same second must not
        // overwrite each other's log.
        let ts = format!(
            "{}-{:03}-{}",
            Utc::now().format("%Y%m%d-%H%M%S"),
            Utc::now().timestamp_subsec_millis(),
            std::process::id()
        );
        let thread_name = std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string();
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown location".into());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "non-string panic payload".into()
        };
        let bt = Backtrace::force_capture();

        let report = format!(
            "=== AquaSonic Unexpected Crash Report ===\n\
             Timestamp (UTC): {}\n\
             Thread:          {}\n\
             Location:        {}\n\
             Message:         {}\n\n\
             Backtrace:\n{}\n",
            Utc::now().to_rfc3339(),
            thread_name,
            location,
            payload,
            bt
        );

        let log_path = crash_log_dir().join(format!("crash-{}.log", ts));
        let saved_note = match fs::write(&log_path, &report) {
            Ok(()) => format!("Saved full crash log to:\n{}", log_path.display()),
            Err(e) => format!("(Could not write crash log: {})", e),
        };

        eprintln!("{}", report);

        // Native OS modal dialog so colleagues ALWAYS see the exact cause instead of silent exit!
        #[cfg(not(target_arch = "wasm32"))]
        let _ = rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("AquaSonic — Unexpected Error")
            .set_description(format!(
                "AquaSonic encountered an unexpected error:\n\n{}\nLocation: {}\n\n{}",
                payload, location, saved_note
            ))
            .show();
        #[cfg(target_arch = "wasm32")]
        let _ = saved_note;
    }));
}

/// PAMGuard-inspired startup check: detects if a previous session left a crash log.
/// Searches both the exe-adjacent dir and the temp fallback (a crash log
/// written to the fallback when the install dir was unwritable must still
/// be found on the next launch).
pub fn find_latest_crash_log() -> Option<PathBuf> {
    let mut dirs = vec![crash_log_dir()];
    let fallback = std::env::temp_dir().join("aquasonic_logs");
    if !dirs.contains(&fallback) {
        dirs.push(fallback);
    }
    let mut logs: Vec<PathBuf> = dirs
        .iter()
        .filter_map(|dir| fs::read_dir(dir).ok())
        .flat_map(|rd| rd.filter_map(|e| e.ok().map(|x| x.path())))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("crash-") && n.ends_with(".log"))
                .unwrap_or(false)
        })
        .collect();
    logs.sort();
    logs.pop()
}

/// Mark a crash log as seen (rename to `*.log.seen`) so the startup
/// recovery alert fires once, not on every launch forever.
pub fn mark_crash_log_seen(path: &std::path::Path) -> std::io::Result<PathBuf> {
    let seen = path.with_extension("log.seen");
    fs::rename(path, &seen)?;
    Ok(seen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_seen_renames_and_hides_from_alert() {
        let dir = std::env::temp_dir().join(format!("aquasonic-crash-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let log = dir.join("crash-20260101-000000-000-1.log");
        fs::write(&log, "boom").unwrap();
        let seen = mark_crash_log_seen(&log).unwrap();
        assert!(!log.exists());
        assert!(seen.exists());
        assert!(seen.to_string_lossy().ends_with(".log.seen"));
        let _ = fs::remove_dir_all(&dir);
    }
}
