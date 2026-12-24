//! Browser WebAssembly (`wasm32`) bridge for lazy-fetched demo clips,
//! `<input type="file">` picker, Blob downloads, and URL query deep-links.

#[cfg(target_arch = "wasm32")]
use std::sync::mpsc::Sender;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsCast;

#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone)]
pub struct WebLoadedFile {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// Asynchronously fetch a demo clip from the web host (`demo/...`) without embedding into `.wasm`.
#[cfg(target_arch = "wasm32")]
pub fn fetch_demo_clip(
    url: String,
    name: String,
    tx: Sender<Result<WebLoadedFile, String>>,
    ctx: egui::Context,
) {
    wasm_bindgen_futures::spawn_local(async move {
        let res = fetch_bytes(&url).await;
        match res {
            Ok(bytes) => {
                let _ = tx.send(Ok(WebLoadedFile { name, bytes }));
            }
            Err(err) => {
                let _ = tx.send(Err(format!("Failed to fetch {}: {}", url, err)));
            }
        }
        ctx.request_repaint();
    });
}

#[cfg(target_arch = "wasm32")]
async fn fetch_bytes(url: &str) -> Result<Vec<u8>, String> {
    let window = web_sys::window().ok_or_else(|| "No browser window".to_string())?;
    let resp_val = wasm_bindgen_futures::JsFuture::from(window.fetch_with_str(url))
        .await
        .map_err(|e| format!("{:?}", e))?;
    let resp: web_sys::Response = resp_val.dyn_into().map_err(|e| format!("{:?}", e))?;
    if !resp.ok() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let buf_promise = resp.array_buffer().map_err(|e| format!("{:?}", e))?;
    let buf_val = wasm_bindgen_futures::JsFuture::from(buf_promise)
        .await
        .map_err(|e| format!("{:?}", e))?;
    let u8_arr = js_sys::Uint8Array::new(&buf_val);
    Ok(u8_arr.to_vec())
}

/// Open a native browser `<input type="file">` dialog and send selected file bytes to `tx`.
#[cfg(target_arch = "wasm32")]
pub fn trigger_browser_file_picker(
    tx: Sender<Result<WebLoadedFile, String>>,
    ctx: egui::Context,
) {
    let Some(window) = web_sys::window() else { return };
    let Some(doc) = window.document() else { return };
    let Ok(el) = doc.create_element("input") else { return };
    let Ok(input) = el.dyn_into::<web_sys::HtmlInputElement>() else { return };
    input.set_type("file");
    input.set_accept(".wav,.flac,.mp3,.ogg,.m4a,.aiff,.x.wav,.tf,.txt");
    let input_clone = input.clone();
    let onchange = Closure::<dyn FnMut()>::new(move || {
        let Some(files) = input_clone.files() else { return };
        let Some(file) = files.get(0) else { return };
        let name = file.name();
        let Ok(reader) = web_sys::FileReader::new() else { return };
        let reader_clone = reader.clone();
        let tx_inner = tx.clone();
        let ctx_inner = ctx.clone();
        let onload = Closure::<dyn FnMut()>::new(move || {
            if let Ok(result) = reader_clone.result() {
                let u8_arr = js_sys::Uint8Array::new(&result);
                let _ = tx_inner.send(Ok(WebLoadedFile {
                    name: name.clone(),
                    bytes: u8_arr.to_vec(),
                }));
                ctx_inner.request_repaint();
            }
        });
        reader.set_onload(Some(onload.as_ref().unchecked_ref()));
        onload.forget();
        let _ = reader.read_as_array_buffer(&file);
    });
    input.set_onchange(Some(onchange.as_ref().unchecked_ref()));
    onchange.forget();
    input.click();
}

/// Trigger a browser file download via `Blob` + `<a download="...">`.
#[cfg(target_arch = "wasm32")]
pub fn trigger_browser_download(filename: &str, mime: &str, bytes: &[u8]) {
    let Some(window) = web_sys::window() else { return };
    let Some(doc) = window.document() else { return };
    let u8_arr = js_sys::Uint8Array::from(bytes);
    let parts = js_sys::Array::new();
    parts.push(&u8_arr.buffer());
    let bag = web_sys::BlobPropertyBag::new();
    bag.set_type(mime);
    let Ok(blob) = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &bag) else {
        return;
    };
    let Ok(url) = web_sys::Url::create_object_url_with_blob(&blob) else {
        return;
    };
    if let Ok(el) = doc.create_element("a") {
        if let Ok(a) = el.dyn_into::<web_sys::HtmlAnchorElement>() {
            a.set_href(&url);
            a.set_download(filename);
            a.click();
        }
    }
    let _ = web_sys::Url::revoke_object_url(&url);
}

/// Read an optional query parameter from `window.location.search` (e.g. `?workspace=triton`).
#[cfg(target_arch = "wasm32")]
pub fn read_url_query_param(key: &str) -> Option<String> {
    let window = web_sys::window()?;
    let search = window.location().search().ok()?;
    let trimmed = search.trim_start_matches('?');
    for pair in trimmed.split('&') {
        let mut it = pair.splitn(2, '=');
        if it.next() == Some(key) {
            return it.next().map(|v| v.to_string());
        }
    }
    None
}

/// Open a URL (e.g. a Trunk-copied PDF or external citation link) in a new browser tab.
#[cfg(target_arch = "wasm32")]
pub fn open_url_new_tab(url: &str) {
    if let Some(window) = web_sys::window() {
        let _ = window.open_with_url_and_target(url, "_blank");
    }
}
