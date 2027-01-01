//! The web console at `/ui/`: the files of `minnal_db_api/ui`, compiled into the program.
//!
//! The console finds the API from its own address, by taking `/ui/` off the end, so it
//! also works where another program serves [`router`](super::router) under a path.

use axum::{
    Router,
    http::{
        StatusCode,
        header::{CACHE_CONTROL, CONTENT_SECURITY_POLICY, CONTENT_TYPE, LOCATION, REFERRER_POLICY, X_CONTENT_TYPE_OPTIONS},
    },
    routing::get,
};

/// What the console's page may do. Its buttons use inline handlers and it builds
/// elements with inline styles, so both are allowed. It may send requests to any server,
/// because its *API URL* field can name one. Only a page of the same origin may frame it.
const POLICY: &str = "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; \
                      img-src 'self' data:; connect-src http: https:; base-uri 'none'; form-action 'none'; \
                      frame-ancestors 'self'";

const HTML: &str = "text/html; charset=utf-8";
const CSS: &str = "text/css; charset=utf-8";
const JS: &str = "text/javascript; charset=utf-8";
const SVG: &str = "image/svg+xml";

/// One file of the console.
struct File {
    /// Its path under `minnal_db_api/ui`, and under `/ui/`.
    path: &'static str,
    content_type: &'static str,
    content: &'static str,
}

macro_rules! file {
    ($path:literal, $content_type:expr) => {
        File {
            path: $path,
            content_type: $content_type,
            content: include_str!(concat!("../../ui/", $path)),
        }
    };
}

/// Every file the console loads. A new file needs a line here.
const FILES: &[File] = &[
    file!("index.html", HTML),
    file!("css/style.css", CSS),
    file!("img/logo.svg", SVG),
    file!("js/api.js", JS),
    file!("js/app.js", JS),
    file!("js/lifecycle.js", JS),
    file!("js/ops_history.js", JS),
    file!("js/probe_trace.js", JS),
    file!("js/tab_guides.js", JS),
    file!("js/tooltips.js", JS),
    file!("js/vector_ops.js", JS),
    file!("js/vector_settings.js", JS),
    file!("js/vendor/d3.min.js", JS),
];

/// The console's routes: `/ui/` and its files, and `/ui`, which leads to `/ui/`.
pub fn router<S: Clone + Send + Sync + 'static>() -> Router<S> {
    // Relative, because only the browser knows the path these routes are served under.
    let mut router = Router::new().route("/ui", get(|| async { (StatusCode::TEMPORARY_REDIRECT, [(LOCATION, "ui/")]) }));
    for file in FILES {
        let serve = get(move || async move {
            let headers = [
                (CONTENT_TYPE, file.content_type),
                (CONTENT_SECURITY_POLICY, POLICY),
                (X_CONTENT_TYPE_OPTIONS, "nosniff"),
                (REFERRER_POLICY, "no-referrer"),
                // The files change with the program and have no version in their names.
                (CACHE_CONTROL, "no-cache"),
            ];
            (headers, content(file).await)
        });
        if file.path == "index.html" {
            router = router.route("/ui/", serve.clone());
        }
        router = router.route(&format!("/ui/{}", file.path), serve);
    }
    router
}

/// The text of `file`. A debug build reads it from the source tree, so that an edit shows
/// when the page is reloaded; without the source tree it has the compiled-in text.
async fn content(file: &File) -> String {
    #[cfg(debug_assertions)]
    if let Ok(text) = tokio::fs::read_to_string(format!("{}/ui/{}", env!("CARGO_MANIFEST_DIR"), file.path)).await {
        return text;
    }
    file.content.to_owned()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn files_in(dir: &Path, found: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files_in(&path, found);
            } else {
                let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("ui");
                found.push(path.strip_prefix(root).unwrap().to_str().unwrap().to_owned());
            }
        }
    }

    #[test]
    fn every_file_of_the_console_is_served() {
        let mut on_disk = Vec::new();
        files_in(&Path::new(env!("CARGO_MANIFEST_DIR")).join("ui"), &mut on_disk);
        on_disk.retain(|f| f != "README.md");
        on_disk.sort();
        let mut served: Vec<_> = FILES.iter().map(|f| f.path.to_owned()).collect();
        served.sort();
        assert_eq!(served, on_disk);
    }

    /// An address that starts with `/` would miss the path another program serves the API under.
    #[test]
    fn the_page_loads_its_files_by_relative_address() {
        let page = FILES.iter().find(|f| f.path == "index.html").unwrap().content;
        let addresses: Vec<_> = ["src=\"", "href=\""]
            .iter()
            .flat_map(|attribute| page.split(attribute).skip(1))
            .map(|rest| rest.split('"').next().unwrap())
            .collect();
        assert!(!addresses.is_empty());
        for address in addresses {
            assert!(FILES.iter().any(|f| f.path == address), "{address} is not served");
        }
    }
}
