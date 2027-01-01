//! The API as a library: another program serves the routes, under a path of its
//! own, over a store it opened itself.

use std::net::SocketAddr;

use axum::{Router, routing::get};
use minnal_db::{DocStore, config_file::ConfigFile};
use minnal_db_api::{AppState, router};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Send one request and return the status and the body.
async fn send(addr: SocketAddr, method: &str, path: &str, body: Option<Value>) -> (u16, String) {
    let body = body.map(|b| b.to_string()).unwrap_or_default();
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).await.unwrap();
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_owned())
}

#[tokio::test]
async fn another_program_can_serve_the_api_under_its_own_path() {
    let dir = std::env::temp_dir().join(format!("minnal-api-embedded-{}", std::process::id()));
    let config = ConfigFile::default();
    let store = DocStore::builder(&dir).config_file(&config).open().await.unwrap();
    let api = router(AppState::new(store.clone(), Some(config.semantic_search_config())));
    let app = Router::new().route("/health", get(|| async { "mine" })).nest("/engine", api);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await });

    let schema = json!({
        "store_type": "doc", "namespace": "docs", "key_type": "u64",
        "indices": [{ "field": "tag", "index_type": "str" }],
    });
    let (status, body) = send(addr, "POST", "/engine/stores", Some(schema)).await;
    assert!((200..300).contains(&status), "{status}: {body}");
    while !store.schemas().iter().any(|s| s.namespace() == "docs") || store.count_docs("docs").await.is_err() {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    let (status, body) = send(addr, "PUT", "/engine/stores/docs/docs/7", Some(json!({"tag": "a"}))).await;
    assert!((200..300).contains(&status), "{status}: {body}");
    let (status, body) = send(addr, "GET", "/engine/stores/docs/docs/7", None).await;
    assert!(status == 200 && body.contains("\"tag\":\"a\""), "{status}: {body}");
    assert_eq!(store.count_docs("docs").await.unwrap(), 1, "the API writes to this program's store");

    assert_eq!(send(addr, "GET", "/engine/admin/storage/health", None).await.0, 200);
    assert_eq!(send(addr, "GET", "/stores", None).await.0, 404, "nothing outside the path");

    let (status, page) = send(addr, "GET", "/engine/ui/", None).await;
    assert!(status == 200 && page.starts_with("<!DOCTYPE html>"), "{status}: {page}");
    assert_eq!(send(addr, "GET", "/engine/ui/js/api.js", None).await.0, 200);
    assert_eq!(send(addr, "GET", "/engine/ui", None).await.0, 307, "leads to /engine/ui/");
    assert_eq!(send(addr, "GET", "/engine/ui/README.md", None).await.0, 404);
    assert_eq!(send(addr, "GET", "/health", None).await, (200, "mine".to_owned()));

    server.abort();
    store.shutdown().await.unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
