use std::path::Path;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use uniinfer_api::{ApiConfig, AppState, routes};

fn app() -> Router {
    app_with_token(None)
}

fn app_with_token(token: Option<&str>) -> Router {
    let manifest =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx/manifest.toml");
    let mut config = ApiConfig::new(manifest);
    if let Some(token) = token {
        config = config.with_token(token);
    }
    let state = AppState::new(&config).expect("state");
    routes::router(state)
}

async fn body_json(response: axum::response::Response) -> Value {
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    serde_json::from_slice(&bytes).expect("json")
}

fn post(uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .expect("request")
}

#[tokio::test]
async fn health_and_models_are_available() {
    let response = app()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);

    let response = app()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    let body = body_json(response).await;
    assert_eq!(body["data"][0]["id"], "tiny-byte-onnx");
}

#[tokio::test]
async fn chat_completion_returns_generated_bytes() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "cde");
    assert_eq!(body["usage"]["completion_tokens"], 3);
}

#[tokio::test]
async fn chat_completion_auto_selects_capability() {
    let body = json!({
        "model": "auto",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["model"], "tiny-byte-onnx");
    assert_eq!(body["choices"][0]["message"]["content"], "cde");
}

#[tokio::test]
async fn auto_selection_picks_vision_model_for_image_input() {
    let text = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx/manifest.toml");
    let vision =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx/manifest-vision.toml");
    let state = AppState::new(&ApiConfig::new(text.clone()).with_manifests(vec![text, vision]))
        .expect("state");
    let app = routes::router(state);
    let body = json!({
        "model": "auto",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            {"type": "text", "text": "ab"}
        ]}],
        "max_tokens": 3
    })
    .to_string();
    let response = app
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["model"], "tiny-vision-onnx");
    assert_eq!(body["choices"][0]["message"]["content"], "cde");
}

#[tokio::test]
async fn chat_rejects_image_for_text_only_capability() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            {"type": "text", "text": "ab"}
        ]}],
        "max_tokens": 1
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = body_json(response).await;
    assert_eq!(body["code"], "unsupported_capability");
}

#[tokio::test]
async fn streaming_emits_deltas_and_done() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3,
        "stream": true
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("\"content\":\"c\""));
    assert!(text.contains("\"finish_reason\":\"length\""));
    assert!(text.contains("[DONE]"));
}

#[tokio::test]
async fn malformed_json_returns_error_envelope() {
    let response = app()
        .oneshot(post("/v1/chat/completions", "{\"model\":"))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = body_json(response).await;
    assert_eq!(body["code"], "invalid_json");
}

#[tokio::test]
async fn unknown_model_is_rejected() {
    let body = json!({
        "model": "missing",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = body_json(response).await;
    assert_eq!(body["code"], "model_not_found");
}

#[tokio::test]
async fn context_overflow_is_rejected() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "x".repeat(64)}],
        "max_tokens": 3
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = body_json(response).await;
    assert_eq!(body["code"], "context_overflow");
}

#[tokio::test]
async fn token_is_required_when_configured() {
    let request = Request::builder()
        .uri("/v1/models")
        .body(Body::empty())
        .expect("request");
    let response = app_with_token(Some("secret"))
        .oneshot(request)
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let request = Request::builder()
        .uri("/v1/models")
        .header("authorization", "Bearer secret")
        .body(Body::empty())
        .expect("request");
    let response = app_with_token(Some("secret"))
        .oneshot(request)
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn lists_and_routes_multiple_models() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx");
    let config = ApiConfig::new(fixture.join("manifest.toml")).with_manifests(vec![
        fixture.join("manifest.toml"),
        fixture.join("manifest-2.toml"),
    ]);
    let state = AppState::new(&config).expect("state");
    let app = routes::router(state);

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    let body = body_json(response).await;
    assert_eq!(body["data"].as_array().expect("array").len(), 2);

    let request = json!({
        "model": "tiny-byte-onnx-2",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3
    })
    .to_string();
    let response = app
        .oneshot(post("/v1/chat/completions", &request))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "cde");
}

#[tokio::test]
async fn devices_endpoint_reports_runtime_plan() {
    let response = app()
        .oneshot(
            Request::builder()
                .uri("/v1/devices")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert!(!body["devices"].as_array().expect("devices").is_empty());
    assert_eq!(body["models"][0]["fallback_reason"], "engine_no_npu");
}

#[tokio::test]
async fn stop_string_truncates_completion() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3,
        "stop": "d"
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "c");
}

#[tokio::test]
async fn stop_array_truncates_streaming() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3,
        "stream": true,
        "stop": ["e", "zzz"]
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("\"content\":\"c\""));
    assert!(text.contains("\"content\":\"d\""));
    assert!(!text.contains("\"content\":\"e\""));
    assert!(text.contains("[DONE]"));
}

#[tokio::test]
async fn audio_endpoint_reports_missing_model() {
    let boundary = "uniinfer-test-boundary";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.wav\"\r\n\r\nabc\r\n--{boundary}--\r\n"
    );
    let request = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions")
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .expect("request");
    let response = app().oneshot(request).await.expect("response");
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = body_json(response).await;
    assert_eq!(body["code"], "no_capability_match");
}

#[tokio::test]
async fn config_endpoint_round_trips_and_saves() {
    use std::sync::Arc;
    use uniinfer_config::{ConfigHandle, ServerConfig, UniInferConfig};

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("uniinfer.toml");
    let config = UniInferConfig {
        server: ServerConfig::default(),
        ..UniInferConfig::default()
    };
    let handle = Arc::new(ConfigHandle::new(config, Some(path.clone())));

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx");
    let mut api = ApiConfig::new(fixture.join("manifest.toml"));
    api = api.with_config(handle);
    let app = routes::router(AppState::new(&api).expect("state"));

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/config")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert!(body["config"].get("models").is_none());

    let next = json!({
        "server": {"addr": "127.0.0.1:9091"}
    });
    let request = Request::builder()
        .method("PUT")
        .uri("/v1/config")
        .header("content-type", "application/json")
        .body(Body::from(next.to_string()))
        .expect("request");
    let response = app.oneshot(request).await.expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["saved"], true);
    assert!(path.exists());
    let saved = UniInferConfig::load(&path).expect("saved config");
    assert_eq!(saved.server.addr.port(), 9091);
}

#[tokio::test]
async fn model_inspect_and_import_endpoints_work() {
    use std::sync::Arc;
    use uniinfer_config::{ConfigHandle, UniInferConfig};

    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("model");
    std::fs::create_dir(&model_dir).expect("model dir");
    std::fs::write(model_dir.join("model.onnx"), b"onnx").expect("model");
    std::fs::write(
        model_dir.join("config.json"),
        r#"{"architectures":["Qwen3ForCausalLM"],"vocab_size":16,"max_position_embeddings":64}"#,
    )
    .expect("config");
    std::fs::write(model_dir.join("tokenizer.json"), b"{}").expect("tokenizer");

    let config_path = dir.path().join("uniinfer.toml");
    let handle = Arc::new(ConfigHandle::new(
        UniInferConfig::default(),
        Some(config_path.clone()),
    ));
    std::fs::write(&config_path, "[server]\n").expect("config file");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx");
    let api = ApiConfig::new(fixture.join("manifest.toml"))
        .with_config(handle)
        .with_model_roots(vec![dir.path().to_path_buf()]);
    let app = routes::router(AppState::new(&api).expect("state"));

    let body = json!({"path": model_dir.clone(), "id": "imported"}).to_string();
    let response = app
        .clone()
        .oneshot(post("/v1/models/inspect", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["manifest"]["id"], "imported");
    assert_eq!(body["manifest"]["format"], "onnx");
    assert_eq!(body["route"]["supported"], true);

    let response = app
        .clone()
        .oneshot(post(
            "/v1/models/import",
            &json!({"path": model_dir, "id": "imported"}).to_string(),
        ))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    assert!(model_dir.join("manifest.toml").is_file());
    let _ = UniInferConfig::load(&config_path).expect("saved config");
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    let body = body_json(response).await;
    assert!(
        body["data"]
            .as_array()
            .expect("models")
            .iter()
            .any(|model| model["id"] == "imported")
    );
}

#[tokio::test]
async fn planned_generation_endpoints_return_not_implemented() {
    for (method, uri) in [
        ("POST", "/v1/audio/speech"),
        ("POST", "/v1/images/edits"),
        ("POST", "/v1/videos/generations"),
        ("GET", "/v1/videos/generations/job"),
    ] {
        let response = app()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED, "{uri}");
        let body = body_json(response).await;
        assert_eq!(body["code"], "not_implemented", "{uri}");
    }
}

#[tokio::test]
async fn cors_only_allows_local_and_tauri_origins() {
    let request = |origin: &str| {
        Request::builder()
            .method("OPTIONS")
            .uri("/v1/models")
            .header("origin", origin)
            .header("access-control-request-method", "GET")
            .body(Body::empty())
            .expect("request")
    };
    let allowed = app()
        .oneshot(request("http://localhost:5173"))
        .await
        .expect("response");
    assert_eq!(allowed.status(), StatusCode::OK);
    assert!(
        allowed
            .headers()
            .contains_key("access-control-allow-origin")
    );

    let denied = app()
        .oneshot(request("https://evil.example"))
        .await
        .expect("response");
    assert!(!denied.headers().contains_key("access-control-allow-origin"));
}

#[tokio::test]
async fn config_get_redacts_token_and_put_preserves_it() {
    use std::sync::Arc;
    use uniinfer_config::{ConfigHandle, ServerConfig, UniInferConfig};

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("uniinfer.toml");
    let durable = UniInferConfig {
        server: ServerConfig {
            token: Some("secret".into()),
            ..ServerConfig::default()
        },
        ..UniInferConfig::default()
    };
    durable.save(&path).expect("save");
    let handle = Arc::new(ConfigHandle::load(path.clone()).expect("load"));
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx");
    let api = ApiConfig::new(fixture.join("manifest.toml"))
        .with_config(handle)
        .with_model_roots(vec![dir.path().to_path_buf()]);
    let app = routes::router(AppState::new(&api).expect("state"));

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/config")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    let body = body_json(response).await;
    assert_eq!(body["token_configured"], true);
    assert_eq!(body["config"]["server"]["token"], "<redacted>");

    let mut next = body["config"].clone();
    next["server"]["addr"] = json!("127.0.0.1:9092");
    next["server"]["token"] = json!("<redacted>");
    let request = Request::builder()
        .method("PUT")
        .uri("/v1/config")
        .header("content-type", "application/json")
        .body(Body::from(next.to_string()))
        .expect("request");
    let response = app.oneshot(request).await.expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let saved = UniInferConfig::load(&path).expect("saved");
    assert_eq!(saved.server.token.as_deref(), Some("secret"));
}

#[tokio::test]
async fn model_inspect_rejects_paths_outside_config_root() {
    use std::sync::Arc;
    use uniinfer_config::ConfigHandle;

    let root = tempfile::tempdir().expect("root");
    let outside = tempfile::tempdir().expect("outside");
    std::fs::write(outside.path().join("model.onnx"), b"onnx").expect("model");
    let config_path = root.path().join("uniinfer.toml");
    std::fs::write(&config_path, "[server]\n").expect("config");
    let handle = Arc::new(ConfigHandle::load(config_path).expect("load"));
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx");
    let api = ApiConfig::new(fixture.join("manifest.toml")).with_config(handle);
    let app = routes::router(AppState::new(&api).expect("state"));

    let body = json!({"path": outside.path()}).to_string();
    let response = app
        .oneshot(post("/v1/models/inspect", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let body = body_json(response).await;
    assert_eq!(body["code"], "path_not_allowed");
}

#[tokio::test]
async fn sampling_parameters_are_validated() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 1,
        "temperature": 3.0
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = body_json(response).await;
    assert_eq!(body["code"], "invalid_sampling");

    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 1,
        "temperature": 1.0,
        "top_p": 0.9,
        "top_k": 4,
        "seed": 7
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn streaming_usage_is_emitted_when_requested() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3,
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("\"usage\""));
    assert!(text.contains("\"completion_tokens\":3"));
}

#[tokio::test]
async fn metrics_record_requests_ttft_and_tokens() {
    let app = app();
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3
    })
    .to_string();
    let response = app
        .clone()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("chat");
    assert_eq!(response.status(), StatusCode::OK);

    let response = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("metrics");
    let body = body_json(response).await;
    assert_eq!(body["requests"]["requests"], 1);
    assert_eq!(body["requests"]["completion_tokens"], 3);
    assert_eq!(body["requests"]["ttft_samples"], 1);
    assert_eq!(
        body["requests"]["models"]["tiny-byte-onnx"]["completion_tokens"],
        3
    );
}

#[tokio::test]
async fn model_manifest_can_be_read_and_replaced() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx");
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy(
        fixture.join("manifest.toml"),
        dir.path().join("manifest.toml"),
    )
    .expect("manifest");
    std::fs::copy(fixture.join("model.onnx"), dir.path().join("model.onnx")).expect("model");
    let config = ApiConfig::new(dir.path().join("manifest.toml"));
    let app = routes::router(AppState::new(&config).expect("state"));

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/tiny-byte-onnx/manifest")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["manifest"]["id"], "tiny-byte-onnx");

    let mut manifest = body["manifest"].clone();
    manifest["context_len"] = json!(32);
    let request = Request::builder()
        .method("PUT")
        .uri("/v1/models/tiny-byte-onnx/manifest")
        .header("content-type", "application/json")
        .body(Body::from(manifest.to_string()))
        .expect("request");
    let response = app.oneshot(request).await.expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let saved = uniinfer_core::ModelManifest::load(&dir.path().join("manifest.toml"))
        .expect("saved manifest");
    assert_eq!(saved.context_len, 32);
}

#[tokio::test]
async fn models_are_lazy_loaded_on_first_request() {
    let app = app();
    let body = body_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("models"),
    )
    .await;
    assert_eq!(body["data"][0]["loaded"], false);

    let request = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 1
    })
    .to_string();
    let response = app
        .clone()
        .oneshot(post("/v1/chat/completions", &request))
        .await
        .expect("chat");
    assert_eq!(response.status(), StatusCode::OK);

    let body = body_json(
        app.oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("models"),
    )
    .await;
    assert_eq!(body["data"][0]["loaded"], true);
}

#[tokio::test]
async fn max_loaded_models_evicts_lru() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx");
    let mut config = ApiConfig::new(fixture.join("manifest.toml")).with_manifests(vec![
        fixture.join("manifest.toml"),
        fixture.join("manifest-2.toml"),
    ]);
    config.max_loaded_models = 1;
    let app = routes::router(AppState::new(&config).expect("state"));

    for model in ["tiny-byte-onnx", "tiny-byte-onnx-2"] {
        let body = json!({
            "model": model,
            "messages": [{"role": "user", "content": "ab"}],
            "max_tokens": 1
        })
        .to_string();
        let response = app
            .clone()
            .oneshot(post("/v1/chat/completions", &body))
            .await
            .expect("chat");
        assert_eq!(response.status(), StatusCode::OK);
    }

    let body = body_json(
        app.oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("models"),
    )
    .await;
    let loaded = body["data"]
        .as_array()
        .expect("models")
        .iter()
        .filter(|entry| entry["loaded"] == true)
        .map(|entry| entry["id"].as_str().unwrap_or_default())
        .collect::<Vec<_>>();
    assert_eq!(loaded, vec!["tiny-byte-onnx-2"]);
}

#[tokio::test]
async fn model_lifecycle_can_preload_and_unload() {
    let app = app();
    let request = |uri: &str| {
        Request::builder()
            .method("POST")
            .uri(uri)
            .body(Body::empty())
            .expect("request")
    };

    let response = app
        .clone()
        .oneshot(request("/v1/models/tiny-byte-onnx/load"))
        .await
        .expect("load");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["loaded"], true);

    let body = body_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("models"),
    )
    .await;
    assert_eq!(body["data"][0]["loaded"], true);

    let response = app
        .oneshot(request("/v1/models/tiny-byte-onnx/unload"))
        .await
        .expect("unload");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["unloaded"], true);
}

#[tokio::test]
async fn request_timeout_returns_gateway_timeout() {
    let manifest =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx/manifest.toml");
    let mut config = ApiConfig::new(manifest);
    config.request_timeout = std::time::Duration::from_millis(1);
    let app = routes::router(AppState::new(&config).expect("state"));
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 3
    })
    .to_string();
    let response = app
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    let body = body_json(response).await;
    assert_eq!(body["code"], "timeout");
}

// Paused time makes the 1ms budget expire while the real load is still running.
// Without it the assertion races the loader: the tiny fixture can load in under
// a millisecond on fast machines, which correctly returns 200.
#[tokio::test(start_paused = true)]
async fn model_load_timeout_returns_gateway_timeout() {
    let manifest =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx/manifest.toml");
    let mut config = ApiConfig::new(manifest);
    config.model_load_timeout = std::time::Duration::from_millis(1);
    let app = routes::router(AppState::new(&config).expect("state"));
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 1
    })
    .to_string();
    let response = app
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    let body = body_json(response).await;
    assert_eq!(body["code"], "timeout");
}

#[tokio::test]
async fn tools_and_text_content_parts_are_accepted() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{
            "role": "user",
            "content": [{"type": "text", "text": "ab"}]
        }],
        "tools": [{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }],
        "tool_choice": "auto",
        "max_tokens": 1
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "c");
}

#[tokio::test]
async fn tool_choice_none_keeps_plain_text_response() {
    let body = json!({
        "model": "tiny-byte-onnx",
        "messages": [{"role": "user", "content": "ab"}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "tool_choice": "none",
        "max_tokens": 1
    })
    .to_string();
    let response = app()
        .oneshot(post("/v1/chat/completions", &body))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["choices"][0]["message"]["content"], "c");
    assert!(body["choices"][0]["message"].get("tool_calls").is_none());
}

#[tokio::test]
async fn model_lifecycle_can_preload_image_model() {
    let manifest =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx/manifest-image.toml");
    let app = routes::router(AppState::new(&ApiConfig::new(manifest)).expect("state"));
    let request = |uri: &str| {
        Request::builder()
            .method("POST")
            .uri(uri)
            .body(Body::empty())
            .expect("request")
    };

    let response = app
        .clone()
        .oneshot(request("/v1/models/tiny-image-onnx/load"))
        .await
        .expect("load");
    assert_eq!(response.status(), StatusCode::OK);

    let body = body_json(
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("models"),
    )
    .await;
    assert_eq!(body["data"][0]["loaded"], true);

    let response = app
        .oneshot(request("/v1/models/tiny-image-onnx/unload"))
        .await
        .expect("unload");
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["unloaded"], true);
}

#[tokio::test]
async fn image_generation_stream_emits_step_previews() {
    let manifest =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-diffusion/manifest.toml");
    let app = routes::router(AppState::new(&ApiConfig::new(manifest)).expect("state"));
    let body = json!({
        "model": "tiny-diffusion-onnx",
        "prompt": "red cube",
        "size": "64x64",
        "steps": 1,
        "stream": true
    })
    .to_string();
    let response = app
        .oneshot(post("/v1/images/generations", &body))
        .await
        .expect("image stream");
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("event: preview"), "{text}");
    assert!(text.contains("\"type\":\"preview\""), "{text}");
    assert!(text.contains("event: done"), "{text}");
}
