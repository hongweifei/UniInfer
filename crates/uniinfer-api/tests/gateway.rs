use std::net::SocketAddr;
use std::path::PathBuf;

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::routing::post;
use http_body_util::BodyExt;
use serde_json::json;
use tower::ServiceExt;
use uniinfer_api::{ApiConfig, AppState, routes};
use uniinfer_config::{GatewayConfig, GatewayRoute, UpstreamConfig};

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/tiny-onnx/manifest.toml")
}

async fn upstream() -> SocketAddr {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<serde_json::Value>| async move {
            Json(json!({
                "id": "chatcmpl-upstream",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "from upstream" },
                    "finish_reason": "stop"
                }]
            }))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    addr
}

fn config(addr: SocketAddr) -> ApiConfig {
    let mut config = ApiConfig::new(manifest());
    config.gateway = GatewayConfig {
        routes: vec![
            GatewayRoute {
                model: "gpt-*".into(),
                upstream: Some(UpstreamConfig {
                    base_url: format!("http://{addr}/v1"),
                    api_key_env: None,
                    api_key: Some("test-key".into()),
                }),
            },
            GatewayRoute {
                model: "gateway/local".into(),
                upstream: None,
            },
        ],
    };
    config
}

async fn post_json(app: Router, path: &str, body: serde_json::Value) -> (StatusCode, String) {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request");
    let response = app.oneshot(request).await.expect("response");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    (status, String::from_utf8(bytes.to_vec()).expect("utf8"))
}

#[tokio::test]
async fn matching_route_forwards_to_upstream() {
    let addr = upstream().await;
    let app = routes::router(AppState::new(&config(addr)).expect("state"));
    let (status, body) = post_json(
        app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains("from upstream"), "{body}");
    assert!(body.contains("gpt-4o-mini"), "{body}");
}

#[tokio::test]
async fn unmatched_model_stays_local() {
    let addr = upstream().await;
    let app = routes::router(AppState::new(&config(addr)).expect("state"));
    let (status, body) = post_json(
        app,
        "/v1/chat/completions",
        json!({
            "model": "not-a-gateway-model",
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert!(body.contains("model_not_found"), "{body}");
}

#[tokio::test]
async fn models_list_includes_exact_gateway_names() {
    let addr = upstream().await;
    let app = routes::router(AppState::new(&config(addr)).expect("state"));
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let body = String::from_utf8(bytes.to_vec()).expect("utf8");
    assert!(body.contains("\"gateway/local\""), "{body}");
    assert!(!body.contains("\"gpt-*\""), "{body}");
}

#[tokio::test]
async fn saving_routes_takes_effect_without_restart() {
    use std::sync::Arc;

    use uniinfer_config::{ConfigHandle, UniInferConfig};

    let addr = upstream().await;
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("uniinfer.toml");
    let handle = Arc::new(ConfigHandle::new(
        UniInferConfig::default(),
        Some(path.clone()),
    ));
    let config = ApiConfig::new(manifest()).with_config(handle);
    let app = routes::router(AppState::new(&config).expect("state"));

    let body = json!({
        "routes": [{
            "model": "gpt-*",
            "upstream": {
                "base_url": format!("http://{addr}/v1"),
                "api_key": "test-key"
            }
        }]
    });
    let request = Request::builder()
        .method("PUT")
        .uri("/v1/gateway/routes")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request");
    let response = app.clone().oneshot(request).await.expect("response");
    assert_eq!(response.status(), StatusCode::OK);

    let (status, body) = post_json(
        app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains("from upstream"), "{body}");

    let saved = std::fs::read_to_string(&path).expect("saved config");
    assert!(saved.contains("gpt-*"), "{saved}");
    assert!(saved.contains("gateway"), "{saved}");
}
