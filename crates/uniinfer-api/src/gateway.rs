//! Model-name routing for the OpenAI-compatible gateway.
//!
//! Every inbound request resolves its `model` field against the configured
//! route table. A route either keeps the request on local models or forwards it
//! to an OpenAI-compatible upstream. The table can be replaced at runtime, so a
//! saved configuration takes effect without a restart.

use std::collections::HashMap;
use std::sync::RwLock;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::HeaderMap;
use axum::response::Response;
use uniinfer_config::{GatewayConfig, GatewayRoute, UpstreamConfig};

use crate::error::ApiError;

struct Compiled {
    exact: HashMap<String, Option<UpstreamConfig>>,
    /// Longest prefix first so `gpt-4*` wins over `gpt-*`.
    prefixes: Vec<(String, Option<UpstreamConfig>)>,
    any: Option<Option<UpstreamConfig>>,
    routes: Vec<GatewayRoute>,
}

impl Compiled {
    fn new(config: &GatewayConfig) -> Self {
        let mut exact = HashMap::new();
        let mut prefixes = Vec::new();
        let mut any = None;
        for route in &config.routes {
            match route.model.as_str() {
                "*" => any = Some(route.upstream.clone()),
                model if model.ends_with('*') => {
                    let prefix = &model[..model.len() - 1];
                    prefixes.push((prefix.to_owned(), route.upstream.clone()));
                }
                model => {
                    exact.insert(model.to_owned(), route.upstream.clone());
                }
            }
        }
        prefixes.sort_by_key(|(prefix, _)| std::cmp::Reverse(prefix.len()));
        Self {
            exact,
            prefixes,
            any,
            routes: config.routes.clone(),
        }
    }
}

/// Compiled route table with a shared HTTP client.
pub(crate) struct Gateway {
    compiled: RwLock<Compiled>,
    client: reqwest::Client,
}

impl Gateway {
    pub(crate) fn new(config: &GatewayConfig) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("gateway HTTP client");
        Self {
            compiled: RwLock::new(Compiled::new(config)),
            client,
        }
    }

    /// Publish a new route table.
    pub(crate) fn replace(&self, config: &GatewayConfig) {
        let compiled = Compiled::new(config);
        *self.compiled.write().expect("gateway routes") = compiled;
    }

    /// Resolve a model name to an upstream. Unmatched names and local routes
    /// both return `None`, which keeps the request on local models.
    pub(crate) fn resolve(&self, model: &str) -> Option<UpstreamConfig> {
        let compiled = self.compiled.read().expect("gateway routes");
        if let Some(route) = compiled.exact.get(model) {
            return route.clone();
        }
        for (prefix, route) in &compiled.prefixes {
            if model.starts_with(prefix.as_str()) {
                return route.clone();
            }
        }
        compiled.any.as_ref().and_then(Clone::clone)
    }

    /// Declared routes, in configuration order.
    pub(crate) fn routes(&self) -> Vec<GatewayRoute> {
        self.compiled.read().expect("gateway routes").routes.clone()
    }

    /// Exact model names usable as a request `model` value.
    pub(crate) fn model_names(&self) -> Vec<String> {
        self.compiled
            .read()
            .expect("gateway routes")
            .routes
            .iter()
            .map(|route| route.model.clone())
            .filter(|model| !model.contains('*'))
            .collect()
    }

    pub(crate) fn upstream_count(&self) -> usize {
        self.compiled
            .read()
            .expect("gateway routes")
            .routes
            .iter()
            .filter(|route| route.upstream.is_some())
            .count()
    }

    /// Forward one request to an upstream and stream the response back.
    pub(crate) async fn forward(
        &self,
        upstream: &UpstreamConfig,
        path: &str,
        query: Option<&str>,
        headers: &HeaderMap,
        body: Bytes,
    ) -> Result<Response, ApiError> {
        let base = upstream.base_url.trim_end_matches('/');
        let mut url = format!("{base}/{path}");
        if let Some(query) = query
            && !query.is_empty()
        {
            url.push('?');
            url.push_str(query);
        }
        let key = upstream.api_key();
        if key.is_none() && upstream.key_source() != "none" {
            return Err(ApiError::upstream_key_missing(format!(
                "upstream key for {base} is not available"
            )));
        }
        let mut request = self.client.post(&url).body(body);
        for name in ["content-type", "accept"] {
            if let Some(value) = headers.get(name) {
                request = request.header(name, value);
            }
        }
        if let Some(key) = key {
            request = request.bearer_auth(key);
        }
        let response = request.send().await.map_err(|error| {
            if error.is_timeout() {
                ApiError::gateway_timeout(format!("upstream {base} timed out"))
            } else {
                ApiError::bad_gateway(format!("upstream {base} failed: {error}"))
            }
        })?;
        let status = response.status();
        let mut builder = Response::builder().status(status);
        for name in ["content-type", "cache-control", "x-request-id"] {
            if let Some(value) = response.headers().get(name) {
                builder = builder.header(name, value);
            }
        }
        let stream = response.bytes_stream();
        builder
            .body(Body::from_stream(stream))
            .map_err(|error| ApiError::internal(error.to_string()))
    }
}

/// Read the `model` field without committing to a request schema.
pub(crate) fn request_model(body: &Bytes) -> Option<String> {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()?
        .get("model")?
        .as_str()
        .map(str::to_owned)
}

/// Strip the API prefix from a request path for upstream forwarding.
pub(crate) fn upstream_path(path: &str) -> &str {
    path.strip_prefix("/v1/").unwrap_or(path)
}

/// Forward a request when its model resolves to an upstream.
///
/// `Ok(None)` means the caller continues with local model selection.
pub(crate) async fn dispatch(
    state: &crate::state::AppState,
    uri: &axum::http::Uri,
    headers: &HeaderMap,
    body: &Bytes,
) -> Result<Option<Response>, ApiError> {
    let Some(model) = request_model(body) else {
        return Ok(None);
    };
    let Some(upstream) = state.gateway.resolve(&model) else {
        return Ok(None);
    };
    state
        .gateway
        .forward(
            &upstream,
            upstream_path(uri.path()),
            uri.query(),
            headers,
            body.clone(),
        )
        .await
        .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upstream(base_url: &str) -> UpstreamConfig {
        UpstreamConfig {
            base_url: base_url.into(),
            api_key_env: None,
            api_key: None,
        }
    }

    fn gateway(routes: Vec<GatewayRoute>) -> Gateway {
        Gateway::new(&GatewayConfig { routes })
    }

    #[test]
    fn exact_route_beats_prefix_and_catch_all() {
        let gateway = gateway(vec![
            GatewayRoute {
                model: "*".into(),
                upstream: Some(upstream("https://catch.example/v1")),
            },
            GatewayRoute {
                model: "gpt-*".into(),
                upstream: Some(upstream("https://prefix.example/v1")),
            },
            GatewayRoute {
                model: "gpt-4o".into(),
                upstream: None,
            },
        ]);
        assert!(gateway.resolve("gpt-4o").is_none());
        assert_eq!(
            gateway.resolve("gpt-4o-mini").map(|route| route.base_url),
            Some("https://prefix.example/v1".into())
        );
        assert_eq!(
            gateway.resolve("claude-3").map(|route| route.base_url),
            Some("https://catch.example/v1".into())
        );
    }

    #[test]
    fn longest_prefix_wins() {
        let gateway = gateway(vec![
            GatewayRoute {
                model: "gpt-*".into(),
                upstream: Some(upstream("https://broad.example/v1")),
            },
            GatewayRoute {
                model: "gpt-4*".into(),
                upstream: Some(upstream("https://narrow.example/v1")),
            },
        ]);
        assert_eq!(
            gateway.resolve("gpt-4-turbo").map(|route| route.base_url),
            Some("https://narrow.example/v1".into())
        );
    }

    #[test]
    fn unmatched_names_stay_local() {
        let gateway = gateway(vec![GatewayRoute {
            model: "gpt-*".into(),
            upstream: Some(upstream("https://prefix.example/v1")),
        }]);
        assert!(gateway.resolve("qwen3").is_none());
        assert!(gateway.model_names().is_empty());
    }

    #[test]
    fn replace_publishes_new_routes() {
        let gateway = gateway(vec![GatewayRoute {
            model: "old".into(),
            upstream: None,
        }]);
        assert_eq!(gateway.routes().len(), 1);
        gateway.replace(&GatewayConfig {
            routes: vec![GatewayRoute {
                model: "new".into(),
                upstream: Some(upstream("https://new.example/v1")),
            }],
        });
        assert_eq!(gateway.routes()[0].model, "new");
        assert_eq!(
            gateway.resolve("new").map(|route| route.base_url),
            Some("https://new.example/v1".into())
        );
        assert!(gateway.resolve("old").is_none());
    }
}
