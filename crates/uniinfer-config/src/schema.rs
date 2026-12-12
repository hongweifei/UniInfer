use std::net::SocketAddr;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{ConfigError, Result};
use crate::format::ConfigFormat;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UniInferConfig {
    #[serde(default)]
    pub server: ServerConfig,
    /// Model-name routing applied before local model selection.
    #[serde(default)]
    pub gateway: GatewayConfig,
}

/// Ordered model-name routing table for the OpenAI-compatible gateway.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatewayConfig {
    #[serde(default)]
    pub routes: Vec<GatewayRoute>,
}

/// One routing rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatewayRoute {
    /// Exposed model name: exact, a trailing `*` prefix, or `*` as the catch-all.
    pub model: String,
    /// Absent keeps the request on local models.
    #[serde(default)]
    pub upstream: Option<UpstreamConfig>,
}

/// OpenAI-compatible upstream endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpstreamConfig {
    /// Base URL including the API prefix, e.g. `https://api.openai.com/v1`.
    pub base_url: String,
    /// Environment variable that holds the upstream key.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Literal key; prefer `api_key_env` for files kept in version control.
    #[serde(default)]
    pub api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    #[serde(default = "default_addr")]
    pub addr: SocketAddr,
    #[serde(default = "default_queue_timeout_ms")]
    pub queue_timeout_ms: u64,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    #[serde(default)]
    pub token: Option<String>,
    /// Maximum models kept loaded per category; `0` means unbounded.
    #[serde(default)]
    pub max_loaded_models: usize,
    /// Per-request generation timeout; `0` disables the deadline.
    #[serde(default)]
    pub request_timeout_ms: u64,
    /// Model load timeout; `0` disables the deadline.
    #[serde(default)]
    pub model_load_timeout_ms: u64,
    /// Route text models through `uniinfer-worker` child processes.
    #[serde(default)]
    pub isolate_models: bool,
    /// Memory held back from GPU scheduling, in MiB.
    #[serde(default)]
    pub vram_reserve_mb: u64,
    /// Memory held back from host scheduling, in MiB.
    #[serde(default)]
    pub host_reserve_mb: u64,
    /// Directory containing downloadable sidecar backend packages.
    /// Relative paths resolve against the config file directory.
    #[serde(default)]
    pub backend_dir: Option<std::path::PathBuf>,
}

fn default_addr() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 11435))
}

fn default_queue_timeout_ms() -> u64 {
    30_000
}

fn default_max_body_bytes() -> usize {
    32 * 1024 * 1024
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            addr: default_addr(),
            queue_timeout_ms: default_queue_timeout_ms(),
            max_body_bytes: default_max_body_bytes(),
            token: None,
            max_loaded_models: 0,
            request_timeout_ms: 0,
            model_load_timeout_ms: 0,
            isolate_models: false,
            vram_reserve_mb: 0,
            host_reserve_mb: 0,
            backend_dir: None,
        }
    }
}

impl GatewayConfig {
    /// Validate names, catch-all uniqueness and upstream endpoints.
    pub fn validate(&self) -> Result<()> {
        let mut names = std::collections::HashSet::new();
        let mut catch_all = false;
        for route in &self.routes {
            let model = route.model.trim();
            if model.is_empty() {
                return Err(ConfigError::Invalid(
                    "gateway route model must not be empty".into(),
                ));
            }
            if model.chars().any(char::is_whitespace) {
                return Err(ConfigError::Invalid(format!(
                    "gateway route model {model:?} must not contain whitespace"
                )));
            }
            if model == "*" {
                if catch_all {
                    return Err(ConfigError::Invalid(
                        "gateway may declare only one catch-all route".into(),
                    ));
                }
                catch_all = true;
            } else if !model.ends_with('*') && model.contains('*') {
                return Err(ConfigError::Invalid(format!(
                    "gateway route model {model:?} supports only a trailing wildcard"
                )));
            }
            if !names.insert(model.to_owned()) {
                return Err(ConfigError::Invalid(format!(
                    "duplicate gateway route model {model:?}"
                )));
            }
            if let Some(upstream) = &route.upstream {
                upstream.validate(model)?;
            }
        }
        Ok(())
    }
}

impl UpstreamConfig {
    fn validate(&self, model: &str) -> Result<()> {
        let base = self.base_url.trim();
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err(ConfigError::Invalid(format!(
                "gateway route {model:?} upstream.base_url must start with http:// or https://"
            )));
        }
        if self.api_key.is_some() && self.api_key_env.is_some() {
            return Err(ConfigError::Invalid(format!(
                "gateway route {model:?} must set either upstream.api_key or upstream.api_key_env"
            )));
        }
        if self.api_key_env.as_deref() == Some("") || self.api_key.as_deref() == Some("") {
            return Err(ConfigError::Invalid(format!(
                "gateway route {model:?} upstream key must not be empty"
            )));
        }
        Ok(())
    }

    /// Key for an upstream request, resolving the configured source.
    #[must_use]
    pub fn api_key(&self) -> Option<String> {
        if let Some(key) = &self.api_key {
            return Some(key.clone());
        }
        let name = self.api_key_env.as_deref()?;
        std::env::var(name).ok().filter(|value| !value.is_empty())
    }

    /// Where the key comes from, for diagnostics without exposing it.
    #[must_use]
    pub fn key_source(&self) -> &'static str {
        if self.api_key.is_some() {
            "literal"
        } else if self.api_key_env.is_some() {
            "environment"
        } else {
            "none"
        }
    }
}

impl UniInferConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        let config: Self = ConfigFormat::for_path(path).parse(&raw, path)?;
        config.validate()?;
        Ok(config)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let raw = ConfigFormat::for_path(path).serialize(self)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|source| ConfigError::Write {
                path: path.to_path_buf(),
                source,
            })?;
        }
        std::fs::write(path, raw).map_err(|source| ConfigError::Write {
            path: path.to_path_buf(),
            source,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if self.server.queue_timeout_ms == 0 {
            return Err(ConfigError::Invalid(
                "server.queue_timeout_ms must be positive".into(),
            ));
        }
        if self.server.max_body_bytes == 0 {
            return Err(ConfigError::Invalid(
                "server.max_body_bytes must be positive".into(),
            ));
        }
        if self.server.token.as_deref() == Some("") {
            return Err(ConfigError::Invalid(
                "server.token must not be empty; omit it to disable auth".into(),
            ));
        }
        if !self.server.addr.ip().is_loopback() && self.server.token.is_none() {
            return Err(ConfigError::Invalid(
                "server.token is required when server.addr is not loopback".into(),
            ));
        }
        self.gateway.validate()
    }

    pub fn validate_for_serve(&self) -> Result<()> {
        self.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_toml() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("uniinfer.toml");
        let config = UniInferConfig {
            server: ServerConfig {
                addr: "127.0.0.1:9090".parse().expect("addr"),
                ..ServerConfig::default()
            },
            ..UniInferConfig::default()
        };
        config.save(&path).expect("save");
        let loaded = UniInferConfig::load(&path).expect("load");
        assert_eq!(loaded.server.addr.port(), 9090);
    }

    #[test]
    fn non_loopback_serve_requires_token() {
        let config = UniInferConfig {
            server: ServerConfig {
                addr: "0.0.0.0:8080".parse().expect("addr"),
                ..ServerConfig::default()
            },
            ..UniInferConfig::default()
        };
        assert!(matches!(config.validate(), Err(ConfigError::Invalid(_))));
        let with_token = UniInferConfig {
            server: ServerConfig {
                addr: "0.0.0.0:8080".parse().expect("addr"),
                token: Some("secret".into()),
                ..ServerConfig::default()
            },
            ..UniInferConfig::default()
        };
        assert!(with_token.validate().is_ok());
    }
}
