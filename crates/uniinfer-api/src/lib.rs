//! HTTP surface for the text service.

mod api_config;
mod audio;
mod auth;
mod backends;
mod cache;
mod chat;
mod config;
mod error;
mod extract;
mod gateway;
mod images;
mod loading;
mod manifest_api;
mod model_lifecycle;
mod models;
mod realtime;
pub mod routes;
mod sse;
mod state;

use std::io;

use axum::Router;
use tokio::net::TcpListener;

pub use api_config::ApiConfig;
pub use state::AppState;

/// Serve a prebuilt router on an existing listener.
pub async fn serve_listener(listener: TcpListener, app: Router) -> io::Result<()> {
    axum::serve(listener, app).await
}

/// Serve until Ctrl-C.
pub async fn serve(config: ApiConfig, addr: std::net::SocketAddr) -> io::Result<()> {
    let state = AppState::new(&config).map_err(|error| io::Error::other(error.to_string()))?;
    let app = routes::router(state);
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(%addr, "uniinfer api listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
}
