mod api_server;
mod backend_store;
mod model_store;

use serde::Serialize;
use tauri::Manager;
use tauri_plugin_dialog::DialogExt;
use uniinfer_core::Platform;

#[derive(Clone, Serialize)]
struct AppStatus {
    info: Option<api_server::ApiInfo>,
    error: Option<String>,
    manifest: String,
    /// `desktop` or `mobile`, matching [`uniinfer_core::Platform`].
    platform: &'static str,
    /// Whether this platform runs downloaded sidecar inference servers.
    sidecars: bool,
}

struct AppRuntime {
    status: AppStatus,
    _runtime: Option<std::sync::Arc<tokio::runtime::Runtime>>,
}

#[derive(Clone, Copy)]
enum Picker {
    /// Directory holding a model and its manifest.
    ModelFolder,
    /// `manifest.toml` inside a model directory, used where folders are not selectable.
    ModelManifest,
    /// Downloaded backend archive.
    #[cfg(desktop)]
    BackendArchive,
}

const MODEL_PICKER: Picker = if Platform::HOST.runs_sidecars() {
    Picker::ModelFolder
} else {
    Picker::ModelManifest
};

#[tauri::command]
fn api_info(state: tauri::State<'_, AppRuntime>) -> AppStatus {
    state.status.clone()
}

#[tauri::command]
fn restart_app(app: tauri::AppHandle) {
    #[cfg(desktop)]
    app.restart();
    #[cfg(mobile)]
    let _ = app;
}

#[cfg(desktop)]
#[tauri::command]
fn window_start_dragging(window: tauri::WebviewWindow) {
    let _ = window.start_dragging();
}

#[cfg(desktop)]
#[tauri::command]
fn window_minimize(window: tauri::WebviewWindow) {
    let _ = window.minimize();
}

#[cfg(desktop)]
#[tauri::command]
fn window_toggle_maximize(window: tauri::WebviewWindow) {
    if window.is_maximized().unwrap_or(false) {
        let _ = window.unmaximize();
    } else {
        let _ = window.maximize();
    }
}

#[cfg(desktop)]
#[tauri::command]
fn window_close(window: tauri::WebviewWindow) {
    let _ = window.close();
}

#[cfg(desktop)]
#[tauri::command]
fn set_window_theme(window: tauri::WebviewWindow, theme: String) {
    let theme = match theme.as_str() {
        "light" => Some(tauri::Theme::Light),
        "dark" => Some(tauri::Theme::Dark),
        _ => None,
    };
    let _ = window.set_theme(theme);
}

#[tauri::command]
async fn pick_model_folder(app: tauri::AppHandle) -> Option<String> {
    pick(app, MODEL_PICKER).await
}

#[cfg(desktop)]
#[tauri::command]
async fn pick_backend_archive(app: tauri::AppHandle) -> Option<String> {
    pick(app, Picker::BackendArchive).await
}

/// Show the platform file dialog and return the chosen path as a string.
///
/// The non-blocking picker works on every platform; the blocking variants are
/// desktop-only.
async fn pick(app: tauri::AppHandle, kind: Picker) -> Option<String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let dialog = app.dialog().file();
    match kind {
        Picker::ModelFolder => {
            #[cfg(desktop)]
            dialog.pick_folder(move |path| {
                let _ = tx.send(path);
            });
            #[cfg(mobile)]
            return None;
        }
        Picker::ModelManifest => {
            dialog
                .add_filter("模型清单", &["toml"])
                .pick_file(move |path| {
                    let _ = tx.send(path);
                });
        }
        #[cfg(desktop)]
        Picker::BackendArchive => {
            dialog
                .add_filter("后端包", &["zip"])
                .pick_file(move |path| {
                    let _ = tx.send(path);
                });
        }
    }
    let path = rx.await.ok().flatten()?.into_path().ok()?;
    let path = match kind {
        Picker::ModelManifest => path.parent()?.to_path_buf(),
        Picker::ModelFolder => path,
        #[cfg(desktop)]
        Picker::BackendArchive => path,
    };
    Some(path.display().to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default().plugin(tauri_plugin_dialog::init());
    #[cfg(desktop)]
    let builder = builder.invoke_handler(tauri::generate_handler![
        api_info,
        restart_app,
        window_start_dragging,
        window_minimize,
        window_toggle_maximize,
        window_close,
        set_window_theme,
        pick_model_folder,
        pick_backend_archive,
        model_store::search_models,
        model_store::plan_model,
        model_store::download::start_download,
        model_store::download::start_backend_download,
        model_store::download::list_downloads,
        model_store::download::pause_download,
        model_store::download::resume_download,
        model_store::download::cancel_download,
        model_store::download::remove_download,
        model_store::download::clear_downloads,
        model_store::delete_model,
        backend_store::fetch_backend_catalog,
        backend_store::import_backend_archive
    ]);
    #[cfg(mobile)]
    let builder = builder.invoke_handler(tauri::generate_handler![
        api_info,
        restart_app,
        pick_model_folder,
        model_store::search_models,
        model_store::plan_model,
        model_store::download::start_download,
        model_store::download::start_backend_download,
        model_store::download::list_downloads,
        model_store::download::pause_download,
        model_store::download::resume_download,
        model_store::download::cancel_download,
        model_store::download::remove_download,
        model_store::download::clear_downloads,
        model_store::delete_model,
        backend_store::fetch_backend_catalog,
        backend_store::import_backend_archive
    ]);
    builder
        .setup(|app| {
            let data_dir = app.path().app_data_dir()?;
            std::fs::create_dir_all(&data_dir)?;
            let startup = api_server::start(data_dir);
            app.manage(model_store::DownloadManager::new());
            app.manage(AppRuntime {
                status: AppStatus {
                    info: startup.info,
                    error: startup.error,
                    manifest: api_server::manifest_display(),
                    platform: match Platform::HOST {
                        Platform::Desktop => "desktop",
                        Platform::Mobile => "mobile",
                    },
                    sidecars: Platform::HOST.runs_sidecars(),
                },
                _runtime: startup.runtime,
            });
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("failed to run UniInfer");
}
