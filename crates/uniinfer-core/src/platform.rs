//! Host platform and the capabilities that follow from it.
//!
//! Every layer derives its platform decisions from these two enums so that
//! compilation, engine registration, device probing and the HTTP surface agree
//! on one description of the host.

use serde::{Deserialize, Serialize};

use crate::manifest::Runtime;

/// Operating system the runtime was compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetOs {
    Windows,
    Macos,
    Linux,
    Android,
    Ios,
    Other,
}

/// Platform class that decides which engines and transports exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    Desktop,
    Mobile,
}

impl TargetOs {
    /// Operating system of the current build.
    pub const HOST: Self = if cfg!(target_os = "windows") {
        Self::Windows
    } else if cfg!(target_os = "macos") {
        Self::Macos
    } else if cfg!(target_os = "android") {
        Self::Android
    } else if cfg!(target_os = "ios") {
        Self::Ios
    } else if cfg!(target_os = "linux") {
        Self::Linux
    } else {
        Self::Other
    };

    /// Platform class of this operating system.
    #[must_use]
    pub const fn platform(self) -> Platform {
        match self {
            Self::Android | Self::Ios => Platform::Mobile,
            Self::Windows | Self::Macos | Self::Linux | Self::Other => Platform::Desktop,
        }
    }

    /// Stable lowercase name used in JSON responses and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::Macos => "macos",
            Self::Linux => "linux",
            Self::Android => "android",
            Self::Ios => "ios",
            Self::Other => "other",
        }
    }
}

impl Platform {
    /// Platform class of the current build.
    pub const HOST: Self = TargetOs::HOST.platform();

    /// Whether the platform runs inference servers as external processes.
    ///
    /// Mobile sandboxes forbid spawning inference servers, so every sidecar
    /// transport and the worker isolation mode exist on desktop only.
    #[must_use]
    pub const fn runs_sidecars(self) -> bool {
        matches!(self, Self::Desktop)
    }

    /// Whether the platform enumerates physical GPUs from the operating system.
    ///
    /// Mobile GPUs are reported by the inference execution provider as unified
    /// memory devices, never as separate adapters with their own memory pool.
    #[must_use]
    pub const fn enumerates_gpus(self) -> bool {
        matches!(self, Self::Desktop)
    }

    /// Whether CPU, GPU and NPU share one physical memory pool.
    ///
    /// Mobile SoCs have a single memory pool, so accelerator budgets come from
    /// the host pool instead of a separate VRAM budget.
    #[must_use]
    pub const fn unified_memory(self) -> bool {
        matches!(self, Self::Mobile)
    }
}

impl Runtime {
    /// Whether this runtime can execute on the given platform.
    ///
    /// `llama.cpp`, `whisper.cpp` and the worker protocol need child processes
    /// or close integration with desktop drivers, so they never load on mobile.
    #[must_use]
    pub const fn runs_on(self, platform: Platform) -> bool {
        match self {
            Self::Onnx | Self::Candle => true,
            Self::Llama | Self::Whisper | Self::Process => platform.runs_sidecars(),
        }
    }
}
