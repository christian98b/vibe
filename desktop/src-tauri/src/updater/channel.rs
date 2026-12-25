//! Which `updater/<channel>.json` the app follows. See `docs/UPDATER.md`.
//!
//! The app reads the channel files from the website rather than GitHub's latest release. Each is
//! the `latest.json` a release build produced. The plugin's own `check()` only knows the endpoint
//! in `tauri.conf.json`, so the channel is applied here.

use serde::Deserialize;
use tauri::AppHandle;
use tauri_plugin_store::StoreExt;
use tauri_plugin_updater::{Update, UpdaterExt};

const CHANNELS_URL: &str = "https://thewh1teagle.github.io/vibe/updater";

/// Config keys, shared with `desktop/src/lib/config-keys.ts`.
const CHANNEL_KEY: &str = "general.updateChannel";
const AUTO_KEY: &str = "general.autoUpdate";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    #[default]
    Stable,
    Beta,
}

impl Channel {
    pub fn name(self) -> &'static str {
        match self {
            Channel::Stable => "stable",
            Channel::Beta => "beta",
        }
    }

    fn url(self) -> String {
        // Test builds only: VIBE_E2E_CHANNELS_URL points the channel at a local mock so the
        // update flow can be driven end to end (docs/UPDATER.md, "Mock channel in e2e builds").
        // Production builds never compile this branch — the release workflow builds without the
        // e2e feature — and an e2e build without the variable keeps the production URL, so the
        // production path and its behavior are untouched. Approved by the maintainer for the
        // Windows-on-ARM64 port's local updater verification.
        #[cfg(feature = "e2e")]
        if let Ok(base) = std::env::var("VIBE_E2E_CHANNELS_URL") {
            if !base.is_empty() {
                return format!("{}/{}.json", base.trim_end_matches('/'), self.name());
            }
        }
        format!("{CHANNELS_URL}/{}.json", self.name())
    }
}

/// The update settings, read fresh from the config file each time: it can be edited by hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    pub channel: Channel,
    /// "Download updates automatically": fetch in the background so installing takes one click.
    /// On unless the user turned it off.
    pub automatic: bool,
}

impl Settings {
    pub fn read(app: &AppHandle) -> Self {
        let store = app.store(crate::config::STORE_FILENAME).ok();
        let get = |key: &str| store.as_ref().and_then(|store| store.get(key));
        Self {
            channel: get(CHANNEL_KEY)
                .and_then(|value| serde_json::from_value(value).ok())
                .unwrap_or_default(),
            automatic: get(AUTO_KEY).and_then(|value| value.as_bool()).unwrap_or(true),
        }
    }
}

/// Ask the channel whether a newer version exists.
pub async fn check(app: &AppHandle, channel: Channel) -> Result<Option<Update>, String> {
    let url = channel.url().parse().map_err(|error| format!("{error:?}"))?;
    app.updater_builder()
        .endpoints(vec![url])
        .map_err(|error| error.to_string())?
        .build()
        .map_err(|error| error.to_string())?
        .check()
        .await
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes the tests that touch VIBE_E2E_CHANNELS_URL: the environment is process-global.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn channels_point_at_their_own_file() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(Channel::Stable.url().ends_with("/updater/stable.json"));
        assert!(Channel::Beta.url().ends_with("/updater/beta.json"));
        assert_eq!(serde_json::from_str::<Channel>("\"beta\"").unwrap(), Channel::Beta);
        assert!(serde_json::from_str::<Channel>("\"nightly\"").is_err());
    }

    /// Test builds only: the override redirects both channels to the mock base and falls back
    /// to the production URL when the variable is gone.
    #[cfg(feature = "e2e")]
    #[test]
    fn e2e_channel_override_points_at_the_mock() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("VIBE_E2E_CHANNELS_URL", "http://127.0.0.1:8077/mock/");
        assert_eq!(Channel::Stable.url(), "http://127.0.0.1:8077/mock/stable.json");
        assert_eq!(Channel::Beta.url(), "http://127.0.0.1:8077/mock/beta.json");
        std::env::remove_var("VIBE_E2E_CHANNELS_URL");
        assert!(Channel::Stable.url().ends_with("/updater/stable.json"));
    }
}
