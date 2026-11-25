// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use dp2_core::{DownloadPolicy, ErrorCause, SettingsStore, UserSettings};
use thiserror::Error;

/// Errors returned when the saved settings cannot be read.
#[derive(Debug, Error)]
pub(crate) enum SettingsLoadError {
    /// The settings file exists but cannot be read.
    #[error("could not read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    /// The settings file is not valid TOML for [`UserSettings`].
    #[error("could not parse {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
}

/// Errors returned when the settings cannot be written.
#[derive(Debug, Error)]
pub(crate) enum SettingsSaveError {
    /// The settings could not be written as TOML.
    #[error("could not write the settings as TOML")]
    Serialize(#[from] toml::ser::Error),
    /// The settings file could not be written.
    #[error("could not write '{}'", path.display())]
    Write {
        /// The settings file.
        path: PathBuf,
        /// Why it could not be written.
        source: io::Error,
    },
    /// Neither `XDG_CONFIG_HOME` nor `HOME` is set, so there is no settings
    /// file.
    #[error("neither XDG_CONFIG_HOME nor HOME is set, so there is no settings file")]
    NoSettingsDirectory,
}

/// Keeps [`UserSettings`] as TOML in one file.
#[derive(Debug, Clone)]
pub(crate) struct FileSettingsStore {
    path: PathBuf,
}

impl FileSettingsStore {
    pub(crate) fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Returns `$XDG_CONFIG_HOME/dp2/settings.toml`, or
    /// `$HOME/.config/dp2/settings.toml` when `XDG_CONFIG_HOME` is unset.
    pub(crate) fn default_path(
        xdg_config_home: Option<&Path>,
        home: Option<&Path>,
    ) -> Option<PathBuf> {
        let config = xdg_config_home
            .map(Path::to_path_buf)
            .or_else(|| home.map(|home| home.join(".config")))?;
        Some(config.join("dp2").join("settings.toml"))
    }

    /// Reads the saved settings. A missing file gives the defaults.
    pub(crate) fn load(&self) -> Result<UserSettings, SettingsLoadError> {
        let text = match fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Ok(UserSettings::default());
            }
            Err(source) => {
                return Err(SettingsLoadError::Read {
                    path: self.path.clone(),
                    source,
                });
            }
        };
        toml::from_str(&text).map_err(|source| SettingsLoadError::Parse {
            path: self.path.clone(),
            source,
        })
    }

    fn write(&self, settings: UserSettings) -> Result<(), SettingsSaveError> {
        let text = toml::to_string(&settings)?;
        let failed = |source| SettingsSaveError::Write {
            path: self.path.clone(),
            source,
        };
        if let Some(dir) = self.path.parent() {
            fs::create_dir_all(dir).map_err(failed)?;
        }
        // Readers see either the old file or the new one, never a partly
        // written file, because the rename replaces it in one step.
        let staging = self.path.with_extension("toml.tmp");
        fs::write(&staging, text).map_err(failed)?;
        if let Err(err) = fs::rename(&staging, &self.path) {
            let _ = fs::remove_file(&staging);
            return Err(failed(err));
        }
        Ok(())
    }
}

/// Returns the download policy for a daemon that starts with the `saved`
/// settings. `locked` is true for `--no-auto-download` and for a daemon
/// without a model cache.
pub(crate) fn startup_download_policy(locked: bool, saved: UserSettings) -> DownloadPolicy {
    if locked {
        DownloadPolicy::Locked
    } else if saved.downloads_allowed {
        DownloadPolicy::Allowed
    } else {
        DownloadPolicy::Off
    }
}

/// [`SettingsStore`] for a daemon with no settings directory, which cannot
/// save anything.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NoSettingsDirectory;

impl SettingsStore for NoSettingsDirectory {
    fn save(&self, _settings: &UserSettings) -> Result<(), ErrorCause> {
        Err(ErrorCause::new(SettingsSaveError::NoSettingsDirectory))
    }
}

impl SettingsStore for FileSettingsStore {
    fn save(&self, settings: &UserSettings) -> Result<(), ErrorCause> {
        self.write(*settings).map_err(ErrorCause::new)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::xdg_config_home(Some("/xdg"), Some("/home/u"), Some("/xdg/dp2/settings.toml"))]
    #[case::home_only(None, Some("/home/u"), Some("/home/u/.config/dp2/settings.toml"))]
    #[case::neither(None, None, None)]
    fn finds_the_settings_file(
        #[case] xdg: Option<&str>,
        #[case] home: Option<&str>,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(
            FileSettingsStore::default_path(xdg.map(Path::new), home.map(Path::new)),
            expected.map(PathBuf::from)
        );
    }

    #[rstest]
    #[case::locked_wins(true, true, DownloadPolicy::Locked)]
    #[case::allowed(false, true, DownloadPolicy::Allowed)]
    #[case::turned_off(false, false, DownloadPolicy::Off)]
    fn chooses_the_download_policy_at_startup(
        #[case] locked: bool,
        #[case] downloads_allowed: bool,
        #[case] expected: DownloadPolicy,
    ) {
        assert_eq!(
            startup_download_policy(locked, UserSettings { downloads_allowed }),
            expected
        );
    }

    #[test]
    fn a_failed_save_names_the_settings_file() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        // A file where the settings directory belongs makes the save fail.
        std::fs::write(dir.path().join("dp2"), b"")?;
        let path = dir.path().join("dp2/settings.toml");
        let store = FileSettingsStore::new(&path);

        let cause = store
            .save(&UserSettings::default())
            .expect_err("the settings directory is a file");

        assert_matches::assert_matches!(
            cause.downcast_ref::<SettingsSaveError>(),
            Some(SettingsSaveError::Write { path: failed, .. }) if *failed == path
        );
        Ok(())
    }

    #[test]
    fn a_missing_file_gives_the_defaults() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let store = FileSettingsStore::new(dir.path().join("dp2/settings.toml"));

        assert_eq!(store.load()?, UserSettings::default());
        Ok(())
    }

    #[test]
    fn saved_settings_are_read_back_and_no_staging_file_remains()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("dp2/settings.toml");
        let store = FileSettingsStore::new(&path);
        let settings = UserSettings {
            downloads_allowed: false,
        };

        store.save(&settings)?;
        let entries: Vec<String> = fs::read_dir(dir.path().join("dp2"))?
            .map(|entry| entry.map(|e| e.file_name().to_string_lossy().into_owned()))
            .collect::<Result<_, _>>()?;

        assert_eq!(
            (store.load()?, fs::read_to_string(&path)?, entries),
            (
                settings,
                "downloads_allowed = false\n".to_owned(),
                vec!["settings.toml".to_owned()]
            )
        );
        Ok(())
    }

    #[test]
    fn an_invalid_file_is_reported() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("settings.toml");
        fs::write(&path, "downloads_allowed = \"maybe\"\n")?;

        let result = FileSettingsStore::new(&path).load();

        assert!(
            matches!(&result, Err(SettingsLoadError::Parse { path: p, .. }) if *p == path),
            "{result:?}"
        );
        Ok(())
    }
}
