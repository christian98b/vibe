use eyre::{ContextCompat, Result};
use tauri::{
    window::{ProgressBarState, ProgressBarStatus},
    Emitter, Manager,
};

pub(crate) fn set_progress_bar(app_handle: &tauri::AppHandle, progress: Option<f64>, job_id: Option<&str>) -> Result<()> {
    let window = app_handle.get_webview_window("main").context("get window")?;
    if let Some(progress) = progress {
        tracing::debug!("set_progress_bar {}", progress);
        // The job id lets the window apply the progress only to the transcription it belongs to.
        window.emit(
            "transcribe_progress",
            serde_json::json!({ "jobId": job_id, "progress": progress }),
        )?;
        if progress > 1.0 {
            window.set_progress_bar(ProgressBarState {
                progress: Some(progress as u64),
                status: if cfg!(target_os = "windows") {
                    None
                } else {
                    Some(ProgressBarStatus::Indeterminate)
                },
            })?;
        }
    } else {
        window.set_progress_bar(ProgressBarState {
            progress: Some(0),
            status: Some(ProgressBarStatus::None),
        })?;
    }
    Ok(())
}
