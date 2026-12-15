//! Shader module creation with readable compile diagnostics.

use crate::{
    error::{Error, ErrorKind, Result},
    gpu::Gpu,
    util::shield,
    wait,
};

/// Compiles WGSL `code`. Compile errors carry line, column and the source
/// line, and are returned before any pipeline is built from the module.
#[cfg(feature = "wgsl")]
pub(crate) fn compile(gpu: &Gpu, label: Option<&str>, code: &str) -> Result<wgpu::ShaderModule> {
    let module = shield(|| {
        Ok(gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label,
                source: wgpu::ShaderSource::Wgsl(code.into()),
            }))
    })?;
    // Native backends answer at once; where the answer is not ready
    // (the web) the latched validation error is reported as before.
    let info = shield(|| Ok(wait::poll_once(module.get_compilation_info())))?;
    if let Some(info) = info {
        let report: Vec<String> = info
            .messages
            .iter()
            .filter(|m| matches!(m.message_type, wgpu::CompilationMessageType::Error))
            .map(|m| describe(code, m))
            .collect();
        if !report.is_empty() {
            // The same failure is also latched by the backend; drop it so
            // it does not resurface from an unrelated later call.
            let _ = gpu.check();
            return Err(Error::new(
                ErrorKind::Validation,
                format!("shader compilation failed:\n{}", report.join("\n")),
            ));
        }
    }
    Ok(module)
}

/// Without the `wgsl` feature no source language is available.
#[cfg(not(feature = "wgsl"))]
pub(crate) fn compile(_gpu: &Gpu, _label: Option<&str>, _code: &str) -> Result<wgpu::ShaderModule> {
    Err(Error::new(
        ErrorKind::Unsupported,
        "gpux was built without the `wgsl` feature",
    ))
}

/// Formats one compiler message with its location and source line.
#[cfg(feature = "wgsl")]
fn describe(code: &str, message: &wgpu::CompilationMessage) -> String {
    match &message.location {
        Some(at) => {
            let index = (at.line_number as usize).saturating_sub(1);
            let line = code.lines().nth(index).unwrap_or("").trim_end();
            format!(
                "error at {}:{}: {}\n    | {}",
                at.line_number, at.line_position, message.message, line
            )
        }
        None => format!("error: {}", message.message),
    }
}
