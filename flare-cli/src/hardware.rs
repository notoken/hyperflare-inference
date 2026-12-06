//! Terminal launcher hardware discovery.
pub use flare::hardware::detect;
use flare_helios::runtime_core::{DeviceCapability, NativeResources, host_ram_bytes};
use serde::{Deserialize, Serialize};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Pre-context device capabilities and host RAM observed inside a short-lived probe process.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedCapabilities {
    pub devices: Vec<DeviceCapability>,
    pub host_ram: Option<(u64, u64)>,
}

/// Probe pre-context device capabilities and host RAM in the current process.
/// Intended for the hidden `device-capabilities` subprocess so neither NVML background threads nor
/// early `cuInit(0)` driver state enter the parent launcher before `environment::configure`.
pub fn probe_capabilities(ordinals: &[i32]) -> ProbedCapabilities {
    ProbedCapabilities {
        devices: NativeResources::visible_device_capabilities(ordinals).unwrap_or_default(),
        host_ram: host_ram_bytes(),
    }
}

/// Keep NVML's background threads out of the process that sets CUDA visibility.
pub fn detect_isolated(count: usize) -> Result<String> {
    let output = std::process::Command::new(std::env::current_exe()?)
        .arg("hardware-revision")
        .arg(count.to_string())
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "hardware detection failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

/// Keep NVML's background threads and any fallback `cuInit(0)` driver state out of the launcher
/// process before `environment::configure` finalizes `CUDA_VISIBLE_DEVICES`.
pub fn probe_capabilities_isolated(ordinals: &[i32]) -> Result<ProbedCapabilities> {
    probe_capabilities_with_exe(&std::env::current_exe()?, ordinals)
}

fn probe_capabilities_with_exe(executable: &Path, ordinals: &[i32]) -> Result<ProbedCapabilities> {
    let mut command = std::process::Command::new(executable);
    command.arg("device-capabilities");
    for ordinal in ordinals {
        command.arg(ordinal.to_string());
    }
    let output = command.output()?;
    if !output.status.success() {
        return Err(format!(
            "device capability detection failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flare_helios::runtime_core::MemorySnapshot;

    #[test]
    fn probed_capabilities_round_trip_json() {
        let sample = ProbedCapabilities {
            devices: vec![DeviceCapability {
                architecture: [12, 1],
                integrated: true,
                memory: MemorySnapshot {
                    free: 112 << 30,
                    total: 128 << 30,
                },
                multi_processor_count: Some(48),
            }],
            host_ram: Some((112 << 30, 128 << 30)),
        };
        let encoded = serde_json::to_vec(&sample).unwrap();
        let decoded: ProbedCapabilities = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, sample);
    }
}
