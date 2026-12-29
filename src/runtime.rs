use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct VesperConfig {
    #[serde(default)]
    pub device: DeviceConfig,
    /// CUDA device ordinal used when `device` is `gpu` (default 0, the first GPU).
    #[serde(default)]
    pub cuda_ordinal: usize,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceConfig {
    #[default]
    Cpu,
    Gpu,
}

pub struct VesperRuntime {
    pub device: Device,
}

impl VesperRuntime {
    pub fn from_config(config: &VesperConfig) -> Result<Self> {
        let device = match config.device {
            DeviceConfig::Cpu => Device::Cpu,
            // Previously `cuda_if_available(1)`: that picked the *second* GPU and silently
            // fell back to the CPU when CUDA was missing, so "gpu" could mean CPU.
            DeviceConfig::Gpu => Device::new_cuda(config.cuda_ordinal).with_context(|| {
                format!(
                    "CUDA device {} is unavailable (is Candle built with the cuda feature?)",
                    config.cuda_ordinal
                )
            })?,
        };

        Ok(Self { device })
    }

    pub fn cpu() -> Result<Self> {
        Ok(Self {
            device: Device::Cpu,
        })
    }

    pub fn smoke_test(&self) -> Result<()> {
        let a = Tensor::new(&[1.0f32, 2.0, 3.0], &self.device)?
            .unsqueeze(0)?
            .to_dtype(DType::F32)?;
        let b = Tensor::new(&[4.0f32, 5.0, 6.0], &self.device)?
            .unsqueeze(0)?
            .to_dtype(DType::F32)?;

        let result = a.broadcast_mul(&b)?;
        let sum = result.sum_all()?.to_scalar::<f32>()?;
        anyhow::ensure!(
            (sum - 32.0).abs() < 1e-4,
            "smoke test produced {sum}, expected 32"
        );
        Ok(())
    }
}
