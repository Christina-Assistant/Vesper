use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct VesperConfig {
    #[serde(default)]
    pub device: DeviceConfig,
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
            DeviceConfig::Gpu => {
                Device::cuda_if_available(1).context("CUDA backend is unavailable")?
            }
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
        result.sum_all()?.to_scalar::<f32>()?;
        Ok(())
    }
}
