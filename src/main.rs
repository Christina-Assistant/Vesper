//! Candle smoke test: `cargo run --features candle --bin vesper`.
//! Set `VESPER_DEVICE=gpu` (and optionally `VESPER_CUDA_ORDINAL`) to test a GPU.

use anyhow::{bail, Context, Result};
use vesper::{DeviceConfig, VesperConfig, VesperRuntime};

fn main() -> Result<()> {
    let device = match std::env::var("VESPER_DEVICE")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "cpu" => DeviceConfig::Cpu,
        "gpu" | "cuda" => DeviceConfig::Gpu,
        other => bail!("VESPER_DEVICE must be cpu or gpu, got {other}"),
    };
    let cuda_ordinal = match std::env::var("VESPER_CUDA_ORDINAL") {
        Ok(value) => value
            .trim()
            .parse()
            .context("VESPER_CUDA_ORDINAL must be a non-negative integer")?,
        Err(_) => 0,
    };
    let config = VesperConfig {
        device,
        cuda_ordinal,
    };
    let runtime = VesperRuntime::from_config(&config)?;

    println!("Vesper Candle runtime");
    println!("Device: {:?}", runtime.device);
    runtime.smoke_test()?;
    println!("Smoke test passed");

    Ok(())
}
