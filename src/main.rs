use anyhow::Result;
use vesper::{VesperConfig, VesperRuntime};

fn main() -> Result<()> {
    let config = VesperConfig::default();
    let runtime = VesperRuntime::from_config(&config)?;

    println!("Vesper Candle runtime");
    println!("Device: {:?}", runtime.device);
    runtime.smoke_test()?;
    println!("Smoke test passed");

    Ok(())
}
