//! Vesper library crate.
//!
//! The API server (`vesper-api`) and the MCP bridge (`vesper-mcp`) share these modules.
//! They used to be pulled into each binary with `#[path = "..."] mod ...;`, which compiled
//! (and tested) the same code once per binary.
//!
//! The Candle runtime (`VesperRuntime`, used by the `vesper` smoke-test binary) is behind
//! the optional `candle` feature so the API server builds without the Candle stack.

pub mod knowledge;
pub mod orchestrate;
pub mod tools;

#[cfg(feature = "candle")]
mod runtime;

#[cfg(feature = "candle")]
pub use runtime::{DeviceConfig, VesperConfig, VesperRuntime};
