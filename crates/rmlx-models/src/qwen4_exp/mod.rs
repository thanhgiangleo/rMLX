//! Qwen4-Exp text decoder support.
//!
//! The model uses a hybrid Gated DeltaNet / QSA schedule with four-stream
//! hyper-connections and PLE. These are deliberately not aliases for the
//! Qwen3.5-MoE implementation.

mod checkpoint;
mod config;
mod decoder;
mod generate;
mod hyper_connection;
mod loader;
mod model;
mod moe;
mod ple;
mod ple_layer;
mod ple_storage;
mod qsa;
mod qsa_kernel;
mod rope_kernel;
pub(crate) use qsa::mask_to_additive;
pub(crate) use qsa_kernel::qsa_sparse_attention;
pub(crate) use rope_kernel::qwen4_text_rope;
mod qsa_cache;
#[cfg(test)]
mod qsa_reference;
mod tensor_inventory;
pub use checkpoint::validate_checkpoint;
pub use config::{Qwen4ExpConfig, Qwen4LayerType};
pub use generate::generate_greedy;
pub use loader::load_from_path;
pub use model::{Qwen4ExpCache, Qwen4ExpText};
pub use ple::{PleHasher, PleHeadLayout};

#[cfg(test)]
#[path = "hyper_connection_tests.rs"]
mod hyper_connection_tests;

#[cfg(test)]
#[path = "qsa_cache_tests.rs"]
mod qsa_cache_tests;

#[cfg(test)]
#[path = "ple_storage_tests.rs"]
mod ple_storage_tests;

#[cfg(test)]
#[path = "ple_tests.rs"]
mod ple_tests;

#[cfg(test)]
#[path = "config_tests.rs"]
mod config_tests;
