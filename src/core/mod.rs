//! Pure, GPU-independent core primitives: geometry, image metadata and cache.

pub mod cache;
pub mod image;
pub mod rect;

pub use cache::{CacheKey, TileCache};
pub use image::{ImageDesc, ImageFormat, ProxyLevel, TileData};
pub use rect::{RectD, RectI};
