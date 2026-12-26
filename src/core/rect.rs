//! Integer and floating-point rectangle math for region-of-definition (RoD)
//! and region-of-interest (RoI) calculations.

/// Integer pixel bounds.
///
/// `x`/`y` is the top-left corner and `w`/`h` is the size in pixels. A
/// rectangle is empty when `w <= 0` or `h <= 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RectI {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl RectI {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    pub const fn empty() -> Self {
        Self::new(0, 0, 0, 0)
    }

    /// Build from exclusive bounds, normalizing inverted corners.
    pub fn from_bounds(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        let (x0, x1) = (x0.min(x1), x0.max(x1));
        let (y0, y1) = (y0.min(y1), y0.max(y1));
        let w = (x1 as i64 - x0 as i64).min(i32::MAX as i64) as i32;
        let h = (y1 as i64 - y0 as i64).min(i32::MAX as i64) as i32;
        Self::new(x0, y0, w, h)
    }

    pub const fn x0(self) -> i32 {
        self.x
    }

    pub const fn y0(self) -> i32 {
        self.y
    }

    /// Exclusive right bound.
    pub const fn x1(self) -> i32 {
        self.x.saturating_add(self.w)
    }

    /// Exclusive bottom bound.
    pub const fn y1(self) -> i32 {
        self.y.saturating_add(self.h)
    }

    pub const fn width(self) -> i32 {
        self.w
    }

    pub const fn height(self) -> i32 {
        self.h
    }

    pub const fn is_empty(self) -> bool {
        self.w <= 0 || self.h <= 0
    }

    /// Returns the overlapping area, or an empty rectangle when disjoint.
    pub fn intersect(self, other: Self) -> Self {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.x1().min(other.x1());
        let y1 = self.y1().min(other.y1());
        if x1 <= x0 || y1 <= y0 {
            Self::empty()
        } else {
            Self::new(x0, y0, x1 - x0, y1 - y0)
        }
    }

    /// Smallest rectangle containing both inputs. Empty inputs are ignored.
    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self.x1().max(other.x1());
        let y1 = self.y1().max(other.y1());
        Self::new(x0, y0, x1 - x0, y1 - y0)
    }

    /// Expand all sides by `margin` pixels (used for blur filter RoI).
    ///
    /// An empty rectangle stays empty. A negative margin shrinks the rectangle
    /// and yields an empty rectangle if the bounds cross.
    pub fn expand(self, margin: i32) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        let m = margin as i64;
        let x0 = self.x as i64 - m;
        let y0 = self.y as i64 - m;
        let x1 = self.x as i64 + self.w as i64 + m;
        let y1 = self.y as i64 + self.h as i64 + m;
        if x1 <= x0 || y1 <= y0 {
            return Self::empty();
        }
        let clamp = |v: i64| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let x0 = clamp(x0);
        let y0 = clamp(y0);
        let w = (x1 - x0 as i64).clamp(1, i32::MAX as i64) as i32;
        let h = (y1 - y0 as i64).clamp(1, i32::MAX as i64) as i32;
        Self::new(x0, y0, w, h)
    }

    /// Scale to a proxy/mipmap level where level `n` has 1/2^n the resolution.
    ///
    /// Origin is rounded down and the exclusive far edge rounded up so the
    /// scaled rectangle still covers every contributing source pixel.
    pub fn scale_by_proxy(self, level: u32) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        let shift = level.min(62);
        let divisor = 1i64 << shift;
        let floor_div = |v: i64, d: i64| v.div_euclid(d);
        let ceil_div = |v: i64, d: i64| -((-v).div_euclid(d));
        let x0 = floor_div(self.x as i64, divisor);
        let y0 = floor_div(self.y as i64, divisor);
        let x1 = ceil_div(self.x as i64 + self.w as i64, divisor);
        let y1 = ceil_div(self.y as i64 + self.h as i64, divisor);
        if x1 <= x0 || y1 <= y0 {
            return Self::empty();
        }
        let clamp = |v: i64| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let x0 = clamp(x0);
        let y0 = clamp(y0);
        let w = (x1 - x0 as i64).clamp(1, i32::MAX as i64) as i32;
        let h = (y1 - y0 as i64).clamp(1, i32::MAX as i64) as i32;
        Self::new(x0, y0, w, h)
    }

    pub fn to_d(self) -> RectD {
        RectD::new(
            self.x as f64,
            self.y as f64,
            self.x as f64 + self.w as f64,
            self.y as f64 + self.h as f64,
        )
    }
}

/// Canonical floating-point bounds.
///
/// The invariants `x0 <= x1` and `y0 <= y1` hold for every constructed value.
/// The rectangle is empty when `x1 <= x0` or `y1 <= y0`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RectD {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

impl RectD {
    /// Build from corners, normalizing inverted corners into canonical order.
    pub fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        let (x0, x1) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        let (y0, y1) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        Self { x0, y0, x1, y1 }
    }

    pub fn from_xywh(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self::new(x, y, x + w, y + h)
    }

    pub fn empty() -> Self {
        Self::new(0.0, 0.0, 0.0, 0.0)
    }

    pub const fn x0(self) -> f64 {
        self.x0
    }

    pub const fn y0(self) -> f64 {
        self.y0
    }

    pub const fn x1(self) -> f64 {
        self.x1
    }

    pub const fn y1(self) -> f64 {
        self.y1
    }

    pub const fn width(self) -> f64 {
        self.x1 - self.x0
    }

    pub const fn height(self) -> f64 {
        self.y1 - self.y0
    }

    pub const fn is_empty(self) -> bool {
        !(self.x1 > self.x0 && self.y1 > self.y0)
    }

    pub fn intersect(self, other: Self) -> Self {
        let x0 = self.x0.max(other.x0);
        let y0 = self.y0.max(other.y0);
        let x1 = self.x1.min(other.x1);
        let y1 = self.y1.min(other.y1);
        if x1 <= x0 || y1 <= y0 {
            Self::empty()
        } else {
            Self { x0, y0, x1, y1 }
        }
    }

    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    /// Expand all sides by `margin` (used for blur filter RoI).
    pub fn expand(self, margin: f64) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        let x0 = self.x0 - margin;
        let y0 = self.y0 - margin;
        let x1 = self.x1 + margin;
        let y1 = self.y1 + margin;
        if x1 <= x0 || y1 <= y0 {
            Self::empty()
        } else {
            Self { x0, y0, x1, y1 }
        }
    }

    pub fn scale(self, factor: f64) -> Self {
        Self::new(
            self.x0 * factor,
            self.y0 * factor,
            self.x1 * factor,
            self.y1 * factor,
        )
    }

    /// Scale to a proxy/mipmap level where level `n` has 1/2^n the resolution.
    pub fn scale_by_proxy(self, level: u32) -> Self {
        let factor = 1.0 / 2f64.powi(level.min(1023) as i32);
        self.scale(factor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_i_empty_checks() {
        assert!(RectI::empty().is_empty());
        assert!(RectI::new(0, 0, 0, 10).is_empty());
        assert!(RectI::new(0, 0, 10, -1).is_empty());
        assert!(!RectI::new(-5, -5, 10, 10).is_empty());
    }

    #[test]
    fn rect_i_intersect_overlap_and_disjoint() {
        let a = RectI::new(0, 0, 100, 100);
        let b = RectI::new(50, 25, 100, 100);
        assert_eq!(a.intersect(b), RectI::new(50, 25, 50, 75));

        let c = RectI::new(200, 200, 10, 10);
        assert!(a.intersect(c).is_empty());

        // Touching edges are disjoint (exclusive far bound).
        let d = RectI::new(100, 0, 10, 10);
        assert!(a.intersect(d).is_empty());
    }

    #[test]
    fn rect_i_union_ignores_empty() {
        let a = RectI::new(10, 10, 20, 20);
        let b = RectI::new(-5, 0, 10, 50);
        assert_eq!(a.union(b), RectI::new(-5, 0, 35, 50));
        assert_eq!(a.union(RectI::empty()), a);
        assert_eq!(RectI::empty().union(a), a);
    }

    #[test]
    fn rect_i_expand_for_blur_roi() {
        let a = RectI::new(10, 20, 30, 40);
        assert_eq!(a.expand(5), RectI::new(5, 15, 40, 50));
        assert_eq!(a.expand(0), a);
        assert!(a.expand(-20).is_empty());
        assert!(RectI::empty().expand(5).is_empty());
    }

    #[test]
    fn rect_i_scale_by_proxy_covers_source_pixels() {
        let a = RectI::new(3, 5, 10, 7);
        let p1 = a.scale_by_proxy(1);
        // x: floor(3/2)=1 .. ceil(13/2)=7 => width 6
        // y: floor(5/2)=2 .. ceil(12/2)=6 => height 4
        assert_eq!(p1, RectI::new(1, 2, 6, 4));

        let full = RectI::new(0, 0, 640, 480);
        assert_eq!(full.scale_by_proxy(0), full);
        assert_eq!(full.scale_by_proxy(1), RectI::new(0, 0, 320, 240));
        assert_eq!(full.scale_by_proxy(3), RectI::new(0, 0, 80, 60));
    }

    #[test]
    fn rect_d_canonicalizes_and_checks_empty() {
        let r = RectD::new(10.0, 20.0, 0.0, 5.0);
        assert_eq!(r.x0(), 0.0);
        assert_eq!(r.y0(), 5.0);
        assert_eq!(r.x1(), 10.0);
        assert_eq!(r.y1(), 20.0);
        assert!(!r.is_empty());
        assert!(RectD::new(1.0, 1.0, 1.0, 2.0).is_empty());
        assert!(RectD::empty().is_empty());
    }

    #[test]
    fn rect_d_intersect_union_expand_scale() {
        let a = RectD::from_xywh(0.0, 0.0, 100.0, 50.0);
        let b = RectD::from_xywh(50.0, 25.0, 100.0, 100.0);
        let i = a.intersect(b);
        assert_eq!((i.x0(), i.y0(), i.x1(), i.y1()), (50.0, 25.0, 100.0, 50.0));
        assert!(a
            .intersect(RectD::from_xywh(200.0, 200.0, 1.0, 1.0))
            .is_empty());

        let u = a.union(b);
        assert_eq!((u.x0(), u.y0(), u.x1(), u.y1()), (0.0, 0.0, 150.0, 125.0));

        let e = a.expand(2.5);
        assert_eq!((e.x0(), e.y0(), e.x1(), e.y1()), (-2.5, -2.5, 102.5, 52.5));

        let s = a.scale_by_proxy(1);
        assert_eq!((s.x0(), s.y0(), s.x1(), s.y1()), (0.0, 0.0, 50.0, 25.0));
        let s2 = a.scale_by_proxy(2);
        assert_eq!((s2.x0(), s2.y0(), s2.x1(), s2.y1()), (0.0, 0.0, 25.0, 12.5));
    }
}
