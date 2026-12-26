// Linear RGBA32F per-channel min/max clamp pass with mix slider.

struct ClampParams {
    min_val: vec4<f32>,
    max_val: vec4<f32>,
    mix_amount: f32,
    width: u32,
    height: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: ClampParams;
@group(0) @binding(1) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let index = gid.y * params.width + gid.x;
    let src = input_pixels[index];
    let lo = params.min_val;
    let hi = max(params.max_val, lo);
    let clamped = clamp(src, lo, hi);
    let amount = clamp(params.mix_amount, 0.0, 1.0);
    output_pixels[index] = src + (clamped - src) * amount;
}

