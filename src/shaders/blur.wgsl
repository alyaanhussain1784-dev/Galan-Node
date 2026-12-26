// Two-pass separable Gaussian blur on linear RGBA32F tiles.
//
// `blur_horizontal` writes the horizontally filtered intermediate tile (which
// covers the output RoI expanded vertically by `radius`), and `blur_vertical`
// writes the final output RoI from that intermediate. Both entry points share
// one uniform/buffer layout: `src_origin`/`dst_origin` and sizes are in
// full-resolution image coordinates, so a tile's RoI origin must be supplied.
//
// Samples outside the bound source buffer are skipped and their weights are
// not accumulated; this keeps tile edges clean when an upstream node supplies
// the expanded RoI required for the kernel.

struct BlurParams {
    src_origin: vec2<i32>,
    dst_origin: vec2<i32>,
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
    radius: i32,
    sigma: f32,
    _pad0: f32,
    _pad1: f32,
}

@group(0) @binding(0) var<uniform> params: BlurParams;
@group(0) @binding(1) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<vec4<f32>>;

fn gaussian_weight(offset: i32, sigma: f32) -> f32 {
    let x = f32(offset);
    let s = max(sigma, 1e-4);
    return exp(-0.5 * (x * x) / (s * s));
}

fn blur_axis(gid: vec3<u32>, direction: vec2<i32>) {
    if (gid.x >= params.dst_size.x || gid.y >= params.dst_size.y) {
        return;
    }

    let dst_local = vec2<i32>(i32(gid.x), i32(gid.y));
    let dst_global = params.dst_origin + dst_local;
    let radius = max(params.radius, 0);

    var accumulated = vec4<f32>(0.0);
    var weight_sum = 0.0;

    for (var k: i32 = -radius; k <= radius; k = k + 1) {
        let sample_global = dst_global + direction * k;
        let sample_local = sample_global - params.src_origin;
        if (
            sample_local.x >= 0 &&
            sample_local.y >= 0 &&
            sample_local.x < i32(params.src_size.x) &&
            sample_local.y < i32(params.src_size.y)
        ) {
            let weight = gaussian_weight(k, params.sigma);
            let src_index = u32(sample_local.y) * params.src_size.x + u32(sample_local.x);
            accumulated = accumulated + input_pixels[src_index] * weight;
            weight_sum = weight_sum + weight;
        }
    }

    let dst_index = gid.y * params.dst_size.x + gid.x;
    if (weight_sum > 0.0) {
        output_pixels[dst_index] = accumulated / weight_sum;
    } else {
        output_pixels[dst_index] = vec4<f32>(0.0);
    }
}

@compute @workgroup_size(8, 8, 1)
fn blur_horizontal(@builtin(global_invocation_id) gid: vec3<u32>) {
    blur_axis(gid, vec2<i32>(1, 0));
}

@compute @workgroup_size(8, 8, 1)
fn blur_vertical(@builtin(global_invocation_id) gid: vec3<u32>) {
    blur_axis(gid, vec2<i32>(0, 1));
}
