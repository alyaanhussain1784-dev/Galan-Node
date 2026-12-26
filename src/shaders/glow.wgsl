// Three-pass linear RGBA32F glow shader:
//   1. `extract_highlights`: thresholded Rec.709 highlight extraction
//   2. `blur_horizontal`: horizontal separable Gaussian pass
//   3. `blur_vertical_mix`: vertical separable Gaussian pass + additive mix with source
//
// All three entry points share a four-binding layout:
//   binding 0: GlowParams uniform
//   binding 1: primary read-only source buffer (`src_origin` / `src_size`)
//   binding 2: secondary read-only original plate (`orig_origin` / `orig_size`, used by pass 3)
//   binding 3: read-write destination buffer (`dst_origin` / `dst_size`)

struct GlowParams {
    src_origin: vec2<i32>,
    dst_origin: vec2<i32>,
    orig_origin: vec2<i32>,
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
    orig_size: vec2<u32>,
    radius: i32,
    sigma: f32,
    threshold: f32,
    intensity: f32,
    mix_amount: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: GlowParams;
@group(0) @binding(1) var<storage, read> src_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> orig_pixels: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst_pixels: array<vec4<f32>>;

fn luma(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn gaussian_weight(offset: i32, sigma: f32) -> f32 {
    let x = f32(offset);
    let s = max(sigma, 1e-4);
    return exp(-0.5 * (x * x) / (s * s));
}

fn blur_sample(gid: vec3<u32>, direction: vec2<i32>) -> vec4<f32> {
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
            accumulated = accumulated + src_pixels[src_index] * weight;
            weight_sum = weight_sum + weight;
        }
    }

    if (weight_sum > 0.0) {
        return accumulated / weight_sum;
    }
    return vec4<f32>(0.0);
}

@compute @workgroup_size(8, 8, 1)
fn extract_highlights(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_size.x || gid.y >= params.dst_size.y) {
        return;
    }

    let index = gid.y * params.dst_size.x + gid.x;
    let src = src_pixels[index];
    let brightness = luma(src.rgb);
    let excess = max(brightness - max(params.threshold, 0.0), 0.0);
    var factor = 0.0;
    if (brightness > 1e-6) {
        factor = excess / brightness;
    }
    dst_pixels[index] = vec4<f32>(src.rgb * factor, src.a * factor);
}

@compute @workgroup_size(8, 8, 1)
fn blur_horizontal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_size.x || gid.y >= params.dst_size.y) {
        return;
    }

    let dst_index = gid.y * params.dst_size.x + gid.x;
    dst_pixels[dst_index] = blur_sample(gid, vec2<i32>(1, 0));
}

@compute @workgroup_size(8, 8, 1)
fn blur_vertical_mix(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_size.x || gid.y >= params.dst_size.y) {
        return;
    }

    let blurred = blur_sample(gid, vec2<i32>(0, 1));
    let dst_global = params.dst_origin + vec2<i32>(i32(gid.x), i32(gid.y));
    let orig_local = dst_global - params.orig_origin;

    var orig = vec4<f32>(0.0);
    if (
        orig_local.x >= 0 &&
        orig_local.y >= 0 &&
        orig_local.x < i32(params.orig_size.x) &&
        orig_local.y < i32(params.orig_size.y)
    ) {
        let orig_index = u32(orig_local.y) * params.orig_size.x + u32(orig_local.x);
        orig = orig_pixels[orig_index];
    }

    let amount = max(params.intensity, 0.0) * clamp(params.mix_amount, 0.0, 1.0);
    let dst_index = gid.y * params.dst_size.x + gid.x;
    dst_pixels[dst_index] = vec4<f32>(orig.rgb + blurred.rgb * amount, orig.a);
}

