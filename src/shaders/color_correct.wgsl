// Linear RGBA32F color-correction pass with optional mask input.
//
// Input 0 is the source image and input 1 is an optional mask (luma * alpha).
// Operations are applied in linear space:
//   1. White-balance temperature/tint and exposure (in stops)
//   2. Contrast around 0.18 mid-gray pivot
//   3. Rec.709 luminance saturation
//   4. Mix between original RGB and corrected RGB using mask (alpha preserved)

struct ColorCorrectParams {
    saturation: f32,
    contrast: f32,
    exposure: f32,
    temperature: f32,
    tint: f32,
    has_mask: u32,
    width: u32,
    height: u32,
}

@group(0) @binding(0) var<uniform> params: ColorCorrectParams;
@group(0) @binding(1) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> mask_pixels: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output_pixels: array<vec4<f32>>;

const MID_GRAY_PIVOT: f32 = 0.18;

fn luma(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let index = gid.y * params.width + gid.x;
    let src = input_pixels[index];

    let wb_r = exp2(params.temperature * 0.5 + params.tint * 0.25);
    let wb_g = exp2(-params.tint * 0.5);
    let wb_b = exp2(-params.temperature * 0.5 + params.tint * 0.25);
    let exp_gain = exp2(params.exposure);

    var rgb = src.rgb * vec3<f32>(wb_r, wb_g, wb_b) * exp_gain;
    rgb = max((rgb - vec3<f32>(MID_GRAY_PIVOT)) * params.contrast + vec3<f32>(MID_GRAY_PIVOT), vec3<f32>(0.0));

    let gray = vec3<f32>(luma(rgb));
    rgb = max(gray + (rgb - gray) * params.saturation, vec3<f32>(0.0));

    var mask_value = 1.0;
    if (params.has_mask != 0u) {
        let m = mask_pixels[index];
        mask_value = clamp(luma(m.rgb) * m.a, 0.0, 1.0);
    }

    let out_rgb = src.rgb + (rgb - src.rgb) * mask_value;
    output_pixels[index] = vec4<f32>(out_rgb, src.a);
}

