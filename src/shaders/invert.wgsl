// Linear RGBA32F channel invert pass with mix slider.
//
// Channels: 0 = RGB (preserve alpha), 1 = RGBA, 2 = Alpha (preserve RGB).

struct InvertParams {
    channels: u32,
    mix_amount: f32,
    width: u32,
    height: u32,
}

@group(0) @binding(0) var<uniform> params: InvertParams;
@group(0) @binding(1) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<vec4<f32>>;

const CHANNELS_RGB: u32 = 0u;
const CHANNELS_RGBA: u32 = 1u;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let index = gid.y * params.width + gid.x;
    let src = input_pixels[index];
    let inv = vec4<f32>(1.0) - src;

    var inverted = vec4<f32>(src.rgb, inv.a);
    if (params.channels == CHANNELS_RGB) {
        inverted = vec4<f32>(inv.rgb, src.a);
    } else if (params.channels == CHANNELS_RGBA) {
        inverted = inv;
    }

    let amount = clamp(params.mix_amount, 0.0, 1.0);
    output_pixels[index] = src + (inverted - src) * amount;
}
