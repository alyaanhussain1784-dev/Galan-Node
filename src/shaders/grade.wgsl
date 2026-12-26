// Linear RGBA32F grade pass.
//
// All arithmetic happens on linear 32-bit float RGBA pixels:
//   out = pow(max(in * multiply * gain + lift, 0), 1 / gamma)
// Lift, gain, multiply and gamma are per-channel vec4 values; defaults are
// lift=0, gamma=1, gain=1, multiply=1 (identity).

struct GradeParams {
    lift: vec4<f32>,
    gamma: vec4<f32>,
    gain: vec4<f32>,
    multiply: vec4<f32>,
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: GradeParams;
@group(0) @binding(1) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<vec4<f32>>;

const MIN_GAMMA: f32 = 1e-6;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let index = gid.y * params.width + gid.x;
    let src = input_pixels[index];
    let scaled = max(src * params.multiply * params.gain + params.lift, vec4<f32>(0.0));
    let safe_gamma = max(params.gamma, vec4<f32>(MIN_GAMMA));
    output_pixels[index] = pow(scaled, vec4<f32>(1.0) / safe_gamma);
}
