// Linear RGBA32F merge/composite pass.
//
// Input 0 is background, input 1 is foreground and input 2 is an optional
// mask. Colors are straight (unassociated) alpha; compositing math is done in
// premultiplied space and converted back to straight RGBA for storage.
// Modes: 0 = Over, 1 = Plus, 2 = Multiply, 3 = Screen.

struct MergeParams {
    mode: u32,
    has_mask: u32,
    mix_amount: f32,
    _pad0: f32,
    width: u32,
    height: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: MergeParams;
@group(0) @binding(1) var<storage, read> background_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> foreground_pixels: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> mask_pixels: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> output_pixels: array<vec4<f32>>;

const MODE_OVER: u32 = 0u;
const MODE_PLUS: u32 = 1u;
const MODE_MULTIPLY: u32 = 2u;
const MODE_SCREEN: u32 = 3u;

fn luma(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let index = gid.y * params.width + gid.x;
    let bg = background_pixels[index];
    let fg = foreground_pixels[index];

    var mask_value = 1.0;
    if (params.has_mask != 0u) {
        let m = mask_pixels[index];
        mask_value = clamp(luma(m.rgb) * m.a, 0.0, 1.0);
    }

    let bg_a = clamp(bg.a, 0.0, 1.0);
    let fg_a = clamp(fg.a, 0.0, 1.0) * mask_value;
    let bg_p = bg.rgb * bg_a;
    let fg_p = fg.rgb * fg_a;

    var out_a_unclamped = fg_a;
    var out_p = fg_p;
    if (params.mode == MODE_OVER) {
        out_a_unclamped = fg_a + bg_a * (1.0 - fg_a);
        out_p = fg_p + bg_p * (1.0 - fg_a);
    } else if (params.mode == MODE_PLUS) {
        out_a_unclamped = fg_a + bg_a;
        out_p = fg_p + bg_p;
    } else if (params.mode == MODE_MULTIPLY) {
        out_a_unclamped = fg_a + bg_a - fg_a * bg_a;
        out_p =
            fg_p * (1.0 - bg_a)
            + bg_p * (1.0 - fg_a)
            + fg.rgb * (fg_a * bg_a) * bg.rgb;
    } else {
        out_a_unclamped = fg_a + bg_a - fg_a * bg_a;
        let screen_rgb = fg.rgb + bg.rgb - fg.rgb * bg.rgb;
        out_p =
            fg_p * (1.0 - bg_a)
            + bg_p * (1.0 - fg_a)
            + screen_rgb * (fg_a * bg_a);
    }

    let out_a = clamp(out_a_unclamped, 0.0, 1.0);
    var blended = vec3<f32>(0.0);
    if (out_a > 1e-6) {
        blended = out_p / out_a;
    }
    let amount = clamp(params.mix_amount, 0.0, 1.0);
    output_pixels[index] = vec4<f32>(
        bg.rgb + (blended - bg.rgb) * amount,
        bg.a + (out_a - bg.a) * amount,
    );
}
