// 2D transform pass on linear RGBA32F tiles.
//
// Output pixels are mapped back through the inverse transform around the RoD
// center (in proxy-pixel coordinates) and sampled with premultiplied bilinear
// interpolation. Samples outside the input tile are transparent.

struct TransformParams {
    src_origin: vec2<i32>,
    dst_origin: vec2<i32>,
    src_size: vec2<u32>,
    dst_size: vec2<u32>,
    center: vec2<f32>,
    translate: vec2<f32>,
    scale: vec2<f32>,
    cos_sin: vec2<f32>,
}

@group(0) @binding(0) var<uniform> params: TransformParams;
@group(0) @binding(1) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<vec4<f32>>;

fn sample_premultiplied(x: i32, y: i32) -> vec4<f32> {
    if (
        x < 0 ||
        y < 0 ||
        x >= i32(params.src_size.x) ||
        y >= i32(params.src_size.y)
    ) {
        return vec4<f32>(0.0);
    }
    let index = u32(y) * params.src_size.x + u32(x);
    let pixel = input_pixels[index];
    return vec4<f32>(pixel.rgb * pixel.a, pixel.a);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_size.x || gid.y >= params.dst_size.y) {
        return;
    }

    let dst_index = gid.y * params.dst_size.x + gid.x;
    if (abs(params.scale.x) < 1e-6 || abs(params.scale.y) < 1e-6) {
        output_pixels[dst_index] = vec4<f32>(0.0);
        return;
    }

    let global_i = vec2<i32>(i32(gid.x), i32(gid.y)) + params.dst_origin;
    let point = vec2<f32>(f32(global_i.x) + 0.5, f32(global_i.y) + 0.5);
    let rel = point - params.center - params.translate;
    let c = params.cos_sin.x;
    let s = params.cos_sin.y;
    let rotated = vec2<f32>(
        c * rel.x + s * rel.y,
        -s * rel.x + c * rel.y,
    );
    let source = params.center + vec2<f32>(
        rotated.x / params.scale.x,
        rotated.y / params.scale.y,
    );
    let local = source
        - vec2<f32>(f32(params.src_origin.x), f32(params.src_origin.y))
        - vec2<f32>(0.5, 0.5);

    let base_x = i32(floor(local.x));
    let base_y = i32(floor(local.y));
    let fx = local.x - f32(base_x);
    let fy = local.y - f32(base_y);
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let acc =
        sample_premultiplied(base_x, base_y) * w00 +
        sample_premultiplied(base_x + 1, base_y) * w10 +
        sample_premultiplied(base_x, base_y + 1) * w01 +
        sample_premultiplied(base_x + 1, base_y + 1) * w11;

    if (acc.a > 1e-6) {
        output_pixels[dst_index] = vec4<f32>(
            acc.rgb / acc.a,
            acc.a,
        );
    } else {
        output_pixels[dst_index] = vec4<f32>(0.0);
    }
}
