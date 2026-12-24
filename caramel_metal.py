"""Fused MLX operations for Caramel's fixed-size acoustic and vocoder layers."""

from functools import cache

import mlx.core as mx


@cache
def _rotation():
    # Round each product separately, just as the original MLX operations do.
    # Contracting them into an FMA can change which candidate wins.
    return mx.fast.metal_kernel(
        name="caramel_rotation",
        input_names=["qkv", "cosine", "sine"],
        output_names=["out"],
        source="""
            uint pair = thread_position_in_grid.x;
            uint row = pair / (18 * 64);
            uint head = (pair / 64) % 18;
            uint offset = head * 128 + pair % 64;
            uint src = row * 2560 + offset;
            uint dst = row * 2304 + offset;
            uint angle = (row % 11) * 128 + pair % 64;
            float x = qkv[src], y = qkv[src + 64];
            float c = cosine[angle], s = sine[angle];
            volatile float xc = x*c, yc = y*c, xs = x*s, ys = y*s;
            out[dst] = bfloat(xc - ys);
            out[dst + 64] = bfloat(yc + xs);
        """,
    )


def rotate_qk(qkv, cosine, sine):
    """Rotate the 16 query and 2 key heads together, leaving value heads untouched."""
    batch, length, _ = qkv.shape
    qk = _rotation()(
        inputs=[qkv, cosine, sine],
        grid=(batch * length * 18 * 64, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, length, 18, 128)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return mx.split(qk.transpose(0, 2, 1, 3), [16], axis=1)


@cache
def _depthwise():
    return mx.fast.metal_kernel(
        name="caramel_depthwise",
        input_names=["x", "a", "w", "bias", "a2", "dilation"],
        output_names=["out"],
        header="""
            inline float snake(float x, float alpha) {
                float s = metal::sin(x * alpha);
                volatile float delta = (1.0f / (alpha + 1e-9f)) * (s * s);
                return x + delta;
            }
        """,
        source="""
            // Eight consecutive outputs on one dilation lane share six inputs.
            int i = thread_position_in_grid.x;
            int channels = x_shape[2], step = channels * dilation;
            int c = i % channels;
            int base = (i / step) * 8 * step + i % step;
            int count = x_shape[1] * channels;
            if (base >= count) return;
            float history[14];
            #pragma unroll
            for (int k = 0; k < 14; k++) {
                int at = base + (k - 6) * step;
                history[k] = (at < 0 || at >= count) ? 0.0f : snake(x[at], a[c]);
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int at = base + j * step;
                if (at < count) {
                    float acc = 0;
                    #pragma unroll
                    for (int k = 0; k < 7; k++)
                        acc = fma(history[j + k], w[c * 7 + k], acc);
                    out[at] = snake(acc + bias[c], a2[c]);
                }
            }
        """,
    )


def snake_conv_snake(x, a, w, bias, dilation, a2):
    """Fuse both activations and the seven-tap causal convolution for a mono clip."""
    _, frames, channels = x.shape
    blocks = (frames + 8 * dilation - 1) // (8 * dilation)
    return _depthwise()(
        inputs=[x, a, w, bias, a2, dilation],
        grid=(blocks * dilation * channels, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )[0]
