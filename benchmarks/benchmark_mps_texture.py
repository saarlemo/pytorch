"""Measure trilinear interpolation on MPS. Run with an editable MPS build."""

import argparse
import statistics
import time

import torch
from torch.mps import texture


SHADERS = """
#include <metal_stdlib>
using namespace metal;

kernel void hardware(device float* out [[buffer(0)]],
                     device const float4* coords [[buffer(1)]],
                     texture3d<float> volume [[texture(0)]],
                     sampler s [[sampler(0)]],
                     uint i [[thread_position_in_grid]]) {
  out[i] = volume.sample(s, coords[i].xyz).x;
}

inline float interpolate(device const SCALAR* volume, float3 coord, uint n) {
  float3 p = clamp(coord * float(n) - 0.5f, 0.0f, float(n - 1));
  uint3 lo = uint3(p);
  uint3 hi = min(lo + 1, uint3(n - 1));
  float3 w = p - float3(lo);
  uint y0 = lo.y * n, y1 = hi.y * n;
  uint z0 = lo.z * n * n, z1 = hi.z * n * n;
  float a = mix(float(volume[z0+y0+lo.x]), float(volume[z0+y0+hi.x]), w.x);
  float b = mix(float(volume[z0+y1+lo.x]), float(volume[z0+y1+hi.x]), w.x);
  float c = mix(float(volume[z1+y0+lo.x]), float(volume[z1+y0+hi.x]), w.x);
  float d = mix(float(volume[z1+y1+lo.x]), float(volume[z1+y1+hi.x]), w.x);
  return mix(mix(a, b, w.y), mix(c, d, w.y), w.z);
}

kernel void software(device float* out [[buffer(0)]],
                     device const float4* coords [[buffer(1)]],
                     device const SCALAR* volume [[buffer(2)]],
                     constant uint& n [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  out[i] = interpolate(volume, coords[i].xyz, n);
}

// One oblique parallel-beam projection, with one thread per detector pixel.
template <typename Sample>
inline float project(uint2 pos, uint n, Sample sample) {
  float u = (pos.x + 0.5f) / n - 0.5f;
  float v = (pos.y + 0.5f) / n;
  float total = 0;
  for (uint j = 0; j < n; ++j) {
    float t = (j + 0.5f) / n - 0.5f;
    float3 p = float3(0.5f + 0.8f * u - 0.6f * t, v, 0.5f + 0.6f * u + 0.8f * t);
    if (all(p >= 0.0f) && all(p <= 1.0f)) {
      total += sample(p);
    }
  }
  return total / float(n);
}

kernel void project_buffer(device float* out [[buffer(0)]],
                           constant uint& n [[buffer(1)]],
                           device const SCALAR* volume [[buffer(2)]],
                           uint2 pos [[thread_position_in_grid]]) {
  out[pos.y*n + pos.x] = project(pos, n, [&](float3 p) { return interpolate(volume, p, n); });
}

kernel void project_texture(device float* out [[buffer(0)]],
                            constant uint& n [[buffer(1)]],
                            texture3d<float> volume [[texture(0)]],
                            sampler s [[sampler(0)]],
                            uint2 pos [[thread_position_in_grid]]) {
  out[pos.y*n + pos.x] = project(pos, n, [&](float3 p) { return volume.sample(s, p).x; });
}
"""


def measure(functions, repeats, batch):
    for fn in functions:
        fn()
    torch.mps.synchronize()
    times = [[] for _ in functions]
    for trial in range(repeats):
        # Rotate the dispatch order to spread clock and temperature changes.
        for offset in range(len(functions)):
            index = (trial + offset) % len(functions)
            fn = functions[index]
            start = time.perf_counter()
            for _ in range(batch):
                fn()
            torch.mps.synchronize()
            times[index].append((time.perf_counter() - start) * 1000 / batch)
    return [statistics.median(samples) for samples in times]


def benchmark(n, dtype, args):
    scalar = "half" if dtype == torch.float16 else "float"
    lib = torch.mps.compile_shader(SHADERS.replace("SCALAR", scalar))
    volume = torch.rand((n, n, n), dtype=dtype, device="mps")
    dst = torch.empty_like(volume)
    tex = texture.from_tensor(volume)
    sampler = texture.Sampler(filter="linear", address_mode="clamp_to_edge")
    allocation, upload, download = measure(
        (
            lambda: texture.empty_like(volume),
            lambda: tex.copy_(volume),
            lambda: tex.copy_to_(dst),
        ),
        args.repeats,
        1,
    )
    sw = torch.empty(n * n if args.project else args.samples, device="mps")
    hw = torch.empty_like(sw)
    for pattern in ("projection",) if args.project else ("sequential", "random"):
        coords = None if args.project else torch.rand(args.samples, 4)
        if pattern == "sequential":
            index = torch.arange(args.samples)
            for axis in range(3):
                coords[:, axis] = ((index // (n**axis)) % n + 0.875) / n
        points = None if args.project else coords.to("mps")

        def baseline():
            if args.project:
                lib.project_buffer(sw, n, volume, threads=(n, n))
            else:
                lib.software(sw, points, volume, n)

        def sample():
            if args.project:
                lib.project_texture(
                    hw, n, textures={0: tex}, samplers={0: sampler}, threads=(n, n)
                )
            else:
                lib.hardware(hw, points, textures={0: tex}, samplers={0: sampler})

        def refresh():
            tex.copy_(volume)
            sample()

        software, persistent, updated = measure(
            (baseline, sample, refresh),
            args.repeats,
            args.batch,
        )
        error = (hw.cpu() - sw.cpu()).abs()
        print(
            f"{scalar},{n},{pattern},{allocation:.4f},{upload:.4f},{download:.4f},"
            f"{software:.4f},{persistent:.4f},{updated:.4f},{error.max().item():.7g},"
            f"{error.mean().item():.7g}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        action="store_true",
        help="Time one oblique projection instead of point samples",
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[64, 128, 256, 512])
    parser.add_argument("--samples", type=int, default=2**20)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--batch", type=int, default=5)
    args = parser.parse_args()
    if min(*args.sizes, args.samples, args.repeats, args.batch) < 1:
        parser.error("Sizes, sample count, repeats and batch must be positive")
    if max(args.sizes) ** 3 > 2**32:
        parser.error("The software reference uses 32-bit volume indices.")
    torch.manual_seed(123)
    print(
        "dtype,n,pattern,alloc_ms,upload_ms,download_ms,software_ms,persistent_ms,refresh_ms,max_error,mean_error"
    )
    for dtype in (torch.float32, torch.float16):
        for size in args.sizes:
            benchmark(size, dtype, args)
            torch.mps.empty_cache()
