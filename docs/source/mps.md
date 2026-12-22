# torch.mps

```{eval-rst}
.. automodule:: torch.mps
```

```{eval-rst}
.. currentmodule:: torch.mps
```

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    is_available
    device_count
    synchronize
    get_rng_state
    set_rng_state
    manual_seed
    seed
    empty_cache
    set_per_process_memory_fraction
    current_allocated_memory
    driver_allocated_memory
    recommended_max_memory
    compile_shader
    load_metallib
```

## Metal textures and samplers

Use `torch.mps.texture` with `torch.mps.compile_shader` to sample or write
float16 and float32 textures. A `torch.mps.texture.Texture` is a Metal
resource. Single-channel textures use tensor order `(H, W)` or `(D, H, W)`.
Metal coordinates follow `(x, y, z)` order.

For interleaved RG or RGBA data, pass `channels=2` or `channels=4` explicitly
and use `(H, W, C)` or `(D, H, W, C)`. Without this argument a rank-three
tensor is a single-channel volume, even if its width is two or four.

```python
import torch
from torch.mps import texture

lib = torch.mps.compile_shader("""
#include <metal_stdlib>
using namespace metal;
kernel void center(device float* out [[buffer(0)]],
                   texture3d<float> volume [[texture(0)]],
                   sampler s [[sampler(0)]]) {
    out[0] = volume.sample(s, float3(0.5f)).x;
}
""")
source = torch.arange(8, device="mps", dtype=torch.float32).reshape(2, 2, 2)
volume = texture.from_tensor(source)
linear = texture.Sampler(filter="linear")
out = torch.empty(1, device="mps")
lib.center(out, textures={0: volume}, samplers={0: linear})
torch.testing.assert_close(out.cpu(), torch.tensor([3.5]))
```

Buffer, texture and sampler slots are independent. Pass `threads` explicitly
when no positional tensor provides a launch size. Use `usage=("read", "write")`
for separate read and write dispatches. Simultaneous `access::read_write`
also requires device support for the pixel format. Match each shader's
access qualifier to the texture's usage.

PyTorch checks texture bindings against the compiled shader. Multiple
slots may share a texture when all of them read it. Use separate input
and output textures for updates that sample neighboring texels. PyTorch
rejects a writable buffer overlapping a texture view in the same dispatch.
Keep buffer writes within the supplied tensor's bounds. A view cannot be
copied back into a tensor sharing its storage.

Across streams, use events to order writes before dependent reads.
Shader dispatches and copies automatically record use of a view's backing
storage on the current stream. Call `record_stream` for tensors you pass
directly as buffers on a side stream.

An owned texture holds an independent copy. Call `volume.copy_(source)` to
refresh it, `volume.copy_to_(destination)` to overwrite a tensor, or
`volume.to_tensor()` to allocate a new tensor. Copies require contiguous
MPS tensors of matching shape and dtype. They run on the current MPS stream
and do not record autograd history. The storage offset must refer to a
whole pixel. A destination passed to `copy_to_` cannot require gradients.
Synchronize dependencies explicitly when using different streams.

```python
import torch
from torch.mps import texture

rgba = torch.rand((32, 64, 4), dtype=torch.float16, device="mps")
image = texture.empty_like(rgba, channels=4, usage=("read", "write"))
image.copy_(rgba)
torch.testing.assert_close(image.to_tensor(), rgba, rtol=0, atol=0)
```

A read-only `texture.view` shares a compatible 2D tensor's storage and
observes later updates. Incompatible layouts raise an error. Do not resize
the underlying storage while using the view. Inspect `shape`, `dtype`,
`device`, `channels`, `usage`, `is_view` and `nbytes` on either kind of texture.
The logical byte count excludes padding.

## Texture methods

The following methods operate on `torch.mps.texture.Texture` objects.

- `copy_(source)` updates an owned texture from a contiguous MPS tensor and
  returns the texture. Views are read-only.
- `copy_to_(destination)` copies into a contiguous MPS tensor of matching
  shape and dtype. A destination requiring gradients is rejected. An inference
  tensor can only be updated inside inference mode.
- `to_tensor()` allocates and returns an independent MPS tensor containing
  the texture data.

Copies do not record autograd history. A view keeps its backing storage alive
and observes subsequent tensor updates. Owned textures retain their own storage.

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    texture.empty
    texture.empty_like
    texture.from_tensor
    texture.view
    texture.Sampler
```

## MPS Profiler

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    profiler.start
    profiler.stop
    profiler.profile

    profiler.is_capturing_metal
    profiler.is_metal_capture_enabled
    profiler.metal_capture
```

## MPS Event

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    event.Event

```

## MPS Stream

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:
    :template: autosummary/classnoinheritance.rst

    Stream
```

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    stream
    current_stream
    default_stream
    set_stream
```

% This module needs to be documented. Adding here in the meantime

% for tracking purposes

```{eval-rst}
.. py:module:: torch.mps.event
```

```{eval-rst}
.. py:module:: torch.mps.profiler
```

```{eval-rst}
.. py:module:: torch.mps.streams
```
