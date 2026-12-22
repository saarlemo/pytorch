"""Metal textures and samplers for custom MPS compute shaders.

Copies run on the current MPS stream and do not participate in autograd.
Owned textures have independent storage. Views share tensor storage. Use copy_
to refresh an owned texture, copy_to_ to overwrite a contiguous MPS tensor,
or to_tensor to allocate one.

The read-only usage tuple describes allowed shader accesses. Combined read
and write usage permits separate dispatches. A shader using access::read_write
also requires support for that pixel format on the device. Textures own their
Metal resources and views retain the underlying tensor storage. Encoded work
retains the resources it needs until completion. nbytes is the logical data
size, excluding padding. Views do not allocate another copy of the data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch


__all__ = ["Sampler", "Texture", "empty", "empty_like", "from_tensor", "view"]


if TYPE_CHECKING:
    from collections.abc import Sequence


if TYPE_CHECKING or hasattr(torch._C, "_mps_Texture"):
    from torch._C import _mps_Sampler as _Sampler, _mps_Texture as Texture
else:
    _Sampler = object

    class Texture:
        """Metal texture placeholder for builds without MPS."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError("MPS is not available")


def _usage(usage: Sequence[str]) -> tuple[bool, bool]:
    modes = set(usage)
    if not modes or not modes <= {"read", "write"}:
        raise ValueError("usage must contain 'read', 'write', or both")
    return "read" in modes, "write" in modes


def empty(
    shape: Sequence[int],
    *,
    dtype: torch.dtype = torch.float32,
    usage: Sequence[str] = ("read",),
    channels: int = 1,
) -> Texture:
    """Allocate an uninitialized float16 or float32 texture shaped (H, W) or (D, H, W).

    For channels=2 or channels=4, append the channel count to the shape.
    Set usage=("read", "write") to allow both shader reads and shader writes.
    The shader's access qualifier must agree with the requested usage.
    """
    flags = _usage(usage)
    return Texture(shape, dtype, *flags, channels)


def empty_like(
    source: torch.Tensor, *, usage: Sequence[str] = ("read",), channels: int = 1
) -> Texture:
    """Allocate an uninitialized MPS texture with the tensor's shape and dtype.

    Shapes are (H, W) or (D, H, W) for one channel. For channels=2 or 4,
    use (H, W, C) or (D, H, W, C), where C equals channels.
    """
    return empty(source.shape, dtype=source.dtype, usage=usage, channels=channels)


def view(source: torch.Tensor, *, channels: int = 1) -> Texture:
    """Expose an MPS tensor as a read-only 2D texture view.

    Use shape (H, W) for one channel or (H, W, C) for channels=2 or 4.
    Columns must be contiguous. Both the storage offset and row pitch must
    satisfy the device's linear texture alignment. Padded rows are allowed.
    Mutations of the shared data are visible to later shaders. Do not resize
    the underlying storage or bind this view to a writable shader argument.
    Use from_tensor for a separate allocation or incompatible layout.
    """
    return Texture(source, channels)


def from_tensor(
    source: torch.Tensor, *, usage: Sequence[str] = ("read",), channels: int = 1
) -> Texture:
    """Copy a contiguous MPS tensor into independent Metal storage.

    Use shape (H, W) or (D, H, W) for one channel. For channels=2 or 4,
    use (H, W, C) or (D, H, W, C), where C equals channels.

    Pass the result to a shader using ``textures={0: tex}``. Later changes to
    the tensor do not update the texture.
    """
    flags = _usage(usage)
    return Texture(source, *flags, channels)


class Sampler(_Sampler):
    """Reusable nearest or linear sampler for a shader's samplers mapping.

    address_mode accepts clamp_to_zero, clamp_to_edge or repeat, either as a
    single string or a sequence in x, y, z order. Repeat requires normalized
    coordinates. Use pixel coordinates only for compatible shader textures.
    """

    def __init__(
        self,
        *,
        filter="nearest",
        address_mode="clamp_to_edge",
        normalized_coordinates=True,
    ):
        if not hasattr(torch._C, "_mps_Sampler"):
            raise RuntimeError("MPS is not available")
        if isinstance(address_mode, str):
            address_mode = (address_mode,) * 3
        elif len(address_mode) == 2:
            address_mode = (*address_mode, "clamp_to_edge")
        elif len(address_mode) != 3:
            raise ValueError("Expected two or three address modes")
        super().__init__(filter, address_mode, normalized_coordinates)
