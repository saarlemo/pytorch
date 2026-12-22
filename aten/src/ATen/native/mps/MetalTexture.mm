#include <ATen/mps/MPSAllocatorInterface.h>
#include <ATen/mps/MPSTextureAllocator.h>
#include <ATen/native/mps/MetalTexture.h>
#include <ATen/native/mps/OperationUtils.h>

namespace at::native::mps {

MetalSampler::MetalSampler(const std::string& filter, const std::array<std::string, 3>& modes, bool normalized) {
  TORCH_CHECK_VALUE(filter == "nearest" || filter == "linear", "Expected nearest or linear filter, got ", filter);
  const auto addressMode = [normalized](const std::string& mode) {
    if (mode == "clamp_to_edge") {
      return MTLSamplerAddressModeClampToEdge;
    }
    if (mode == "clamp_to_zero") {
      return MTLSamplerAddressModeClampToZero;
    }
    TORCH_CHECK_VALUE(mode == "repeat", "Unsupported sampler address mode: ", mode);
    TORCH_CHECK_VALUE(normalized, "Repeat addressing requires normalized coordinates");
    return MTLSamplerAddressModeRepeat;
  };
  @autoreleasepool {
    auto* desc = [[[MTLSamplerDescriptor alloc] init] autorelease];
    desc.minFilter = desc.magFilter = filter == "linear" ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    desc.normalizedCoordinates = normalized;
    desc.sAddressMode = addressMode(modes[0]);
    desc.tAddressMode = addressMode(modes[1]);
    desc.rAddressMode = addressMode(modes[2]);
    auto* stream = at::mps::getCurrentMPSStream();
    state_ = [stream->device() newSamplerStateWithDescriptor:desc];
    TORCH_CHECK(state_, "Failed to create a Metal sampler");
  }
}

MetalSampler::~MetalSampler() {
  [state_ release];
}

static MTLPixelFormat textureFormat(at::ScalarType dtype, int channels, at::IntArrayRef shape) {
  TORCH_CHECK(dtype == kFloat || dtype == kHalf, "Metal textures require float32 or float16 tensors");
  TORCH_CHECK_VALUE(channels == 1 || channels == 2 || channels == 4, "Expected 1, 2 or 4 texture channels");
  TORCH_CHECK_VALUE(channels == 1 || (!shape.empty() && shape.back() == channels),
                    "Expected the last dimension to match the texture channel count");
  if (channels == 4) {
    return dtype == kFloat ? MTLPixelFormatRGBA32Float : MTLPixelFormatRGBA16Float;
  }
  if (channels == 2) {
    return dtype == kFloat ? MTLPixelFormatRG32Float : MTLPixelFormatRG16Float;
  }
  return dtype == kFloat ? MTLPixelFormatR32Float : MTLPixelFormatR16Float;
}

MetalTexture::MetalTexture(at::IntArrayRef shape, at::ScalarType dtype, bool readable, bool writable, int channels)
    : sizes_(shape.vec()), dtype_(dtype), channels_(channels) {
  const auto format = textureFormat(dtype, channels, shape);
  const auto spatial = channels == 1 ? shape : shape.slice(0, shape.size() - 1);
  TORCH_CHECK(spatial.size() == 2 || spatial.size() == 3, "Metal textures require a 2D or 3D shape");
  TORCH_CHECK(readable || writable, "Metal textures require read or write usage");
  const bool is_3d = spatial.size() == 3;
  const auto width = spatial.back();
  const auto height = spatial[spatial.size() - 2];
  const auto depth = is_3d ? spatial[0] : 1;
  const auto max_dimension = is_3d ? 2048 : 16384;
  TORCH_CHECK(width > 0 && height > 0 && depth > 0, "Metal textures require nonempty dimensions with positive sizes");
  TORCH_CHECK(width <= max_dimension && height <= max_dimension && depth <= max_dimension,
              "Metal texture dimensions exceed the supported limit of ",
              max_dimension);
  @autoreleasepool {
    auto* descriptor = [[[MTLTextureDescriptor alloc] init] autorelease];
    descriptor.textureType = is_3d ? MTLTextureType3D : MTLTextureType2D;
    descriptor.pixelFormat = format;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.depth = depth;
    descriptor.usage = (readable ? MTLTextureUsageShaderRead : MTLTextureUsageUnknown) |
        (writable ? MTLTextureUsageShaderWrite : MTLTextureUsageUnknown);
    descriptor.storageMode = MTLStorageModePrivate;
    texture_ = at::mps::newTexture(descriptor);
  }
}

static at::IntArrayRef validateTransfer(const at::Tensor& tensor, int channels) {
  TORCH_CHECK(tensor.is_mps(), "Metal textures require an MPS tensor");
  TORCH_CHECK(tensor.is_contiguous(), "Metal textures require a contiguous tensor");
  TORCH_CHECK(!tensor.is_neg(), "Metal textures require a tensor without a pending negation");
  if (channels == 2 || channels == 4) {
    TORCH_CHECK(tensor.storage_offset() % channels == 0, "Metal copies require a pixel-aligned storage offset");
  }
  return tensor.sizes();
}

MetalTexture::MetalTexture(const at::Tensor& source, bool readable, bool writable, int channels)
    : MetalTexture(validateTransfer(source, channels), source.scalar_type(), readable, writable, channels) {
  copy(source, true);
}

MetalTexture::MetalTexture(const at::Tensor& source, int channels)
    : sizes_(source.sizes().vec()), dtype_(source.scalar_type()), channels_(channels) {
  const auto format = textureFormat(dtype_, channels, source.sizes());
  TORCH_CHECK(source.is_mps(), "Metal texture views require an MPS tensor");
  TORCH_CHECK(source.dim() == (channels == 1 ? 2 : 3) && source.numel() > 0,
              "Metal texture views require a nonempty 2D tensor");
  TORCH_CHECK(channels == 1 || source.stride(2) == 1, "Metal texture views require contiguous channels");
  TORCH_CHECK(!source.is_neg(), "Metal texture views cannot represent a pending negation");
  const auto height = source.size(0);
  const auto width = source.size(1);
  TORCH_CHECK(width <= 16384 && height <= 16384, "Metal texture view dimensions exceed 16384");
  TORCH_CHECK(source.stride(1) == channels && source.stride(0) >= width * channels,
              "Metal texture views require packed column stride and non-overlapping rows");
  storage_ = source.storage();
  id<MTLBuffer> buffer = getMTLBufferStorage(source);
  const auto alignment = [buffer.device minimumLinearTextureAlignmentForPixelFormat:format];
  const NSUInteger offset = source.storage_offset() * source.element_size();
  TORCH_CHECK(source.stride(0) <= buffer.length / source.element_size(), "Metal texture view row pitch exceeds buffer");
  const NSUInteger pitch = source.stride(0) * source.element_size();
  TORCH_CHECK(alignment && offset % alignment == 0 && pitch % alignment == 0,
              "Metal texture view offset and row pitch must be aligned to ",
              alignment,
              " bytes");
  TORCH_CHECK(offset < buffer.length && pitch <= (buffer.length - offset) / height,
              "Metal texture view requires storage for all padded rows");
  @autoreleasepool {
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                    width:width
                                                                   height:height
                                                                mipmapped:NO];
    desc.resourceOptions = buffer.resourceOptions;
    desc.usage = MTLTextureUsageShaderRead;
    texture_ = [buffer newTextureWithDescriptor:desc offset:offset bytesPerRow:pitch];
    TORCH_CHECK(texture_, "Failed to create a Metal texture view from this buffer");
  }
}

id<MTLTexture> MetalTexture::texture() const {
  TORCH_CHECK(!storage_ || storage_->data() == (__bridge const void*)texture_.buffer,
              "Metal texture view backing storage was reallocated");
  return texture_;
}

bool MetalTexture::overlaps(const at::Tensor& tensor) const {
  if (!storage_ || tensor.numel() == 0 || !storage_->is_alias_of(tensor.storage())) {
    return false;
  }
  // The shader receives a raw buffer. Treat strided aliases conservatively.
  if (!tensor.is_contiguous()) {
    return true;
  }
  const auto view = texture();
  const auto start = tensor.storage_offset() * tensor.element_size();
  const auto end = start + tensor.nbytes();
  const auto offset = view.bufferOffset;
  const auto pitch = view.bufferBytesPerRow;
  if (end <= offset || start >= offset + pitch * view.height) {
    return false;
  }
  const auto row = start > offset ? (start - offset) / pitch : 0;
  const auto rowEnd = offset + row * pitch + view.width * channels_ * c10::elementSize(dtype_);
  return start < rowEnd || (row + 1 < view.height && end > offset + (row + 1) * pitch);
}

bool MetalTexture::isWritable() const {
  return texture_.usage & MTLTextureUsageShaderWrite;
}

std::vector<std::string> MetalTexture::usage() const {
  std::vector<std::string> modes;
  if (texture_.usage & MTLTextureUsageShaderRead) {
    modes.emplace_back("read");
  }
  if (isWritable()) {
    modes.emplace_back("write");
  }
  return modes;
}

MetalTexture::~MetalTexture() {
  [texture_ release];
}

void MetalTexture::recordStream() const {
  if (storage_) {
    at::mps::getIMPSAllocator()->recordStream(storage_->data_ptr(), at::mps::getCurrentMPSStream()->unwrap());
  }
}

void MetalTexture::copyFrom(const at::Tensor& source) {
  TORCH_CHECK(!isView(), "Cannot write to a read-only Metal texture view");
  validateTransfer(source, channels_);
  copy(source, true);
}

void MetalTexture::copyTo(const at::Tensor& destination) const {
  validateTransfer(destination, channels_);
  TORCH_CHECK(!storage_ || !storage_->is_alias_of(destination.storage()),
              "Metal texture view and destination must not alias");
  copy(destination, false);
  recordStream();
}

void MetalTexture::copy(const at::Tensor& tensor, bool to_texture) const {
  TORCH_CHECK(tensor.sizes() == sizes(), "Metal texture and tensor shapes must match");
  TORCH_CHECK(tensor.scalar_type() == dtype_, "Metal texture and tensor dtypes must match");
  auto* stream = at::mps::getCurrentMPSStream();
  const auto width = texture().width;
  const auto height = texture_.height;
  const auto depth = texture_.depth;
  const auto bytes_per_row = width * channels_ * tensor.element_size();
  const auto bytes_per_image = texture_.textureType == MTLTextureType3D ? height * bytes_per_row : 0;
  const auto offset = tensor.storage_offset() * tensor.element_size();
  id<MTLBuffer> buffer = getMTLBufferStorage(tensor);
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      stream->endKernelCoalescing();
      id<MTLBlitCommandEncoder> encoder = [stream->commandBuffer() blitCommandEncoder];
      if (to_texture) {
        [encoder copyFromBuffer:buffer
                   sourceOffset:offset
              sourceBytesPerRow:bytes_per_row
            sourceBytesPerImage:bytes_per_image
                     sourceSize:MTLSizeMake(width, height, depth)
                      toTexture:texture_
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
      } else {
        [encoder copyFromTexture:texture_
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(width, height, depth)
                            toBuffer:buffer
                   destinationOffset:offset
              destinationBytesPerRow:bytes_per_row
            destinationBytesPerImage:bytes_per_image];
      }
      [encoder endEncoding];
      stream->markWorkEncoded();
    }
  });
}

} // namespace at::native::mps
