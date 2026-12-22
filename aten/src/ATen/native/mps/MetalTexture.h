#pragma once

#include <c10/core/ScalarType.h>
#include <c10/core/Storage.h>
#include <c10/util/ArrayRef.h>
#include <array>
#include <optional>
#include <string>
#include <vector>

#ifdef __OBJC__
C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wdeprecated-declarations")
#include <Metal/Metal.h>
C10_DIAGNOSTIC_POP()
using MTLSamplerState_t = id<MTLSamplerState>;
using MTLTexture_t = id<MTLTexture>;
#else
using MTLSamplerState_t = void*;
using MTLTexture_t = void*;
#endif

namespace at {
class Tensor;
}

namespace at::native::mps {

class TORCH_API MetalSampler {
 public:
  MetalSampler(
      const std::string& filter,
      const std::array<std::string, 3>& modes,
      bool normalized);
  ~MetalSampler();
  MetalSampler(const MetalSampler&) = delete;
  MetalSampler& operator=(const MetalSampler&) = delete;

  MTLSamplerState_t state() const {
    return state_;
  }

 private:
  MTLSamplerState_t state_ = nullptr;
};

class TORCH_API MetalTexture {
 public:
  MetalTexture(
      at::IntArrayRef shape,
      at::ScalarType dtype,
      bool readable,
      bool writable,
      int channels);
  MetalTexture(
      const at::Tensor& source,
      bool readable,
      bool writable,
      int channels);
  MetalTexture(const at::Tensor& source, int channels);
  ~MetalTexture();
  MetalTexture(const MetalTexture&) = delete;
  MetalTexture& operator=(const MetalTexture&) = delete;

  at::IntArrayRef sizes() const {
    return sizes_;
  }
  at::ScalarType scalarType() const {
    return dtype_;
  }
  std::vector<std::string> usage() const;
  int channels() const {
    return channels_;
  }
  bool isWritable() const;
  bool overlaps(const at::Tensor& tensor) const;
  bool isView() const {
    return storage_.has_value();
  }
  void recordStream() const;
  void copyFrom(const at::Tensor& source);
  void copyTo(const at::Tensor& destination) const;

#ifdef __OBJC__
  id<MTLTexture> texture() const;
#endif

 private:
  void copy(const at::Tensor& tensor, bool to_texture) const;

  std::optional<c10::Storage> storage_;
  MTLTexture_t texture_ = nullptr;
  std::vector<int64_t> sizes_;
  at::ScalarType dtype_;
  int channels_;
};

} // namespace at::native::mps
