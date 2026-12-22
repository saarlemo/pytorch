#pragma once

#import <Metal/Metal.h>

namespace at::mps {

// Returns an owned texture charged against the same driver limit as MPS
// buffers.
id<MTLTexture> newTexture(MTLTextureDescriptor* descriptor);

} // namespace at::mps
