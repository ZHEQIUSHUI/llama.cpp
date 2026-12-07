// ggml-axera runtime interface: the only place outside the backend implementation files that names device memory or
// an SDK operation.  The native backend maps every call to AX_SYS/AX_ENGINE exactly as the adapter did before; the AXCL
// backend keeps device memory opaque and exposes a host shadow through map().
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace axera {
namespace rt {

// Dtype values are the engine's enum values.  io_meta carries the numeric value so model adapters do not need an SDK
// header.
constexpr int dtype_uint8   = 1;
constexpr int dtype_float32 = 3;
constexpr int dtype_bfloat16 = 9;

// A contiguous device allocation.  host is always CPU-accessible: native CMM's VA, or the AXCL shadow allocation.
// dev is the backend's device handle; for native it is host.  phy is meaningful only for native.
struct memory {
    void * host   = nullptr;
    void * dev    = nullptr;
    uint64_t phy  = 0;
    size_t   size = 0;
    bool     cached = true;
    bool     owned  = true;
    bool     shadow = false;  // host is a staging copy, not the device memory itself
};

struct io_meta {
    std::string          pName;
    uint64_t             nSize = 0;
    int                  eDataType = 0;
    int                  eLayout = 0;
    uint32_t             nShapeSize = 0;
    std::array<int64_t, 8> pShape{};
    bool                 hasStride = false;
    std::array<int32_t, 8> pStride{};
};

struct io_info {
    uint32_t              nInputSize = 0;
    uint32_t              nOutputSize = 0;
    std::vector<io_meta>  pInputs;
    std::vector<io_meta>  pOutputs;
};

// The adapter-facing replacement for AX_ENGINE_IO_BUFFER_T.  nSize keeps the native engine's 32-bit field (0 asks the
// engine to use the model's IO size); bytes is the full size and is what AXCL binds.
struct io_buffer {
    uint64_t       phyAddr = 0;
    void *         pVirAddr = nullptr;  // host view: native CMM VA or AXCL shadow
    uint32_t       nSize = 0;
    uint64_t       bytes = 0;
    void *         pDevAddr = nullptr;  // device token/address for the backend (native leaves it null)
    const memory * owner = nullptr;
    size_t         offset = 0;
};

struct io_set {
    io_buffer * pInputs = nullptr;
    uint32_t    nInputSize = 0;
    io_buffer * pOutputs = nullptr;
    uint32_t    nOutputSize = 0;
};

using kernel_handle = void *;

// process lifecycle
bool init();
void shutdown();
const char * backend_name();
bool copy_backend();  // true when map() is a shadow and sync_* actually copy

// device memory
bool alloc(memory * out, size_t bytes, size_t alignment, bool cached, const char * tag);
void free(memory * mem);

// host access primitives
void * map(const memory & mem, size_t offset = 0);
void   sync_to_device(const memory & mem, size_t offset, size_t bytes);
void   sync_from_device(const memory & mem, size_t offset, size_t bytes);
void   copy_d2d(const memory & dst, size_t dst_offset, const memory & src, size_t src_offset, size_t bytes);
void   fill(const memory & mem, size_t offset, size_t bytes, int value);

// engine
kernel_handle load_from_mem(const void * model, size_t bytes);
void          destroy(kernel_handle handle);
bool          create_context(kernel_handle handle);
bool          get_io_info(kernel_handle handle, io_info * out);
bool          set_affinity(kernel_handle handle, uint32_t mask);
bool          get_affinity(kernel_handle handle, uint32_t * mask);
int           run_sync(kernel_handle handle, const io_set & io);

// asynchronous native batches; the AXCL backend reports false and runs synchronously
bool async_enabled();
struct async_batch;
async_batch * async_batch_new();
void          async_batch_delete(async_batch * batch);
// true: the call was queued and runs asynchronously; false: this kernel refused the runtime's async API and the
// caller must run it synchronously (after waiting for any queued calls).
bool          async_batch_add(async_batch * batch, kernel_handle handle, const char * role, const io_set & io,
                              const char * what);
void          async_batch_wait(async_batch * batch);
size_t        async_batch_size(const async_batch * batch);

}  // namespace rt
}  // namespace axera

// The adapter sources use these names unqualified.  They are backend-neutral: no SDK type crosses this boundary.
using axera_io_buffer     = axera::rt::io_buffer;
using axera_io_set        = axera::rt::io_set;
using axera_io_meta       = axera::rt::io_meta;
using axera_io_info       = axera::rt::io_info;
using axera_kernel_handle = axera::rt::kernel_handle;

// engine dtype values without an SDK header
constexpr int axera_dtype_uint8   = axera::rt::dtype_uint8;
constexpr int axera_dtype_float32 = axera::rt::dtype_float32;
constexpr int axera_dtype_bfloat16 = axera::rt::dtype_bfloat16;
