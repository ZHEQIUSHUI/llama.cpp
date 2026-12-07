// x86 link stubs for the AXCL skeleton.  They let the host build configure and compile the full ggml-axera target
// without an aarch64 AXCL library; nothing here is used on a board.  Build with GGML_AXERA_AXCL_LIB_DIR and
// GGML_AXERA_AXCL_STUBS=OFF to link the real SDK.
#include <axcl.h>
#include <axcl_rt.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" {

axclError axclInit(const char *) { return AXCL_SUCC; }
axclError axclFinalize(void) { return AXCL_SUCC; }
axclError axclrtSetDevice(int32_t) { return AXCL_SUCC; }
axclError axclrtResetDevice(int32_t) { return AXCL_SUCC; }
axclError axclrtCreateContext(axclrtContext * context, int32_t) {
    if (context) *context = (axclrtContext) (uintptr_t) 1;
    return AXCL_SUCC;
}
axclError axclrtDestroyContext(axclrtContext) { return AXCL_SUCC; }
axclError axclrtSetCurrentContext(axclrtContext) { return AXCL_SUCC; }
axclError axclrtCreateStream(axclrtStream * stream) {
    if (stream) *stream = (axclrtStream) (uintptr_t) 2;
    return AXCL_SUCC;
}
axclError axclrtDestroyStream(axclrtStream) { return AXCL_SUCC; }
axclError axclrtSynchronizeStream(axclrtStream) { return AXCL_SUCC; }

axclError axclrtEngineInit(axclrtEngineVNpuKind) { return AXCL_SUCC; }
axclError axclrtEngineFinalize(void) { return AXCL_SUCC; }
axclError axclrtEngineLoadFromMem(const void *, uint64_t, uint64_t * modelId) {
    if (modelId) *modelId = 7;
    return AXCL_SUCC;
}
axclError axclrtEngineUnload(uint64_t) { return AXCL_SUCC; }
axclError axclrtEngineCreateContext(uint64_t, uint64_t * contextId) {
    if (contextId) *contextId = 8;
    return AXCL_SUCC;
}
axclError axclrtEngineGetIOInfo(uint64_t, axclrtEngineIOInfo * info) {
    if (info) *info = (axclrtEngineIOInfo) (uintptr_t) 9;
    return AXCL_SUCC;
}
axclError axclrtEngineDestroyIOInfo(axclrtEngineIOInfo) { return AXCL_SUCC; }
uint32_t  axclrtEngineGetNumInputs(axclrtEngineIOInfo) { return 0; }
uint32_t  axclrtEngineGetNumOutputs(axclrtEngineIOInfo) { return 0; }
uint64_t  axclrtEngineGetInputSizeByIndex(axclrtEngineIOInfo, uint32_t, uint32_t index) { return 0; }
uint64_t  axclrtEngineGetOutputSizeByIndex(axclrtEngineIOInfo, uint32_t, uint32_t index) { return 0; }
const char * axclrtEngineGetInputNameByIndex(axclrtEngineIOInfo, uint32_t) { return ""; }
const char * axclrtEngineGetOutputNameByIndex(axclrtEngineIOInfo, uint32_t) { return ""; }
axclError axclrtEngineGetInputDims(axclrtEngineIOInfo, uint32_t, uint32_t, axclrtEngineIODims * dims) {
    if (dims) {
        dims->dimCount = 0;
    }
    return AXCL_SUCC;
}
axclError axclrtEngineGetOutputDims(axclrtEngineIOInfo, uint32_t, uint32_t, axclrtEngineIODims * dims) {
    if (dims) {
        dims->dimCount = 0;
    }
    return AXCL_SUCC;
}
axclError axclrtEngineGetInputDataType(axclrtEngineIOInfo, uint32_t, AX_ENGINE_DATA_TYPE_T * type) {
    if (type) *type = AX_ENGINE_DT_UNKNOWN;
    return AXCL_SUCC;
}
axclError axclrtEngineGetOutputDataType(axclrtEngineIOInfo, uint32_t, AX_ENGINE_DATA_TYPE_T * type) {
    if (type) *type = AX_ENGINE_DT_UNKNOWN;
    return AXCL_SUCC;
}
axclError axclrtEngineCreateIO(axclrtEngineIOInfo, axclrtEngineIO * io) {
    if (io) *io = (axclrtEngineIO) (uintptr_t) 10;
    return AXCL_SUCC;
}
axclError axclrtEngineDestroyIO(axclrtEngineIO) { return AXCL_SUCC; }
axclError axclrtEngineSetInputBufferByIndex(axclrtEngineIO, uint32_t, const void *, uint64_t) { return AXCL_SUCC; }
axclError axclrtEngineSetOutputBufferByIndex(axclrtEngineIO, uint32_t, const void *, uint64_t) { return AXCL_SUCC; }
axclError axclrtEngineSetAffinity(uint64_t, axclrtEngineSet) { return AXCL_SUCC; }
axclError axclrtEngineGetAffinity(uint64_t, axclrtEngineSet * set) {
    if (set) *set = 0;
    return AXCL_SUCC;
}
axclError axclrtEngineExecute(uint64_t, uint64_t, uint32_t, axclrtEngineIO) { return AXCL_SUCC; }

axclError axclrtMalloc(void ** ptr, size_t size, axclrtMemMallocPolicy) {
    if (!ptr) return AXCL_ERR_RT_ILLEGAL_PARAM;
    *ptr = std::malloc(size ? size : 1);
    return *ptr ? AXCL_SUCC : AXCL_ERR_RT_NO_MEMORY;
}
axclError axclrtMallocCached(void ** ptr, size_t size, axclrtMemMallocPolicy policy) {
    return axclrtMalloc(ptr, size, policy);
}
axclError axclrtFree(void * ptr) {
    std::free(ptr);
    return AXCL_SUCC;
}
axclError axclrtMemcpy(void * dst, const void * src, size_t bytes, axclrtMemcpyKind) {
    if (dst && src && bytes) std::memcpy(dst, src, bytes);
    return AXCL_SUCC;
}
axclError axclrtMemcpyAsync(void * dst, const void * src, size_t bytes, axclrtMemcpyKind kind, axclrtStream) {
    return axclrtMemcpy(dst, src, bytes, kind);
}
axclError axclrtMemset(void * dst, uint8_t value, size_t bytes) {
    if (dst && bytes) std::memset(dst, value, bytes);
    return AXCL_SUCC;
}
const char * axclrtGetErrorString(axclError) { return "AXCL x86 stub"; }

}  // extern "C"
