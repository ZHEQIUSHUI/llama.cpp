#include "qwen4exp_ngram.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

using axera::qwen4exp_ngram::fault_owner;
using axera::qwen4exp_ngram::minor_faults;
using axera::qwen4exp_ngram::phase_probe;

static void expect(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

int main() {
    // The accounting contract: an explicit prefetch owns the faults, while
    // the demand path leaves them in convert.  This is what the board A/B
    // comparison relies on.
    expect(std::string(fault_owner(true, false)) == "host_ngram_pages",
           "populate should own the page faults");
    expect(std::string(fault_owner(false, true)) == "host_ngram_pages",
           "willneed should own the page faults");
    expect(std::string(fault_owner(false, false)) == "host_ngram_convert",
           "demand faulting should be charged to convert");

    // phase_probe measures both wall time and the minor-fault delta.
    phase_probe warm;
    warm.start();
    const long f0 = minor_faults();
    expect(f0 >= 0, "getrusage(RUSAGE_SELF) failed");

    constexpr size_t LEN = 32u << 20;
    void * p = mmap(nullptr, LEN, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    expect(p != MAP_FAILED, "mmap for the fault probe failed");
    phase_probe touch;
    touch.start();
    volatile char * q = (volatile char *) p;
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    for (size_t off = 0; off < LEN; off += pg) {
        q[off] = (char) 1;
    }
    const double touch_ms = touch.ms();
    const long   touch_faults = touch.faults();
    munmap(p, LEN);
    expect(touch_ms >= 0.0, "negative wall time");
    expect(touch_faults > 1000, "touching 32 MiB did not produce minor faults");

    // The probe must not include a fault that happened before start().
    phase_probe idle;
    idle.start();
    const long idle_faults = idle.faults();
    expect(idle_faults >= 0 && idle_faults < 1000, "idle phase reported a large fault delta");

    std::printf("ok: ngram phase fault ownership, wall time and minor-fault deltas\n");
    return 0;
}
