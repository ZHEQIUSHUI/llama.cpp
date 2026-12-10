// Phase accounting for the PLE n-gram gather.  The three timers used to
// disagree across modes because MADV_WILLNEED lived inside the hash loop and
// the demand faults happened in the convert loop.  This helper keeps the
// contract explicit: hash is pure CPU hashing, pages owns every deliberate
// page-management syscall, and convert owns the row read plus any demand
// faults that were not prefetched.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <sys/resource.h>

namespace axera {
namespace qwen4exp_ngram {

// ru_minflt counts the process's minor faults.  The host pool runs the rows
// concurrently, so a phase delta can include a few faults from a neighbouring
// phase; the trace is still the right order of magnitude and, more importantly,
// shows whether the cost moved between phases.
inline long minor_faults() {
    struct rusage ru;
    return getrusage(RUSAGE_SELF, &ru) == 0 ? (long) ru.ru_minflt : -1;
}

struct phase_probe {
    std::chrono::steady_clock::time_point t0{};
    long                                  f0 = -1;

    void start() {
        t0 = std::chrono::steady_clock::now();
        f0 = minor_faults();
    }
    double ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    long faults() const {
        const long f = minor_faults();
        return f >= 0 && f0 >= 0 ? f - f0 : -1;
    }
};

// When the pages phase prefetches, it pays the faults.  In the demand path the
// convert phase pays them.  Print the owner in the trace so a log reader never
// has to infer it from the mode.
inline const char * fault_owner(bool populate, bool willneed) {
    return (populate || willneed) ? "host_ngram_pages" : "host_ngram_convert";
}

}  // namespace qwen4exp_ngram
}  // namespace axera
