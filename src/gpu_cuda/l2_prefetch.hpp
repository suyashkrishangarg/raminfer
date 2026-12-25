#pragma once
// Streams the weights a decode step needs next into the GPU's L2 cache while the current matrix is still being
// multiplied. One token's GEMVs run one after the other with small kernels between them; without this the memory bus
// is idle in those gaps and at the start and end of every GEMV. The prefetch is a side branch of the CUDA graph: it
// changes no result. How much helps depends on the GPU (number of SMs, L2 size) and the model, so the settings are
// timed on the first few dozen real tokens and the fastest is kept; "off" is one of them.

#include "gpu_cuda/cuda_backend.hpp"

#include <unordered_map>
#include <vector>

namespace winfer::cuda {

class L2Prefetch {
public:
    void init(CudaBackend& be);
    void shutdown();

    // Around the recording of graph `slot` (one-token steps only). The first recording of a slot only notes the order
    // of its weights.
    void begin(uint32_t slot);
    // Just before the GEMV over these weights is launched.
    void next(CUdeviceptr w, uint64_t bytes);
    // Joins the side branch; false: the recorded graph cannot be used.
    bool end();
    // Turns it off for good after a failure; false if it was off already.
    bool disable();
    // The graph of `slot` was recorded with other settings than the current ones: record it again.
    bool stale(uint32_t slot) const;
    // Time of one step run with the current graph of `slot`.
    void sample(uint32_t slot, double ms);

private:
    struct Setting {
        uint32_t blocks = 0; // of 256 threads, spread over the SMs; 0 = off
        uint64_t bytes = 0;  // at most this much of the next matrix
        bool operator==(const Setting&) const = default;
    };
    struct Weight {
        CUdeviceptr ptr = 0;
        uint64_t bytes = 0;
    };
    struct Slot {
        std::vector<Weight> order;
        Setting built;
    };
    Setting want() const { return pos_ < trials_.size() ? trials_[pos_] : best_; }
    void restart();
    void finish_trial();

    CudaBackend* be_ = nullptr;
    const DriverApi* api_ = nullptr;
    CUfunction fn_ = nullptr;
    CUstream stream_ = nullptr;
    CUevent event_ = nullptr;
    bool on_ = false, verbose_ = false;

    std::unordered_map<uint32_t, Slot> slots_;
    Slot* rec_ = nullptr; // being recorded
    bool rec_first_ = false, used_ = false, failed_ = false;
    size_t at_ = 0;

    std::vector<Setting> trials_;
    size_t pos_ = 0;
    int stage_ = 0;
    uint32_t tune_slot_ = UINT32_MAX;
    int seen_ = 0;
    double trial_ms_ = 0.0, best_ms_ = 0.0;
    Setting best_;
};

} // namespace winfer::cuda
