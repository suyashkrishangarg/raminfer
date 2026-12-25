#include "gpu_cuda/l2_prefetch.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace winfer::cuda {
namespace {
constexpr uint32_t kChunk = 4096;             // l2_prefetch in matmul.cu
constexpr int kSkip = 2, kSamples = 6;        // steps ignored after a new graph, steps timed
constexpr double kMinGain = 0.995;            // a setting has to be this much faster to replace a simpler one
}

void L2Prefetch::init(CudaBackend& be) {
    shutdown();
    be_ = &be;
    api_ = be.api();
    const char* e = std::getenv("RI_CUDA_NO_L2_PREFETCH");
    auto f = be.function("l2_prefetch");
    if ((e && e[0] == '1') || !f || !api_->cuStreamWaitEvent || be.info().l2_bytes < (2ull << 20) || be.info().sm_count < 2) return;
    fn_ = *f;
    if (api_->cuStreamCreate(&stream_, 0) != CUDA_SUCCESS) { stream_ = nullptr; return; }
    if (api_->cuEventCreate(&event_, 2 /* no timing */) != CUDA_SUCCESS) { event_ = nullptr; return; }
    verbose_ = std::getenv("RI_CUDA_L2_VERBOSE") != nullptr;
    on_ = true;
    restart();
    // RI_CUDA_L2_PREFETCH=<blocks>,<MB>: this setting, no tuning.
    unsigned b = 0;
    double mb = 0;
    if (const char* s = std::getenv("RI_CUDA_L2_PREFETCH"); s && std::sscanf(s, "%u,%lf", &b, &mb) == 2) {
        trials_.clear();
        best_ = {b, static_cast<uint64_t>(mb * 1e6)};
    }
}

void L2Prefetch::shutdown() {
    if (api_ && stream_) api_->cuStreamDestroy(stream_);
    if (api_ && event_) api_->cuEventDestroy(event_);
    stream_ = nullptr;
    event_ = nullptr;
    on_ = false;
    slots_.clear();
    rec_ = nullptr;
}

void L2Prefetch::restart() {
    const uint32_t sm = static_cast<uint32_t>(be_->info().sm_count);
    trials_ = {Setting{}, Setting{(std::max)(1u, sm * 2u / 3u), be_->info().l2_bytes / 2}};
    pos_ = 0;
    stage_ = 0;
    seen_ = 0;
    best_ms_ = 0.0;
    best_ = {};
    tune_slot_ = UINT32_MAX;
}

void L2Prefetch::begin(uint32_t slot) {
    if (!on_) return;
    rec_ = &slots_[slot];
    rec_first_ = rec_->order.empty();
    rec_->built = rec_first_ ? Setting{} : want();
    at_ = 0;
    used_ = failed_ = false;
}

void L2Prefetch::next(CUdeviceptr w, uint64_t bytes) {
    if (!rec_) return;
    if (rec_first_) { rec_->order.push_back({w, bytes}); return; }
    const size_t i = ++at_;
    if (rec_->built.blocks == 0 || i >= rec_->order.size() || rec_->order[i - 1].ptr != w) return;
    const Weight& n = rec_->order[i];
    const uint32_t all = static_cast<uint32_t>(n.bytes / kChunk);
    uint32_t count = static_cast<uint32_t>((std::min<uint64_t>)(all, rec_->built.bytes / kChunk));
    if (count == 0) return;
    // Spread over the whole matrix, so the GEMV finds cached parts until its end.
    uint64_t step = uint64_t(all) * kChunk / count / 32u * 32u;
    if (api_->cuEventRecord(event_, be_->stream()) != CUDA_SUCCESS || api_->cuStreamWaitEvent(stream_, event_, 0) != CUDA_SUCCESS) {
        failed_ = true;
        return;
    }
    CUdeviceptr p = n.ptr;
    void* args[] = {&p, &count, &step};
    if (api_->cuLaunchKernel(fn_, (std::min)(rec_->built.blocks, (count + 1u) / 2u), 1, 1, 256, 1, 1, 0, stream_, args, nullptr) != CUDA_SUCCESS)
        failed_ = true;
    used_ = true;
}

bool L2Prefetch::end() {
    if (!rec_) return true;
    rec_ = nullptr;
    if (!used_) return !failed_;
    // A capture may only end once every stream in it has joined.
    return api_->cuEventRecord(event_, stream_) == CUDA_SUCCESS && api_->cuStreamWaitEvent(be_->stream(), event_, 0) == CUDA_SUCCESS && !failed_;
}

bool L2Prefetch::disable() {
    const bool was = on_;
    on_ = false;
    rec_ = nullptr;
    return was;
}

bool L2Prefetch::stale(uint32_t slot) const {
    if (!on_) return false;
    const auto it = slots_.find(slot);
    return it != slots_.end() && !it->second.order.empty() && !(it->second.built == want());
}

void L2Prefetch::sample(uint32_t slot, double ms) {
    if (!on_ || pos_ >= trials_.size()) return;
    if (slot != tune_slot_) { // another kind of step: its times do not compare
        restart();
        tune_slot_ = slot;
        if (stale(slot)) return;
    }
    if (++seen_ <= kSkip) return;
    trial_ms_ = seen_ == kSkip + 1 ? ms : (std::min)(trial_ms_, ms);
    if (seen_ >= kSkip + kSamples) finish_trial();
}

void L2Prefetch::finish_trial() {
    const Setting s = trials_[pos_];
    if (verbose_) std::fprintf(stderr, "[l2 prefetch] %u blocks, %.0f MB: %.3f ms\n", s.blocks, s.bytes / 1e6, trial_ms_);
    if (best_ms_ == 0.0 || trial_ms_ < best_ms_ * kMinGain) { best_ms_ = trial_ms_; best_ = s; }
    seen_ = 0;
    if (++pos_ < trials_.size()) return;
    // Then around the best setting so far: the number of blocks, then the size.
    const uint32_t sm = static_cast<uint32_t>(be_->info().sm_count);
    const uint64_t l2 = be_->info().l2_bytes;
    trials_.clear();
    pos_ = 0;
    if (stage_ == 0 && best_.blocks) trials_ = {{(std::max)(1u, sm * 5u / 6u), best_.bytes}, {(std::max)(1u, sm / 2u), best_.bytes}};
    else if (stage_ == 0) trials_ = {{(std::max)(1u, sm / 4u), l2 / 8}};
    else if (stage_ == 1 && best_.blocks) trials_ = {{best_.blocks, l2 * 3 / 4}, {best_.blocks, l2 / 4}};
    ++stage_;
    if (trials_.empty() && verbose_) std::fprintf(stderr, "[l2 prefetch] kept %u blocks, %.0f MB\n", best_.blocks, best_.bytes / 1e6);
}

} // namespace winfer::cuda
