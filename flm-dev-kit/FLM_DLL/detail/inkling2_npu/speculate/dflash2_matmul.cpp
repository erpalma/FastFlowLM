// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_matmul.cpp
/// \brief see dflash2_matmul.hpp
///
/// Layout per matrix: 16 channels (core (c % 8, 3 + c / 8)), each with the same number of 16-row pairs (rows past N are zero
/// blocks). Per channel the weights BO holds one stream per K slice (K <= 3072 each): the task's header + x (the kernel
/// reads x from the stream; the host rewrites it every run, one copy per channel) and then the slice's units, [pair][column
/// block]; one BD per channel feeds all of it. The io BO takes the y units: per slice, per pair, two 96-float units whose
/// first 64 floats are [row 8][token 8].
#include "dflash2_matmul.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace dflash2 {
namespace {
constexpr int UNIT = 4736, X_OFF = 128, YU = 96, NCH = 16, OP_GEMMB = 11, KMAX = 3072;
constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
npu_it_channel chn(int r) { return r ? it_channel_1 : it_channel_0; }
uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

// A run that does not complete leaves cores stalled; tearing its hw context down right away can wedge amdxdna
ert_cmd_state wait_run(xrt::run& run, int ms) {
    ert_cmd_state st = ERT_CMD_STATE_TIMEOUT;
    try { st = run.wait(std::chrono::milliseconds(ms)); } catch (const std::exception& e) { std::fprintf(stderr, "dflash2 npu: wait: %s\n", e.what()); }
    if (st != ERT_CMD_STATE_COMPLETED) {
        if (FILE* f = std::getenv("INKLING2_SUSPECT_FILE") ? std::fopen(std::getenv("INKLING2_SUSPECT_FILE"), "w") : nullptr) {
            std::fprintf(f, "dflash2 npu run state %d\n", (int)st);
            std::fclose(f);
        }
        std::fprintf(stderr, "dflash2 npu: RUN DID NOT COMPLETE (state %d): holding the context 90 s\n", (int)st);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        try { st = run.wait(std::chrono::milliseconds(1)); } catch (...) {}
    }
    return st;
}

struct matrix {
    std::vector<npu_matmul::part> parts;
    int N = 0, K = 0, nsl = 0, ks = 0, ncb = 0, npc = 0, hdr = 0;   // slices, K per slice, column blocks per slice, pairs per channel, header units
    size_t off = 0;           // in the weights BO (bytes)
    size_t ch_bytes = 0;      // per channel
    size_t y_units = 0;       // per channel (y units of YU floats)
};
}  // namespace

struct npu_matmul::impl {
    npu_xclbin_manager* npu;
    npu_xclbin_manager* mgr_unused = nullptr;
    npu_app_manager* am = nullptr;
    npu_app app;
    std::vector<matrix> m;
    buffer<uint8_t> io, wt;
    size_t wt_bytes = 0, io_bytes = 0;
    bool committed = false;
    double t_pre = 0, t_seq = 0, t_dev = 0;
    double secs = 0, wbytes = 0;
    long long nruns = 0;
};

npu_matmul::npu_matmul(npu_xclbin_manager* npu, const std::string& xclbin) : p_(new impl) {
    p_->npu = npu;
    p_->am = npu->register_xclbin(xclbin);
    p_->app = p_->am->create_app();
}
npu_matmul::~npu_matmul() = default;
double npu_matmul::seconds() const { return p_->secs; }
long long npu_matmul::runs() const { return p_->nruns; }
double npu_matmul::seconds_prep() const { return p_->t_pre; }
double npu_matmul::seconds_seq() const { return p_->t_seq; }
double npu_matmul::seconds_dev() const { return p_->t_dev; }
double npu_matmul::weight_bytes() const { return p_->wbytes; }

int npu_matmul::add(const std::vector<part>& parts, int K) {
    impl& s = *p_;
    if (s.committed) throw std::runtime_error("dflash2 npu: add after commit");
    if (K % 256) throw std::runtime_error("dflash2 npu: K must be a multiple of 256");
    matrix mx;
    mx.parts = parts;
    mx.K = K;
    for (auto& p : parts) mx.N += p.N;
    mx.nsl = (K + KMAX - 1) / KMAX;
    if (K % mx.nsl || (K / mx.nsl) % 256) throw std::runtime_error("dflash2 npu: K does not split into 256-column slices");
    mx.ks = K / mx.nsl;
    mx.ncb = mx.ks / 256;
    mx.hdr = (X_OFF + mx.ks * 16 + UNIT - 1) / UNIT;
    const int pairs = (mx.N + 15) / 16;
    mx.npc = (pairs + NCH - 1) / NCH;
    mx.ch_bytes = (size_t)mx.nsl * ((size_t)mx.hdr + (size_t)mx.npc * mx.ncb) * UNIT;
    mx.y_units = (size_t)mx.nsl * mx.npc * 2;
    mx.off = s.wt_bytes;
    s.wt_bytes += mx.ch_bytes * NCH;
    s.io_bytes = std::max(s.io_bytes, mx.y_units * YU * 4 * NCH);
    s.m.push_back(std::move(mx));
    return (int)s.m.size() - 1;
}

void npu_matmul::commit() {
    impl& s = *p_;
    s.io = s.app.create_bo_buffer<uint8_t>(s.io_bytes);
    s.wt = s.app.create_bo_buffer<uint8_t>(s.wt_bytes);
    std::memset(s.wt.data(), 0, s.wt_bytes);
    for (auto& mx : s.m) {
        const int kb = mx.K / 8;
        // row r of the matrix -> its part and row there
        std::vector<std::pair<const uint8_t*, int>> rowmap;
        rowmap.reserve(mx.N);
        for (auto& p : mx.parts)
            for (int r = 0; r < p.N; r++) rowmap.push_back({p.data + (size_t)r * kb * 9, r});
#pragma omp parallel for schedule(static)
        for (int c = 0; c < NCH; c++) {
            uint8_t* ch = s.wt.data() + mx.off + (size_t)c * mx.ch_bytes;
            for (int sl = 0; sl < mx.nsl; sl++) {
                uint8_t* sp = ch + (size_t)sl * ((size_t)mx.hdr + (size_t)mx.npc * mx.ncb) * UNIT;
                int32_t* h = (int32_t*)sp;
                h[0] = OP_GEMMB; h[1] = mx.npc; h[2] = mx.ncb; h[3] = 1;
                uint8_t* u = sp + (size_t)mx.hdr * UNIT;
                for (int g = 0; g < mx.npc; g++)
                    for (int cb = 0; cb < mx.ncb; cb++, u += UNIT)
                        for (int kt = 0; kt < 32; kt++)
                            for (int half = 0; half < 2; half++)
                                for (int r8 = 0; r8 < 8; r8++) {
                                    const int row = (c * mx.npc + g) * 16 + half * 8 + r8;
                                    uint8_t* d = u + kt * 144 + half * 72 + r8 * 9;
                                    if (row < mx.N) std::memcpy(d, rowmap[row].first + ((size_t)sl * mx.ks / 8 + (size_t)cb * 32 + kt) * 9, 9);
                                }
            }
        }
    }
    s.wt.sync_to_device();
    s.committed = true;
}

void npu_matmul::run(int id, const float* X, int T, float* Y, int ldy) {
    impl& s = *p_;
    const matrix& mx = s.m.at(id);
    if (T < 1 || T > 8) throw std::runtime_error("dflash2 npu: T must be 1 .. 8");
    const auto t0 = std::chrono::steady_clock::now();
    // x -> [64-column chunk][token 8][64] bf16 in every channel's header of every slice
    std::vector<uint16_t> xs((size_t)mx.ks * 8);
    for (int sl = 0; sl < mx.nsl; sl++) {
        std::fill(xs.begin(), xs.end(), (uint16_t)0);
        for (int t = 0; t < T; t++)
            for (int k = 0; k < mx.ks; k++) xs[((size_t)(k / 64) * 8 + t) * 64 + k % 64] = f2bf(X[(size_t)t * mx.K + (size_t)sl * mx.ks + k]);
        for (int c = 0; c < NCH; c++) {
            const size_t at = mx.off + (size_t)c * mx.ch_bytes + (size_t)sl * ((size_t)mx.hdr + (size_t)mx.npc * mx.ncb) * UNIT + X_OFF;
            std::memcpy(s.wt.data() + at, xs.data(), xs.size() * 2);
            s.wt.sync_range_to_device_exact(at, xs.size() * 2);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    npu_sequence* seq = s.app.seq();
    seq->clear_cmds();
    for (int c = 0; c < NCH; c++) {
        const int col = c % 8, r = c / 8;
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.y_units * YU)}, {1, 1, 1, (uint32_t)(mx.y_units * YU)}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)(mx.off + (size_t)c * mx.ch_bytes)}, {1, 1, 1, (uint32_t)mx.ch_bytes}, {0, 0, 0, 1});
    }
    for (int c = 0; c < NCH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
    seq->cmds2seq();
    const auto t2 = std::chrono::steady_clock::now();
    xrt::run run = s.app.create_run(s.io, s.wt);
    run.start();
    if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("dflash2 npu: run did not complete");
    s.io.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, mx.y_units * YU * 4 * NCH, 0);
    // y: [channel][slice][pair][half] units, [row 8][token 8]; partial sums over the slices
    const auto t3 = std::chrono::steady_clock::now();
    s.t_pre += std::chrono::duration<double>(t1 - t0).count();
    s.t_seq += std::chrono::duration<double>(t2 - t1).count();
    s.t_dev += std::chrono::duration<double>(t3 - t2).count();
    const float* y = (const float*)s.io.data();
    for (int t = 0; t < T; t++) std::memset(Y + (size_t)t * ldy, 0, (size_t)mx.N * 4);
    for (int c = 0; c < NCH; c++)
        for (int sl = 0; sl < mx.nsl; sl++)
            for (int g = 0; g < mx.npc; g++)
                for (int half = 0; half < 2; half++) {
                    const float* u = y + ((size_t)c * mx.y_units + ((size_t)sl * mx.npc + g) * 2 + half) * YU;
                    for (int r = 0; r < 8; r++) {
                        const int row = (c * mx.npc + g) * 16 + half * 8 + r;
                        if (row >= mx.N) continue;
                        for (int t = 0; t < T; t++) Y[(size_t)t * ldy + row] += u[8 * r + t];
                    }
                }
    s.secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s.nruns++;
    s.wbytes += (double)mx.ch_bytes * NCH;
}

}  // namespace dflash2
