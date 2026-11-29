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
#include <map>
#include <array>
#include "dflash2_matmul.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <omp.h>

namespace dflash2 {
namespace {
constexpr int UNIT = 4736, X_OFF = 128, YU = 96, NCH = 16, OP_GEMMB = 11, OP_ATTN = 13, KMAX = 3072;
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

// bfp16ebs8 block of 8 values: exponent byte, 8 int8 mantissas (value = q 2^(e - 133)); e < 6 is a zero block
void enc8(const float* v, uint8_t* blk) {
    float mx = 0;
    for (int i = 0; i < 8; i++) mx = std::max(mx, std::fabs(v[i]));
    uint32_t bits;
    std::memcpy(&bits, &mx, 4);
    const int e = (int)((bits >> 23) & 0xff);
    if (mx == 0 || e < 6) { std::memset(blk, 0, 9); return; }
    blk[0] = (uint8_t)e;
    const float inv = std::ldexp(1.0f, 133 - e);
    for (int i = 0; i < 8; i++) blk[1 + i] = (uint8_t)(int8_t)std::max(-127, std::min(127, (int)std::nearbyint(v[i] * inv)));
}

// the attention caches (OP_ATTN): per layer 16 channels (kv head g = c / 2, ring slots [1024 (c % 2), +1024)), each
// HDRU header units (task header + Q), 32 K units (the max pass), then per block of 256 slots its 8 K units and 8 V^T units
constexpr int A_RING = 2048, A_HDRU = 2, A_CU = A_HDRU + 32 + 4 * 16, A_YU = 65;
constexpr int A_KVD = 1024, A_QD = 4096, A_H = 32;

struct matrix {
    std::vector<npu_matmul::part> parts;
    int N = 0, K = 0, nsl = 0, ks = 0, ncb = 0, npc = 0, hdr = 0;   // slices, K per slice, column blocks per slice, pairs per channel, header units
    size_t off = 0;           // in the weights BO (bytes)
    size_t ch_bytes = 0;      // per channel
    size_t y_units = 0;       // per channel (y units of YU floats)
    long long runs = 0;
    double dev = 0, prep = 0, bytes = 0;
};
}  // namespace

struct npu_matmul::impl {
    npu_xclbin_manager* npu;
    npu_xclbin_manager* mgr_unused = nullptr;
    npu_app_manager* am = nullptr;
    npu_app app;
    std::map<std::array<size_t, 6>, npu_app> shape_app;   // one executable per matrix shape (weights bound at a byte offset)
    std::map<std::array<int, 4>, npu_app> attn_app;       // per visible-block range
    std::vector<matrix> m;
    buffer<uint8_t> io, wt;
    size_t wt_bytes = 0, io_bytes = 0;
    bool committed = false;
    double t_pre = 0, t_seq = 0, t_dev = 0;
    double secs = 0, wbytes = 0;
    long long nruns = 0;
    // attention
    int a_layers = 0;
    buffer<uint8_t> a_io, a_wt;
    std::vector<float> a_vm;                 // [layer][ring slot][KVD]: V rows, for re-encoding groups of 8 slots
    std::vector<uint8_t> a_dirty;            // [layer][channel][unit]
    std::vector<uint8_t> a_gdirty;           // [layer][slot / 8]
    double t_attn = 0;
    long long n_attn = 0;
};

npu_matmul::npu_matmul(npu_xclbin_manager* npu, const std::string& xclbin) : p_(new impl) {
    p_->npu = npu;
    // with XRT active, OpenMP teams wider than the 16 physical cores' worth of fast threads oversubscribe the host side of
    // the runs (host attention / selector 5-20x slower at 32 threads): keep the teams at 16 at most
    if (omp_get_max_threads() > 16) omp_set_num_threads(16);
    p_->am = npu->register_xclbin(xclbin);
    p_->app = p_->am->create_app();
}
npu_matmul::~npu_matmul() = default;
double npu_matmul::seconds() const { return p_->secs; }
long long npu_matmul::runs() const { return p_->nruns; }
double npu_matmul::seconds_prep() const { return p_->t_pre; }
double npu_matmul::seconds_seq() const { return p_->t_seq; }
double npu_matmul::seconds_dev() const { return p_->t_dev; }
npu_matmul::matrix_stats npu_matmul::stats(int id) const {
    const matrix& m = p_->m.at(id);
    return {m.runs, m.dev, m.prep, m.bytes, m.N, m.K};
}
int npu_matmul::matrices() const { return (int)p_->m.size(); }
long long npu_matmul::attn_runs() const { return p_->n_attn; }
double npu_matmul::attn_run_bytes() const { return (double)NCH * A_CU * UNIT; }
double npu_matmul::seconds_attn() const { return p_->t_attn; }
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
    if (s.a_layers) {
        s.a_io = s.app.create_bo_buffer<uint8_t>((size_t)NCH * A_YU * YU * 4);
        s.a_wt = s.app.create_bo_buffer<uint8_t>((size_t)s.a_layers * NCH * A_CU * UNIT);
        std::memset(s.a_wt.data(), 0, s.a_wt.size());
        s.a_wt.sync_to_device();
        s.a_vm.assign((size_t)s.a_layers * A_RING * A_KVD, 0.0f);
        s.a_dirty.assign((size_t)s.a_layers * NCH * A_CU, 0);
        s.a_gdirty.assign((size_t)s.a_layers * A_RING / 8, 0);
    }
    s.committed = true;
}

void npu_matmul::attn_init(int layers) {
    if (p_->committed) throw std::runtime_error("dflash2 npu: attn_init after commit");
    p_->a_layers = layers;
}
bool npu_matmul::has_attention() const { return p_->a_layers > 0 && p_->committed; }

void npu_matmul::attn_store(int layer, int pos, const float* k, const float* v) {
    impl& s = *p_;
    const int slot = pos & (A_RING - 1), sl = slot / 1024, sp = slot % 1024;
    std::memcpy(&s.a_vm[((size_t)layer * A_RING + slot) * A_KVD], v, A_KVD * 4);
    const int u1 = sp / 32, b = sp / 256, uu = (sp % 256) / 32, j = (sp % 32) / 16, ri = sp % 16;
    const int u2 = A_HDRU + 32 + b * 16 + uu;
    for (int g = 0; g < 8; g++) {
        const int c = 2 * g + sl;
        uint8_t* ch = s.a_wt.data() + ((size_t)layer * NCH + c) * A_CU * UNIT;
        for (int kt = 0; kt < 16; kt++) {
            const size_t o = (size_t)(16 * j + kt) * 144 + (ri / 8) * 72 + (ri % 8) * 9;
            enc8(k + g * 128 + kt * 8, ch + (size_t)(A_HDRU + u1) * UNIT + o);
            enc8(k + g * 128 + kt * 8, ch + (size_t)u2 * UNIT + o);
        }
        s.a_dirty[((size_t)layer * NCH + c) * A_CU + A_HDRU + u1] = 1;
        s.a_dirty[((size_t)layer * NCH + c) * A_CU + u2] = 1;
    }
    s.a_gdirty[(size_t)layer * (A_RING / 8) + slot / 8] = 1;
}

void npu_matmul::attn_flush() {
    impl& s = *p_;
    for (int layer = 0; layer < s.a_layers; layer++) {
        for (int grp = 0; grp < A_RING / 8; grp++) {
            uint8_t& gd = s.a_gdirty[(size_t)layer * (A_RING / 8) + grp];
            if (!gd) continue;
            gd = 0;
            const int slot0 = grp * 8, sl = slot0 / 1024, sp = slot0 % 1024, b = sp / 256, kt = (sp % 256) / 8;
            for (int g = 0; g < 8; g++) {
                const int c = 2 * g + sl;
                uint8_t* ch = s.a_wt.data() + ((size_t)layer * NCH + c) * A_CU * UNIT;
                for (int q = 0; q < 8; q++) {
                    const int ui = A_HDRU + 32 + b * 16 + 8 + q;
                    for (int n = 0; n < 16; n++) {
                        float v8[8];
                        for (int i = 0; i < 8; i++) v8[i] = s.a_vm[((size_t)layer * A_RING + slot0 + i) * A_KVD + g * 128 + 16 * q + n];
                        enc8(v8, ch + (size_t)ui * UNIT + (size_t)kt * 144 + (n / 8) * 72 + (n % 8) * 9);
                    }
                    s.a_dirty[((size_t)layer * NCH + c) * A_CU + ui] = 1;
                }
            }
        }
        for (int c = 0; c < NCH; c++) {
            const size_t base = ((size_t)layer * NCH + c) * A_CU;
            for (int u = 0; u < A_CU;) {
                if (!s.a_dirty[base + u]) { u++; continue; }
                int e = u;
                while (e < A_CU && s.a_dirty[base + e]) s.a_dirty[base + e++] = 0;
                s.a_wt.sync_range_to_device_exact((base + u) * UNIT, (size_t)(e - u) * UNIT);
                u = e;
            }
        }
    }
}

void npu_matmul::attn_ctx(int layer, const float* Q, int T, float qscale, int a, int base, float* m, float* l, float* O) {
    impl& s = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    int L[8] = {0};
    for (int t = 0; t < T; t++) L[t] = std::max(0, std::min(a - base, A_RING - 1 - t));
    // the blocks of 256 slots the visible keys (positions [a - Lmax, a), slot = pos mod 2048) are in, per slice: the stream
    // covers only the blocks b0 .. b0 + nb - 1 (the kernel masks by slot, slot0 = the first slot streamed)
    int b0[2] = {0, 0}, nbk[2] = {1, 1};
    {
        const int n = L[0];
        int lo[2] = {1 << 30, 1 << 30}, hi[2] = {-1, -1};
        for (int B = 0; B < 8; B++) {
            // the cyclic interval [s0, s0 + n) against the block [256 B, 256 B + 256)
            const int s0 = (a - n) & (A_RING - 1);
            const bool act = n > 0 && (((256 * B - s0) & (A_RING - 1)) < n || ((s0 - 256 * B) & (A_RING - 1)) < 256);
            if (act) { lo[B / 4] = std::min(lo[B / 4], B % 4); hi[B / 4] = std::max(hi[B / 4], B % 4); }
        }
        for (int sl = 0; sl < 2; sl++)
            if (hi[sl] >= 0) { b0[sl] = lo[sl]; nbk[sl] = hi[sl] - lo[sl] + 1; }
    }
    for (int c = 0; c < NCH; c++) {
        const int g = c / 2, sl = c % 2;
        uint8_t* ch = s.a_wt.data() + ((size_t)layer * NCH + c) * A_CU * UNIT;
        int32_t* h = (int32_t*)ch;
        h[0] = OP_ATTN; h[1] = nbk[sl]; h[2] = sl * 1024 + 256 * b0[sl]; h[3] = (a - 1) & (A_RING - 1);
        for (int t = 0; t < 8; t++) h[4 + t] = L[t];
        uint16_t* xq = (uint16_t*)(ch + X_OFF);
        for (int hl = 0; hl < 4; hl++)
            for (int k = 0; k < 128; k++)
                for (int t = 0; t < 8; t++)
                    xq[((size_t)(hl * 2 + k / 64) * 8 + t) * 64 + k % 64] = t < T ? f2bf(Q[(size_t)t * A_QD + (4 * g + hl) * 128 + k] * qscale) : (uint16_t)0;
        s.a_wt.sync_range_to_device_exact(((size_t)layer * NCH + c) * A_CU * UNIT, (size_t)(X_OFF + 8192));
    }
    const size_t yc = (size_t)A_YU * YU;
    const std::array<int, 4> key = {b0[0], nbk[0], b0[1], nbk[1]};
    auto it = s.attn_app.find(key);
    if (it == s.attn_app.end()) {
        it = s.attn_app.emplace(key, s.am->create_app()).first;
        npu_sequence* seq = it->second.seq();
        seq->clear_cmds();
        for (int c = 0; c < NCH; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * yc)}, {1, 1, 1, (uint32_t)yc}, {0, 0, 0, 1});
            const size_t cb = (size_t)c * A_CU * UNIT;
            const int sl = c % 2, bb = b0[sl], nb = nbk[sl];
            // header + Q, the first pass's K units of the blocks, then per block its K and V^T units
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(8 + 3 * r), chn(r), {0, 0, 0, (uint32_t)cb}, {1, 1, 1, (uint32_t)(A_HDRU * UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(9 + 3 * r), chn(r), {0, 0, 0, (uint32_t)(cb + (size_t)(A_HDRU + 8 * bb) * UNIT)}, {1, 1, 1, (uint32_t)(8 * nb * UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(10 + 3 * r), chn(r), {0, 0, 0, (uint32_t)(cb + (size_t)(A_HDRU + 32 + 16 * bb) * UNIT)}, {1, 1, 1, (uint32_t)(16 * nb * UNIT)}, {0, 0, 0, 1});
        }
        for (int c = 0; c < NCH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        seq->cmds2seq();
    }
    xrt::run run = it->second.create_run(s.a_io, bound_arg{&s.a_wt, (size_t)layer * NCH * A_CU * UNIT});
    run.start();
    if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("dflash2 npu: attention run did not complete");
    s.a_io.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, (size_t)NCH * yc * 4, 0);
    const float* y = (const float*)s.a_io.data();
    for (int g = 0; g < 8; g++)
        for (int hl = 0; hl < 4; hl++)
            for (int t = 0; t < T; t++) {
                const int hh = 4 * g + hl;
                const float* y0 = y + (size_t)(2 * g) * yc;
                const float* y1 = y + (size_t)(2 * g + 1) * yc;
                const float m0 = y0[64 * YU + hl * 8 + t], l0 = y0[64 * YU + 32 + hl * 8 + t];
                const float m1 = y1[64 * YU + hl * 8 + t], l1 = y1[64 * YU + 32 + hl * 8 + t];
                float* o = O + (size_t)t * A_QD + hh * 128;
                if (l0 <= 0 && l1 <= 0) {
                    m[t * A_H + hh] = -1e30f;
                    l[t * A_H + hh] = 0;
                    std::fill(o, o + 128, 0.0f);
                    continue;
                }
                const float M = std::max(l0 > 0 ? m0 : -1e30f, l1 > 0 ? m1 : -1e30f);
                const float w0 = l0 > 0 ? std::exp2(m0 - M) : 0.0f, w1 = l1 > 0 ? std::exp2(m1 - M) : 0.0f;
                m[t * A_H + hh] = M;
                l[t * A_H + hh] = w0 * l0 + w1 * l1;
                for (int n = 0; n < 128; n++) {
                    const int q = n / 16, half = (n % 16) / 8, r = n % 8;
                    const size_t u = ((size_t)(hl * 8 + q) * 2 + half) * YU + 8 * r + t;
                    o[n] = w0 * y0[u] + w1 * y1[u];
                }
            }
    s.n_attn++;
    s.t_attn += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void npu_matmul::run(int id, const float* X, int T, float* Y, int ldy) {
    impl& s = *p_;
    matrix& mx = s.m.at(id);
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
    const std::array<size_t, 6> key = {(size_t)mx.nsl, (size_t)mx.hdr, (size_t)mx.npc, (size_t)mx.ncb, mx.y_units, mx.ch_bytes};
    auto it = s.shape_app.find(key);
    if (it == s.shape_app.end()) {
        it = s.shape_app.emplace(key, s.am->create_app()).first;
        npu_sequence* seq = it->second.seq();
        seq->clear_cmds();
        for (int c = 0; c < NCH; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.y_units * YU)}, {1, 1, 1, (uint32_t)(mx.y_units * YU)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.ch_bytes)}, {1, 1, 1, (uint32_t)mx.ch_bytes}, {0, 0, 0, 1});
        }
        for (int c = 0; c < NCH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        seq->cmds2seq();
    }
    const auto t2 = std::chrono::steady_clock::now();
    xrt::run run = it->second.create_run(s.io, bound_arg{&s.wt, mx.off});
    run.start();
    if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("dflash2 npu: run did not complete");
    s.io.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, mx.y_units * YU * 4 * NCH, 0);
    // y: [channel][slice][pair][half] units, [row 8][token 8]; partial sums over the slices
    const auto t3 = std::chrono::steady_clock::now();
    s.t_pre += std::chrono::duration<double>(t1 - t0).count();
    s.t_seq += std::chrono::duration<double>(t2 - t1).count();
    s.t_dev += std::chrono::duration<double>(t3 - t2).count();
    mx.dev += std::chrono::duration<double>(t3 - t2).count();
    mx.prep += std::chrono::duration<double>(t1 - t0).count();
    mx.runs++;
    mx.bytes += (double)mx.ch_bytes * NCH;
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
