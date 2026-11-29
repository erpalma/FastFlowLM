// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_v8_probe.cpp
/// \brief the NPU batched verifier (inkling2_verify8) step by step against the host model's decode trace, row by row
/// \note usage: i2v8probe model.q4nx prompt.ids mm_rtm2_glu.xclbin decode.xclbin verify.xclbin first_app last_app stages
///       The host runs the prompt, then 8 greedy tokens one at a time with its trace on (the rows of a verify batch fed
///       the host's own tokens); the NPU takes the host state from before row 0 and runs applications first..last
///       (steps `stages`, a bit mask of inkling2_verify8::ST_*; every step one run) for the 8 rows. Each output is
///       compared with the host's row (rel rms; worst over rows).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "../inkling2_fused.hpp"
#include "../inkling2_host.hpp"
#include "../inkling2_prefill.hpp"
#include "../inkling2_verify8.hpp"
#include "npu_utils/npu_utils.hpp"

using namespace inkling2_host;

namespace {
std::map<std::pair<int, std::string>, std::vector<float>> trace[8];
int cur_row = 0;
float bf(u16 v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
const std::vector<float>* ref(int t, int slot, const char* tag) {
    auto it = trace[t].find({slot, tag});
    return it == trace[t].end() ? nullptr : &it->second;
}
}   // namespace

int main(int argc, char** argv) {
    if (argc < 9) {
        fprintf(stderr, "usage: %s model.q4nx prompt.ids mm_rtm2_glu.xclbin decode.xclbin verify.xclbin first_app last_app stages\n", argv[0]);
        return 2;
    }
    const int a0 = atoi(argv[6]), a1 = atoi(argv[7]), stages = atoi(argv[8]);
    std::vector<int> ids;
    {
        std::ifstream f(argv[2]);
        for (int t; f >> t;) ids.push_back(t);
    }
    model m;
    m.load(argv[1]);
    const int ctx = getenv("INKLING2_PROBE_CTX") ? atoi(getenv("INKLING2_PROBE_CTX")) : 2048;
    m.set_max_length(ctx);
    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    inkling2_prefill pf(&mgr, argv[3]);
    pf.load(m.w_mut());
    std::vector<float> logits(VOCAB_PAD);
    m.run(ids.data(), (int)ids.size(), logits.data());
    int tok = (int)(std::max_element(logits.begin(), logits.begin() + VOCAB) - logits.begin());
    printf("prompt %zu tokens, first %d\n", ids.size(), tok);
    std::vector<inkling2_fused::layer_src> src;
    for (int il = 0; il < NL; il++) {
        const auto d = pf.device_layer(il);
        src.push_back({d.w, d.o, d.gate_up, d.down});
    }
    inkling2_fused F(&mgr, argv[4], m.w(), src, ctx);
    F.load_state(m);
    int row_ids[8];
    decode_trace = [](int slot, const char* tag, const float* x, int n) { trace[cur_row][{slot, tag}].assign(x, x + n); };
    for (int t = 0; t < 8; t++) {
        cur_row = t;
        row_ids[t] = tok;
        m.run(&tok, 1, logits.data());
        tok = (int)(std::max_element(logits.begin(), logits.begin() + VOCAB) - logits.begin());
    }
    decode_trace = nullptr;
    inkling2_verify8 V(&mgr, argv[5], F);
    V.begin(row_ids);
    printf("rows:");
    for (int t = 0; t < 8; t++) printf(" %d", row_ids[t]);
    printf("\n");

    const int order[6] = {inkling2_verify8::ST_A, inkling2_verify8::ST_PROJ, inkling2_verify8::ST_ATTN, inkling2_verify8::ST_OPROJ,
                          inkling2_verify8::ST_F, inkling2_verify8::ST_MOE};
    const char* name[6] = {"A", "proj", "attn", "oproj", "F", "moe"};
    bool ok = true;
    for (int j = a0; j <= a1; j++) {
        const auto I = inkling2_fused::info(j);
        printf("app %2d (layer %2d slot %2d %s%s):", j, I.il, I.slot, I.glob ? "global" : "swa", I.starts ? ", starts" : "");
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 6; k++)
            if ((stages & order[k]) && !V.run_app(j, order[k])) { printf(" %s RUN FAILED\n", name[k]); return 3; }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const uint8_t* io = V.io_data();
        auto Fp = [&](size_t at) { return (const float*)(io + at); };
        // worst over rows of the rel rms
        auto report = [&](const char* what, const char* tag, int n, auto got, double lim) {
            double worst = 0;
            int nr = 0;
            for (int t = 0; t < 8; t++) {
                const auto* r = ref(t, I.slot, tag);
                if (!r) continue;
                double e = 0, s = 0;
                for (int i = 0; i < std::min(n, (int)r->size()); i++) { const double d = (double)got(t, i) - (*r)[i]; e += d * d; s += (double)(*r)[i] * (*r)[i]; }
                worst = std::max(worst, std::sqrt(e / std::max(s, 1e-30)));
                nr++;
            }
            if (!nr) { printf(" %s:no-ref", what); return; }
            printf(" %s %.2e%s", what, worst, worst < lim ? "" : "!");
            ok &= worst < lim;
        };
        if (stages & inkling2_verify8::ST_PROJ) {
            report("q", "q", QD, [&](int t, int i) { return Fp(V.PYV + (size_t)t * V.PYS + 29 * 384)[i]; }, 3e-2);
            report("k", "k", KVD, [&](int t, int i) { return Fp(V.PYV + (size_t)t * V.PYS)[i]; }, 3e-2);
        }
        if (stages & inkling2_verify8::ST_OPROJ)
            report("y", "y", D, [&](int t, int i) { return Fp(V.OYV + (size_t)t * V.OYS)[i] + Fp(V.OYV + (size_t)t * V.OYS)[D + i]; }, 5e-2);
        if (stages & inkling2_verify8::ST_F)
            report("res", "res", D, [&](int t, int i) { return Fp(V.f_cur(j, t))[i]; }, 3e-2);
        if (stages & inkling2_verify8::ST_MOE) {
            const int Sn = j + 1 < inkling2_fused::NAPP ? inkling2_fused::info(j + 1).S : 0;
            int same = 0, nr = 0;
            for (int t = 0; t < 8; t++) {
                const auto* s = ref(t, I.slot, "sel");
                if (!s) continue;
                const int* ti = (const int*)(io + V.st(t) + (size_t)Sn * D * 4);
                int sm = 0;
                for (int a = 0; a < TOPK; a++)
                    for (int b = 0; b < TOPK; b++) sm += ti[a] == (int)(*s)[b];
                same += sm;
                nr++;
                ok &= sm >= 7;
            }
            if (nr) printf(" sel %d/%d", same, nr * TOPK);
        }
        printf(" | %.1f ms\n", ms);
        fflush(stdout);
    }
    for (int b = 0; b < 64; b++)
        if (V.n_by[b]) printf("  steps %3d: %3d runs, %.3f ms/run\n", b, V.n_by[b], V.t_by[b] / V.n_by[b]);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
