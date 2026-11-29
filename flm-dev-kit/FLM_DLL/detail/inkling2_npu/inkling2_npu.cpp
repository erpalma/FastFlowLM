// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_npu.cpp
/// \brief inkling2_npu: the causal_lm interface over inkling2_host::model
#include "inkling2_npu_detail.hpp"
#include "inkling2_vision_npu.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <thread>
#include <limits>
#include <stdexcept>

using namespace inkling2_host;

namespace {

/// \brief throw if config.json does not describe the model this engine was written for
void check_config(const LM_Config& config) {
    const nlohmann::json& t = config.sub("text_config");
    const nlohmann::json& c = t.empty() ? config._json_config : t;
    auto expect = [&](const char* key, long long want) {
        const long long got = cfg_get<long long>(c, key, want);
        if (got != want)
            throw std::runtime_error(std::string("inkling2: config.json ") + key + " = " + std::to_string(got) +
                                     ", this engine supports " + std::to_string(want));
    };
    expect("hidden_size", D);
    expect("num_hidden_layers", NL);
    expect("num_attention_heads", NH);
    expect("num_key_value_heads", NKV);
    expect("head_dim", DH);
    expect("d_rel", NREL);
    expect("rel_extent", REL_EXT);
    expect("sliding_window_size", SWA);
    expect("n_layers_per_attn_res_block", BLOCK);
    expect("n_routed_experts", NE);
    expect("num_experts_per_tok", TOPK);
    expect("intermediate_size", FF);
    expect("sconv_kernel_size", NCONV);
    expect("vocab_size", VOCAB_PAD);
    expect("unpadded_vocab_size", VOCAB);
}

}  // namespace

// =============================================================================
// Impl
// =============================================================================
inkling2_npu::Impl::Impl(LM_Config config, npu_xclbin_manager* npu, int MAX_L)
    : config(config), npu(npu), MAX_L(MAX_L), logits_f32(VOCAB), logits(VOCAB_PAD) {
    check_config(this->config);
    const nlohmann::json& t = this->config.sub("text_config");
    const int model_max = cfg_get<int>(t, "model_max_length", 1 << 20);
    this->MAX_L = std::clamp(MAX_L, 1, model_max);
}

buffer<bf16>& inkling2_npu::Impl::publish_logits() {
    for (int i = 0; i < VOCAB; i++) this->logits[i] = bf16(this->logits_f32[i]);
    // the frontend samples over config vocab_size (the padded one); the padding rows are no tokens
    for (int i = VOCAB; i < VOCAB_PAD; i++) this->logits[i] = bf16(-1e30f);
    return this->logits;
}

std::unique_ptr<hybrid_engine_state> inkling2_npu::Impl::new_state() {
    return std::make_unique<hybrid_engine_state>(model::fixed_bytes(), model::row_bytes());
}

void inkling2_npu::Impl::make_fused() {
#if !defined(FLM_USE_HRX)
    this->lmh8.reset();
    this->v8.reset();
    this->v8_tried = false;
    this->v8_active = false;
#endif
    this->fused.reset();
    this->on_device = false;
    this->dev_ids.clear();
#if defined(FLM_USE_HRX)
    // decode runs control-packet switches as ELF modules, which the HRX shim does not provide: decode stays on the host
    return;
#else
    const char* on = std::getenv("INKLING2_NPU_DECODE");
    if (!this->prefill || (on && std::strcmp(on, "0") == 0)) return;
    std::vector<inkling2_fused::layer_src> src;
    for (int il = 0; il < NL; il++) {
        const auto l = this->prefill->device_layer(il);
        src.push_back({l.w, l.o, l.gate_up, l.down});
    }
    try {
        this->fused = std::make_unique<inkling2_fused>(
            this->npu, utils::path_join(this->config.exec_path, "xclbins", this->config.model_name, "decode.xclbin"),
            this->model.w(), src, this->MAX_L);
        this->fused->sync_all = false;
    } catch (const std::exception& e) {
        header_print_r("FLM", std::string("inkling2: decode on the host (") + e.what() + ")");
        return;
    }
    // the lm_head on the NPU, in the decode's hardware context (control-packet switches built with this decode.xclbin);
    // INKLING2_NPU_LMH=0: on the host
    const char* lmh = std::getenv("INKLING2_NPU_LMH");
    const std::string sw = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name, "inkling2_decode.switches");
    if (!(lmh && std::strcmp(lmh, "0") == 0) && std::filesystem::exists(sw)) {
        if (this->fused->enable_lm_head(this->npu, sw)) header_print("inkling2", "lm_head on the NPU (" << sw << ")");
        else header_print_r("FLM", "inkling2: lm_head on the host (the decode switches did not load)");
    }
#endif
}

void inkling2_npu::Impl::sync_host() {
    if (!this->on_device) return;
#if !defined(FLM_USE_HRX)
    this->fused->store_state(this->model);
#endif
    this->on_device = false;
    this->dev_ids.clear();
}

#if !defined(FLM_USE_HRX)
void inkling2_npu::Impl::decode_npu(int id) {
    if (this->v8) this->v8->mirror_ok = false;
    if (!this->on_device) {
        this->fused->load_state(this->model);
        this->on_device = true;
        this->dev_ids.clear();
    }
    this->fused->begin_token(id);
    if (!this->fused->run_token()) {
        // the device is suspect: the host replays the device's tokens and runs this one; decode stays on the host
        header_print_r("FLM", "inkling2: an NPU decode run did not complete; decode continues on the host");
        this->fused.reset();
        this->on_device = false;
        if (!this->dev_ids.empty()) this->model.run(this->dev_ids.data(), (int)this->dev_ids.size(), nullptr);
        this->dev_ids.clear();
        this->model.run(&id, 1, this->logits_f32.data());
        return;
    }
    if (this->fused->lm_on_npu()) {
        this->fused->logits(this->logits_f32.data());
    } else {
        const uint16_t* x = this->fused->x_out();
        this->fused_x.resize(D);
        for (int c = 0; c < D; c++) {
            const uint32_t u = (uint32_t)x[c] << 16;
            std::memcpy(&this->fused_x[c], &u, 4);
        }
        lm_head(this->model.w(), this->fused_x.data(), this->logits_f32.data());
    }
    this->fused->end_token();
    this->dev_ids.push_back(id);
}

void inkling2_npu::Impl::make_v8() {
    this->v8_tried = true;
    const char* on = std::getenv("INKLING2_NPU_VERIFY");
    if (!this->fused || (on && std::strcmp(on, "0") == 0)) return;
    const std::string dir = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name);
    const std::string xb = utils::path_join(dir, "verify.xclbin"), sw = utils::path_join(dir, "inkling2_verify.switches");
    if (!std::filesystem::exists(xb) || !std::filesystem::exists(sw)) return;
    try {
        this->v8 = std::make_unique<inkling2_verify8>(this->npu, xb, *this->fused);
        this->v8->sync_full = false;
        this->lmh8 = std::make_unique<inkling2_lmh8>(this->npu, xb, sw, this->model.w().lm_head);
        header_print("inkling2", "verify of " << VERIFY_ROWS << " tokens on the NPU (" << xb << ")");
    } catch (const std::exception& e) {
        header_print_r("FLM", std::string("inkling2: verify on the host (") + e.what() + ")");
        this->lmh8.reset();
        this->v8.reset();
    }
}

bool inkling2_npu::Impl::verify_npu(const int* ids, float* logits) {
    if (!this->v8_tried) this->make_v8();
    if (!this->v8 || !this->fused) return false;
    if (!this->on_device) {
        this->fused->load_state(this->model);
        this->on_device = true;
        this->dev_ids.clear();
        this->v8->mirror_ok = false;
    }
    const int p0 = this->fused->position();
    bool ok = true;
    const bool tm = std::getenv("INKLING2_V8_TIME") != nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto T0 = now();
    const double r0 = this->v8->t_run, s0 = this->v8->t_seq, c0 = this->v8->t_create, y0 = this->v8->t_sync;
    const int n0 = this->v8->n_run;
    const double k0 = this->v8->t_ctrl, q0 = this->v8->t_post, d0 = this->lmh8->t_dec, bc0 = this->v8->t_bcopy, bs0 = this->v8->t_bsync;
    const double h0 = this->v8->t_host, m0 = this->v8->t_merge, rt0 = this->v8->t_route;
    const int ho0 = this->v8->hovf, hk0 = this->v8->hk_sum, hn0 = this->v8->hn_sum, hu0 = this->v8->hnu_sum, hv0 = this->v8->hvisits;
    std::vector<double> tb0(this->v8->t_by, this->v8->t_by + 512);
    std::vector<int> nb0(this->v8->n_by, this->v8->n_by + 512);
    this->v8->begin(ids);
    this->v8->chain = true;
    const auto T1 = now();
    for (int j = 0; ok && j < inkling2_fused::NAPP; j++) ok = this->v8->run_app(j, inkling2_verify8::ST_ALL);
    ok = ok && this->v8->run_app(inkling2_fused::NAPP, inkling2_verify8::ST_Z);
    this->v8->chain = false;
    if (!ok) {
        // the device is suspect: the host replays the device's tokens; verify and decode continue on the host
        header_print_r("FLM", "inkling2: an NPU verify run did not complete; verify and decode continue on the host");
        this->lmh8.reset();
        this->v8.reset();
        this->v8_active = false;
        this->fused.reset();
        this->on_device = false;
        if (!this->dev_ids.empty()) this->model.run(this->dev_ids.data(), (int)this->dev_ids.size(), nullptr);
        this->dev_ids.clear();
        return false;
    }
    const auto T2 = now();
    this->lmh8->start((const uint16_t*)(this->v8->io_data() + this->v8->XZV), VERIFY_ROWS, D);
    // the commit (host copies of the verify's blocks into the decode state) while the lm_head window runs: its BOs are not
    // the window's
    const auto Tc0 = now();
    this->v8->commit(VERIFY_ROWS);
    const auto Tc1 = now();
    this->lmh8->finish(logits, VOCAB_PAD);
    for (int t = 0; t < VERIFY_ROWS; t++)
        for (int c = VOCAB; c < VOCAB_PAD; c++) logits[(size_t)t * VOCAB_PAD + c] = -1e30f;
    const auto T3 = now();
    if (this->taps.on()) {
        std::vector<float> tp((size_t)VERIFY_ROWS * NTAP * D);
        this->v8->tap_rows(VERIFY_ROWS, tp.data(), (size_t)NTAP * D);
        this->taps.begin(p0);
        for (int t = 0; t < VERIFY_ROWS; t++) std::memcpy(this->taps.row(p0 + t), tp.data() + (size_t)t * NTAP * D, sizeof(float) * NTAP * D);
        this->taps.end(p0 + VERIFY_ROWS);
    }
    // a foreign CPU load or a tight power limit lowers the NPU clocks under the verify (measured: a one-thread memory stream
    // costs the verify +25% and the A runs +24%). The A runs carry no attention and no host share, so their time depends on
    // neither the context nor the routing: their running mean against the calibrated quiet time (Strix Halo, Performance
    // mode; INKLING2_V8_A_REF overrides, ms) is the signal. The first verify (cold) is not counted.
    if (const int na = this->v8->n_by[inkling2_verify8::ST_A] - nb0[inkling2_verify8::ST_A]) {
        static const double a_ref = std::getenv("INKLING2_V8_A_REF") ? std::atof(std::getenv("INKLING2_V8_A_REF")) : 0.50;
        const double a = (this->v8->t_by[inkling2_verify8::ST_A] - tb0[inkling2_verify8::ST_A]) / na;
        if (this->a_seen++ == 1) this->a_mean = a;
        else if (this->a_seen > 1) this->a_mean += (a - this->a_mean) / 8;
        if (!this->a_warned && this->a_seen > 8 && a_ref > 0 && this->a_mean > 1.2 * a_ref) {
            header_print_r("FLM", "inkling2: the NPU verify runs " << (int)std::lround(100 * (this->a_mean / a_ref - 1))
                                  << "% slower than calibrated: other CPU load or the power limit is lowering the NPU clock, "
                                     "speculative decoding slows down accordingly");
            this->a_warned = true;
        } else if (this->a_warned && this->a_mean < 1.1 * a_ref)
            this->a_warned = false;
    }
    if (tm) {
        const auto T5 = now();
        std::fprintf(stderr, "v8 time: begin %.1f (copy %.1f, sync %.1f) apps %.1f (device %.1f, build %.1f, create %.1f, sync %.1f, ctrl %.1f, post %.1f, %d runs) lmh8 %.1f (commit %.1f, y decode %.1f inside) taps %.1f total %.1f ms\n",
                     ms(T0, T1), this->v8->t_bcopy - bc0, this->v8->t_bsync - bs0, ms(T1, T2), this->v8->t_run - r0, this->v8->t_seq - s0, this->v8->t_create - c0, this->v8->t_sync - y0, this->v8->t_ctrl - k0, this->v8->t_post - q0,
                     this->v8->n_run - n0, ms(T2, T3), ms(Tc0, Tc1), 1e3 * (this->lmh8->t_dec - d0), ms(T3, T5), ms(T0, T5));
        if (const int hv = this->v8->hvisits - hv0)
            std::fprintf(stderr, "v8 host share: route %.1f host %.1f merge %.1f ms (overflow %d), per visit nu %.1f npu rounds %.2f host experts %.1f%s\n", this->v8->t_route - rt0, this->v8->t_host - h0, this->v8->t_merge - m0, this->v8->hovf - ho0,
                         (double)(this->v8->hnu_sum - hu0) / hv, (double)(this->v8->hk_sum - hk0) / hv, (double)(this->v8->hn_sum - hn0) / hv,
                         this->v8->hcheck ? (" check rms(npu - host) / rms(host) " + std::to_string(std::sqrt(this->v8->hck_max / (this->v8->hck_ref + 1e-30)))).c_str() : "");
        // per run kind (stage mask): runs x ms per run (start .. completion), and the share of the run time
        static const char* const SN[] = {"A", "PROJ", "ATTN", "OPROJ", "F", "MOE", "Z", "EXP", "HR"};
        std::string by;
        double tot = 0;
        for (int b = 0; b < 512; b++) tot += this->v8->t_by[b] - tb0[b];
        for (int b = 0; b < 512; b++)
            if (const int n = this->v8->n_by[b] - nb0[b]) {
                std::string nm;
                for (int k = 0; k < 9; k++)
                    if (b >> k & 1) nm += (nm.empty() ? "" : "|") + std::string(SN[k]);
                char t[96];
                std::snprintf(t, sizeof t, " [%s: %d x %.3f = %.1f%%]", nm.c_str(), n, (this->v8->t_by[b] - tb0[b]) / n, 100 * (this->v8->t_by[b] - tb0[b]) / (tot + 1e-30));
                by += t;
            }
        std::fprintf(stderr, "v8 runs:%s\n", by.c_str());
    }
    this->dev_ids.insert(this->dev_ids.end(), ids, ids + VERIFY_ROWS);
    this->verify_base = p0;
    this->v8_active = true;
    return true;
}
#endif   // !FLM_USE_HRX

int inkling2_npu::Impl::read_state(hybrid_engine_state& st, int kv_from) {
    this->sync_host();
    const int length = this->model.position();
    kv_from = std::clamp(kv_from, 0, length);
    header_print_r("FLM", "Reading state at context length " + std::to_string(length) + ", K/V rows from " + std::to_string(kv_from));
    const size_t rows = static_cast<size_t>(length - kv_from);
    st.state.resize(1);
    const size_t fixed_elems = model::fixed_bytes() / sizeof(bf16);
    if (st.state[0].size() != fixed_elems) st.state[0] = buffer<bf16>(fixed_elems);
    this->model.save_fixed(reinterpret_cast<u8*>(st.state[0].data()));
    st.kv_k.resize(model::NGLOBAL);
    st.kv_v.resize(model::NGLOBAL);
    for (int j = 0; j < model::NGLOBAL; j++) {
        if (rows == 0) {
            // nothing to keep: a reused state must not hold rows of its previous contents
            st.kv_k[j] = buffer<bf16>();
            st.kv_v[j] = buffer<bf16>();
            continue;
        }
        if (st.kv_k[j].size() != rows * KVD) st.kv_k[j] = buffer<bf16>(rows * KVD);
        if (st.kv_v[j].size() != rows * KVD) st.kv_v[j] = buffer<bf16>(rows * KVD);
        this->model.read_rows(j, kv_from, (int)rows, reinterpret_cast<u16*>(st.kv_k[j].data()),
                              reinterpret_cast<u16*>(st.kv_v[j].data()));
    }
    st.filled = true;
    st.context_length = length;
    st.general_token_idx = length;
    st.kv_from = kv_from;
    return length;
}

bool inkling2_npu::Impl::state_fits(const hybrid_engine_state& st) const {
    if (!st.filled || st.state.size() != 1 || st.state[0].size() * sizeof(bf16) != model::fixed_bytes() ||
        st.kv_k.size() != (size_t)model::NGLOBAL || st.kv_v.size() != (size_t)model::NGLOBAL ||
        st.context_length > this->MAX_L) {
        return false;
    }
    const size_t rows = static_cast<size_t>(st.context_length - st.kv_from);
    for (int j = 0; j < model::NGLOBAL; j++) {
        if (rows > 0 && (st.kv_k[j].size() != rows * KVD || st.kv_v[j].size() != rows * KVD)) return false;
    }
    return true;
}

int inkling2_npu::Impl::write_state_kv(const hybrid_engine_state& st) {
    this->sync_host();
    if (!this->state_fits(st)) {
        return -1;
    }
    const int rows = st.context_length - st.kv_from;
    for (int j = 0; j < model::NGLOBAL && rows > 0; j++) {
        this->model.write_rows(j, st.kv_from, rows, reinterpret_cast<const u16*>(st.kv_k[j].data()),
                               reinterpret_cast<const u16*>(st.kv_v[j].data()));
    }
    return st.context_length;
}

int inkling2_npu::Impl::write_state(const hybrid_engine_state& st) {
    this->sync_host();
    if (!this->state_fits(st)) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(st.context_length));
    this->write_state_kv(st);
    // rows before kv_from are the caller's to have put back (write_state_kv of an older state)
    this->model.load_fixed(reinterpret_cast<const u8*>(st.state[0].data()), st.context_length);
    return st.context_length;
}

std::vector<uint16_t> inkling2_npu::Impl::encode_images(const inkling2_payload_t& payload) {
    if (!this->vision) throw std::runtime_error("inkling2: this model folder has no vision tower (vision_weight.q4nx)");
    if (!this->vision_npu_tried) {
        this->vision_npu_tried = true;
        const char* off = std::getenv("INKLING2_VISION_NPU");
        const std::string dir = utils::path_join(this->config.exec_path, "xclbins", this->config.model_name);
        const std::string mm = utils::path_join(dir, "vision_mm.xclbin");
        const std::string at = utils::path_join(dir, "vision_attn.xclbin");
        if (off && std::strcmp(off, "0") == 0) {
            header_print_r("FLM", "Inkling-2 image tower on the host (INKLING2_VISION_NPU=0)");
        }
        else if (!std::filesystem::exists(mm) || !std::filesystem::exists(at)) {
            header_print_r("FLM", "Inkling-2 image tower on the host: vision_mm.xclbin / vision_attn.xclbin not found");
        }
        else {
            try {
                inkling2_vision::npu_options opt;
                opt.profile = std::getenv("INKLING2_VISION_PROF") != nullptr;
                this->vision->set_accel(inkling2_vision::make_npu_accel(this->npu, mm, at, opt));
            } catch (const std::exception& e) {
                header_print_r("FLM", std::string("Inkling-2 image tower on the host: ") + e.what());
                this->vision->set_accel(nullptr);
            }
        }
    }
    std::vector<uint16_t> rows;
    std::vector<float> pixels;
    for (int i = 0; i < payload.num_images; i++) {
        const inkling2_image_t& im = payload.images[i];
        if (!im.rgb || im.height <= 0 || im.width <= 0) throw std::runtime_error("inkling2: empty image");
        const inkling2_vision::grid g = inkling2_vision::grid_for(im.height, im.width);
        pixels.resize((size_t)g.tokens() * inkling2_vision::CELL * inkling2_vision::CELL * 3);
        inkling2_vision::patchify(im.rgb, im.height, im.width, pixels.data());
        const size_t at = rows.size();
        rows.resize(at + (size_t)g.tokens() * D);
        this->vision->encode(pixels.data(), g, rows.data() + at);
    }
    return rows;
}

// =============================================================================
// inkling2_npu
// =============================================================================
inkling2_npu::inkling2_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L)
    : _impl(new Impl(config, npu_instance, MAX_L)) {}

inkling2_npu::~inkling2_npu() { delete this->_impl; }

void inkling2_npu::load_weights(Q4NX& q4nx) {
    (void)q4nx;   // the host model maps model.q4nx itself: nothing is copied
    Impl* d = this->_impl;
    // on a thread of its own (not std::async: MSVC runs it on a pool thread that lives on): the OpenMP pool the
    // load grows ends with it (inkling2_host.cpp, use_core_threads)
    std::exception_ptr err;
    std::thread([d, &err] {
        try {
            d->model.load(utils::path_join(d->config.model_path, "model.q4nx"));
            d->model.set_max_length(d->MAX_L);
            // the image tower: vision_weight.q4nx beside model.q4nx (INKLING2_VISION=0 leaves it out)
            const char* vis = std::getenv("INKLING2_VISION");
            const std::string vq = utils::path_join(d->config.model_path, "vision_weight.q4nx");
            if ((!vis || std::strcmp(vis, "0") != 0) && std::filesystem::exists(vq)) {
                d->vision = std::make_unique<inkling2_vision::tower>();
                d->vision->load(vq);
            }
            // the prompt matmuls and attention on the NPU; INKLING2_NPU_PREFILL=0 keeps them on the host,
            // INKLING2_NPU_MIN_T sets the shortest prompt step that goes to the NPU
            const char* on = std::getenv("INKLING2_NPU_PREFILL");
            if (on && std::strcmp(on, "0") == 0) return;
            d->prefill = std::make_unique<inkling2_prefill>(
                d->npu, utils::path_join(d->config.exec_path, "xclbins", d->config.model_name, "mm_rtm2_glu.xclbin"));
            if (const char* t = std::getenv("INKLING2_NPU_MIN_T")) d->prefill->min_T = std::max(1, std::atoi(t));
            // INKLING2_NPU_ATTN=0 keeps the prompt attention on the host
            const char* att = std::getenv("INKLING2_NPU_ATTN");
            if (!att || std::strcmp(att, "0") != 0)
                d->prefill->set_attention(
                    utils::path_join(d->config.exec_path, "xclbins", d->config.model_name, "prefill_attn.xclbin"),
                    utils::path_join(d->config.exec_path, "xclbins", d->config.model_name, "inkling2.switches"));
            d->prefill->load(d->model.w_mut());
            d->prefill->prewarm(std::min(inkling2_host::model::chunk(), d->MAX_L));
            d->model.set_offload(d->prefill.get());
            d->make_fused();
        } catch (...) {
            err = std::current_exception();
        }
    }).join();
    if (err) std::rethrow_exception(err);
    this->clear_context();
}

void inkling2_npu::enable_taps(int window) {
    Impl* d = this->_impl;
    d->taps.resize(std::max(0, window));
    d->model.set_tap_sink(window > 0 ? &d->taps : nullptr);
}

void inkling2_npu::verify(const int* ids, float* logits) {
    Impl* d = this->_impl;
    d->compute.call([d, ids, logits] {
#if !defined(FLM_USE_HRX)
        d->v8_active = false;
        if (d->verify_npu(ids, logits)) return;
#endif
        // the host model runs the block (the fused decode keeps no per-layer states to tap or to snapshot)
        d->sync_host();
        const size_t cf = d->model.conv_floats();
        d->verify_conv.resize(cf * (VERIFY_ROWS + 1));
        d->verify_base = d->model.position();
        for (int i = 0; i < VERIFY_ROWS; i++) {
            d->model.save_conv(d->verify_conv.data() + cf * i);
            d->model.run(ids + i, 1, logits + (size_t)i * VOCAB_PAD);
            for (int c = VOCAB; c < VOCAB_PAD; c++) logits[(size_t)i * VOCAB_PAD + c] = -1e30f;
        }
        d->model.save_conv(d->verify_conv.data() + cf * VERIFY_ROWS);
    });
}

void inkling2_npu::rollback(int keep) {
    Impl* d = this->_impl;
    if (d->verify_base < 0) throw std::runtime_error("inkling2: rollback without a verify");
    keep = std::clamp(keep, 0, (int)VERIFY_ROWS);
    d->compute.call([d, keep] {
#if !defined(FLM_USE_HRX)
        if (d->v8_active && d->v8) {
            d->v8->commit(keep);
            d->dev_ids.resize(d->dev_ids.size() - VERIFY_ROWS + keep);
            d->taps.truncate(d->verify_base + keep);
            d->verify_base = -1;
            d->v8_active = false;
            return;
        }
#endif
        d->sync_host();
        d->model.load_conv(d->verify_conv.data() + d->model.conv_floats() * keep);
        d->model.set_position(d->verify_base + keep);
        d->taps.truncate(d->verify_base + keep);
        d->verify_base = -1;
    });
}

bool inkling2_npu::last_verify_on_npu() const { return this->_impl->v8_active; }

bool inkling2_npu::decode_on_npu() const { return this->_impl->fused != nullptr; }

bool inkling2_npu::read_taps(int pos, int n, float* dst) {
    Impl* d = this->_impl;
    if (!d->taps.has(pos, n)) return false;
    for (int i = 0; i < n; i++)
        std::memcpy(dst + (size_t)i * NUM_TAPS * TAP_DIM, d->taps.row(pos + i), sizeof(float) * NUM_TAPS * TAP_DIM);
    return true;
}

buffer<bf16> inkling2_npu::forward(int ids) {
    Impl* d = this->_impl;
    d->verify_base = -1;
    d->compute.call([d, ids] {
#if !defined(FLM_USE_HRX)
        if (d->fused) d->decode_npu(ids);
        else
#endif
        d->model.run(&ids, 1, d->logits_f32.data());
    });
    return this->_impl->publish_logits();
}

bool inkling2_npu::has_vision_tower() const { return this->_impl->vision != nullptr; }

int inkling2_npu::image_tokens_for(int height, int width) const {
    return inkling2_vision::grid_for(height, width).tokens();
}

buffer<bf16> inkling2_npu::prefill(std::vector<int>& ids, void* payload) {
    const inkling2_payload_t* images = static_cast<const inkling2_payload_t*>(payload);
    if (images && images->num_images <= 0) images = nullptr;
    if (ids.empty()) {
        throw std::runtime_error("inkling2: empty prompt");
    }
    Impl* d = this->_impl;
    // warm switches need the array to themselves from the first layer to the last (inkling2_launch.hpp)
    inkling2_array_lock array(d->prefill && d->prefill->switched());
    d->verify_base = -1;
    d->compute.call([d, &ids, images] {
        d->sync_host();
        if (!images) {
            d->model.run(ids.data(), (int)ids.size(), d->logits_f32.data());
            return;
        }
        // the tower's rows replace the embeddings of the placeholder tokens (inside the array lock above)
        const std::vector<uint16_t> rows = d->encode_images(*images);
        d->model.run(ids.data(), (int)ids.size(), d->logits_f32.data(), rows.data(), (int)(rows.size() / D),
                     inkling2_npu::image_token_id);
    });
    return this->_impl->publish_logits();
}

void inkling2_npu::set_context_length(int L) {
    if (L == 0) this->_impl->on_device = false;   // nothing of the device's tokens is kept
    this->_impl->sync_host();
    if (L == 0) {
        this->_impl->model.reset();
    }
    else {
        this->_impl->model.set_position(std::clamp(L, 0, this->_impl->MAX_L));
    }
}

void inkling2_npu::clear_context() {
    this->_impl->legacy_checkpoint.reset();
    this->set_context_length(0);
}

buffer<bf16> inkling2_npu::get_k_cache(int layer_idx, int idx) {
    this->_impl->sync_host();
    buffer<bf16> row(KVD);
    this->_impl->model.slot_row(layer_idx, idx, false, reinterpret_cast<u16*>(row.data()));
    return row;
}

buffer<bf16> inkling2_npu::get_v_cache(int layer_idx, int idx) {
    this->_impl->sync_host();
    buffer<bf16> row(KVD);
    this->_impl->model.slot_row(layer_idx, idx, true, reinterpret_cast<u16*>(row.data()));
    return row;
}

void inkling2_npu::update_max_length(uint32_t MAX_L) {
    const nlohmann::json& t = this->_impl->config.sub("text_config");
    const int model_max = cfg_get<int>(t, "model_max_length", 1 << 20);
    this->_impl->sync_host();
    this->_impl->MAX_L = std::clamp((int)std::min<uint32_t>(MAX_L, std::numeric_limits<int>::max()), 1, model_max);
    this->_impl->model.set_max_length(this->_impl->MAX_L);
    // the device caches are sized for the context length
    this->_impl->make_fused();
}

int inkling2_npu::get_current_context_length() {
#if !defined(FLM_USE_HRX)
    if (this->_impl->on_device) return this->_impl->fused->position();
#endif
    return this->_impl->model.position();
}

int inkling2_npu::checkpoint() {
    // the single legacy copy keeps no global K/V rows: its caller continues from the same cache
    if (!this->_impl->legacy_checkpoint) {
        this->_impl->legacy_checkpoint = this->_impl->new_state();
    }
    return this->_impl->read_state(*this->_impl->legacy_checkpoint, std::numeric_limits<int>::max());
}

int inkling2_npu::restore() {
    if (!this->_impl->legacy_checkpoint) {
        return -1;
    }
    return this->_impl->write_state(*this->_impl->legacy_checkpoint);
}

std::unique_ptr<hybrid_engine_state> inkling2_npu::new_state() { return this->_impl->new_state(); }

int inkling2_npu::read_state(hybrid_engine_state& state, int kv_from) { return this->_impl->read_state(state, kv_from); }

int inkling2_npu::write_state(const hybrid_engine_state& state) { return this->_impl->write_state(state); }

int inkling2_npu::write_state_kv(const hybrid_engine_state& state) { return this->_impl->write_state_kv(state); }

extern "C" const flm_state_api* inkling2_npu_state_api(void* engine) { return hybrid_state_api<inkling2_npu>(engine); }
