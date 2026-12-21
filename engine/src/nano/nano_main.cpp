// src/nano/nano_main.cpp - strata-nano's entry for a NemoChonk-Nano GGUF (include/strata/nano/entry.hpp).
//
// WP0 (skeleton): `strata-nano --native <shard>` opens the metadata shard, checks the shape against the compiled Nano
// constants, builds the layer table from the GGUF's per-layer arrays and prints it with the state sizes.  WP2: then
// (unless --meta-only) the load-only start: the expert table, every dense weight to both GPUs, per-card VRAM, exit 0.  Any other use returns 2 with the reason.  WP7 replaces the tail with the engine start.
#include "strata/nano/entry.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/geometry.hpp"
#include "strata/nano/layer_api.hpp"
#include "strata/nano/layer_table.hpp"
#include "strata/nano/shape.hpp"
#include "strata/nano/state.hpp"
#include "strata/nano/weights.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <filesystem>

#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

namespace strata::nano {

static_assert(strata::core::kCompiledGeometry.family == strata::ModelFamily::Nano, "strata-nano must be built with the nano geometry");
static_assert(strata::core::kCompiledGeometry.n_embd == kHidden && strata::core::kCompiledGeometry.n_layers == kLayers &&
              strata::core::kCompiledGeometry.n_expert == kExperts && strata::core::kCompiledGeometry.n_expert_used == kTopK &&
              strata::core::kCompiledGeometry.n_vocab == kVocab && strata::core::kCompiledGeometry.n_ff == kExpertFF,
              "geometries/nano.hpp and nano/shape.hpp disagree");

namespace {
const char* arg_after(int argc, char** argv, const char* flag) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0) return argv[i + 1];
    return nullptr;
}

/// WP2 load-only start: the expert table from the GGUF, every dense weight to both GPUs, per-card VRAM; optionally
/// --dump-weights <dir> (samples for the UP comparison) and --write-profile <path> (a neutral STRP profile).
/// --mtp <file> names the MTP head; without it an mtp-*.gguf beside the trunk is used when there is exactly one.
int load_only(const std::string& path, int argc, char** argv) {
    std::string err, mtp;
    if (const char* m = arg_after(argc, argv, "--mtp")) mtp = m;
    else {
        const std::filesystem::path dir = std::filesystem::path(path).parent_path();
        std::error_code ec;
        int found = 0;
        for (const auto& e : std::filesystem::directory_iterator(dir.empty() ? "." : dir, ec)) {
            const std::string fn = e.path().filename().string();
            if (fn.rfind("mtp-", 0) == 0 && fn.size() > 5 && fn.compare(fn.size() - 5, 5, ".gguf") == 0) { mtp = e.path().string(); ++found; }
        }
        if (found != 1) mtp.clear();
    }
    if (const char* prof = arg_after(argc, argv, "--write-profile")) {
        // the trunk's 40 rows only: the MTP experts stay resident on the MTP card, never in the profile (the engine's
        // own neutral profile and --expert-profile-save write the same 40 x 512)
        if (!write_neutral_profile(prof, /*mtp=*/false, err)) { std::fprintf(stderr, "strata-nano: %s\n", err.c_str()); return 2; }
        std::printf("neutral expert profile: %s (%d x %d)\n", prof, kLayers, kExperts);
    }
    if (!strata::kernels::cpu::expert_layout_load_nano(path, mtp, err)) { std::fprintf(stderr, "strata-nano: %s\n", err.c_str()); return 2; }
    std::printf("expert table (MXFP4 in the GGUF, read by FileExpertSource::open_gguf):\n%s",
                strata::kernels::cpu::expert_layout_describe(strata::kernels::cpu::expert_layout()).c_str());
    std::fflush(stdout);
    LoadOptions opt;
    opt.mtp_path = mtp;
    if (const char* d = arg_after(argc, argv, "--gpus")) {   // "a,b": the GPU ids of slot 0 and slot 1
        if (std::sscanf(d, "%d,%d", &opt.devices[0], &opt.devices[1]) != 2) { std::fprintf(stderr, "strata-nano: --gpus a,b\n"); return 2; }
    }
    size_t free0[2] = {0, 0}, total[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
        cudaSetDevice(opt.devices[s]);
        cudaMemGetInfo(&free0[s], &total[s]);
    }
    const auto t0 = std::chrono::steady_clock::now();
    ModelWeights w;
    const bool ok = load_weights(path, opt, w, err);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
        std::fprintf(stderr, "strata-nano: load: %s\n", err.c_str());
        free_weights(w);
        return 2;
    }
    std::printf("dense weights loaded in %.1f s (MTP block %s)\n", sec, w.has_mtp ? mtp.c_str() : "not loaded");
    for (int s = 0; s < 2; ++s) {
        size_t fr = 0, tot = 0;
        cudaSetDevice(opt.devices[s]);
        cudaMemGetInfo(&fr, &tot);
        std::printf("GPU %d (slot %d, %s): weights %.3f GiB allocated; VRAM used by this load %.3f GiB, free %.2f of %.2f GiB\n",
                    opt.devices[s], s, s == 0 ? "blocks 0..13, token_embd" : "blocks 14..39, head, MTP",
                    w.device_bytes[s] / 1073741824.0, (double) (free0[s] - fr) / 1073741824.0, fr / 1073741824.0, tot / 1073741824.0);
    }
    if (const char* dir = arg_after(argc, argv, "--dump-weights")) {
        if (!dump_weight_samples(w, dir, err)) { std::fprintf(stderr, "strata-nano: dump: %s\n", err.c_str()); free_weights(w); return 2; }
        std::printf("weight samples written to %s\n", dir);
    }
    std::fflush(stdout);
    free_weights(w);
    return 0;
}
}  // namespace

int run(int argc, char** argv) {
    const bool meta_only = arg_after(argc, argv, "--meta-only") != nullptr || (argc > 0 && std::strcmp(argv[argc - 1], "--meta-only") == 0);
    std::string path;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--native") == 0 || std::strcmp(argv[i], "--model") == 0) { path = argv[i + 1]; break; }
    if (path.empty()) {
        std::fprintf(stderr, "strata-nano: give the model with --native <NemoChonk-Nano GGUF shard>\n");
        return 2;
    }
    try {
        const std::string meta_path = strata::gguf_split_paths(path).front();
        const strata::GgufFile meta(meta_path);
        std::string err;
        NanoShape shape;
        if (!read_nano_shape(meta, shape, err)) {
            std::fprintf(stderr, "strata-nano: %s: %s\n", meta_path.c_str(), err.c_str());
            return 2;
        }
        if (!shape.is_trunk()) {
            std::fprintf(stderr, "strata-nano: %s is the MTP head (nextn_predict_layers = 1); give the trunk with --native\n", meta_path.c_str());
            return 2;
        }
        NanoLayerTable table;
        if (!read_layer_table(meta, table, err)) {
            std::fprintf(stderr, "strata-nano: %s: %s\n", meta_path.c_str(), err.c_str());
            return 2;
        }
        const strata::MetaValue* name = meta.get("general.name");
        std::printf("strata-nano: %s (%s), metadata only\n", name ? name->s.c_str() : "NemoChonk-Nano", meta_path.c_str());
        std::printf("shape: hidden %d, %d blocks, vocab %d, %d wide streams, context %lld; GDP q %d k %d v %d conv %d; "
                    "DSA %dx%d kv %d, indexer %dx%d top-k %d; MoE %d experts top-%d, latent %d, ff %d, shared %d, dense %d\n",
                    kHidden, kLayers, kVocab, kStreams, (long long) shape.context_length, kGdpQ, kGdpK, kGdpV, kGdpConvCh,
                    kDsaHeads, kDsaHeadDim, kDsaKvHeads, kIdxHeads, kIdxDim, kIdxTopK, kExperts, kTopK, kLatent, kExpertFF,
                    kSharedFF, kDenseFF);
        std::printf("layer plan:\n%s", format_layer_table(table).c_str());
        std::printf("state: GDP %.1f KiB/layer (%.1f MiB for %d), DSA %lld B/token (%.2f GiB at 262144), hand-off %lld floats/token\n",
                    kGdpState.bytes() / 1024.0, kGdpStateBytesAll / 1048576.0, kGdpLayers, (long long) kDsaBytesPerToken,
                    dsa_bytes(262144) / 1073741824.0, (long long) kHandoffFloatsPerToken);
        std::printf("experts: %s up %u / down %u, %d -> %d -> %d, %s(%.0f)\n", kExpertShape.has_gate ? "gated" : "gate-less",
                    kExpertShape.up_type, kExpertShape.down_type, kExpertShape.n_in, kExpertShape.n_ff, kExpertShape.n_out,
                    kExpertShape.act == ExpertAct::ClampedReLU2 ? "ClampedReLU2" : "SwiGLU", kExpertShape.act_clamp);
        std::fflush(stdout);
        if (meta_only) return 0;
        return load_only(path, argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-nano: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::nano
