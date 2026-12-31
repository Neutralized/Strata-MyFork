// tools/vision/own/pixtral_gpu.h - the Pixtral vision tower (clip.projector_type "pixtral": NemoChonk-Nano's mmproj) on one AMD GPU, its weights
// streamed: nothing of it stays on the card between pictures.
//
// The maths and the picture preparation are upstream's (engine/src/nemochonk/nc_mmproj.hpp, NcMmprojEncoder::encode_rgb), its float32 path: the
// activations stay float32 in every product.  Upstream's other path rounds them to bf16; in this tower that rounding alone turns some rows (flat areas of a
// picture) to a cosine of 0.7-0.9 against float32.  The output is upstream's too: ny rows of nx picture tokens with the projector's own
// v.token_embd.img_break row between two of them, n = nx * ny + ny - 1 (the prompt has [IMG] and [IMG_BREAK] there, then [IMG_END]).  Unlike
// upstream the activations stay on the card, the attention scores exist for a tile of queries at a time, and the blocks' weights (109 MB each) go
// file -> small pinned staging -> card on a thread of their own, two blocks on the card at once.
#pragma once

#include "gguf_lite.h"
#include "image_prep.h"

#include <string>
#include <vector>

namespace strata_vit {

bool gguf_is_pixtral(const Gguf& gg);

struct PixtralTimes {          // of the last picture, in ms
    double prepare = 0, total = 0;
    double read = 0, upload = 0;   // the weight thread's: reading the file, waiting for the copies to the card
    double wait = 0;               // the compute side's wait for a block that was not on the card yet
    double compute = 0;            // the rest of the card's work
    double peak_mib = 0;           // device memory allocated for the picture
};

class PixtralGpu {
public:
    bool open(const Gguf& gg, std::string& err);   // geometry and tensor shapes; reads no weights, allocates nothing on the card
    int out_dim() const { return out_; }
    // max_tokens > 0: a picture that would become more tokens is made smaller; 0: upstream's rule alone (longest side at most the file's 1540 px)
    bool encode(const ImageU8& src, int max_tokens, std::vector<float>& rows, int& n, int& nx, int& ny, PixtralTimes& t, std::string& err);

private:
    const Gguf* gg_ = nullptr;
    int H_ = 0, F_ = 0, layers_ = 0, heads_ = 0, hd_ = 0, patch_ = 0, merge_ = 2, out_ = 0, max_side_ = 0;
    float eps_ = 1e-5f, base_ = 10000.0f, mean_[3] = {}, std_[3] = {};
};

}  // namespace strata_vit
