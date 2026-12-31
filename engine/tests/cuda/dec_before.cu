// The BF16 products as they are without dec_products (every width through native_bf16.cu's own kernels), for tests/cuda/dec_parity.cu.
#define STRATA_BF16_BEFORE 1
#define bf16_gemv_fp32_mmvf before_mmvf
#define bf16_gemv_fp32_mmvf_multi before_mmvf_multi
#define bf16_gemv_fp32_mmvf_multi_aux before_mmvf_multi_aux
#define bf16_gemv_fp32_mmvf_cols before_mmvf_cols
#include "../../src/kernels/cuda/native_bf16.cu"

// The shared expert as six launches: gate, up, SwiGLU, down, the scalar gate, its sigmoid with the scaling (shared_expert.cu's BF16 path).
namespace strata::kernels {
namespace {
__global__ void before_swiglu(const float* gate, const float* up, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __fdividef(gate[i], 1.0f + __expf(-gate[i])) * up[i];
}
__global__ void before_scale(float4* __restrict__ out4, const float* __restrict__ g, int n4) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-__ldg(g + t)));
        float4 v = out4[(size_t) t * n4 + i];
        v.x *= gt; v.y *= gt; v.z *= gt; v.w *= gt;
        out4[(size_t) t * n4 + i] = v;
    }
}
}  // namespace
void before_scale_rows(float* out, const float* g, int n_embd, int n_tok, void* stream) {
    before_scale<<<dim3((unsigned) ((n_embd / 4 + 127) / 128), (unsigned) n_tok), 128, 0, (cudaStream_t) stream>>>(reinterpret_cast<float4*>(out), g, n_embd / 4);
}
void before_shared(int n_tok, const float* x, const uint16_t* wg, const uint16_t* wu, const uint16_t* wd, const uint16_t* wi, float* gate, float* up, float* g,
                   float* out, int n_embd, int n_ff, void* stream) {
    const cudaStream_t cs = (cudaStream_t) stream;
    before_mmvf_multi(x, n_embd, wg, gate, n_ff, n_embd, n_ff, n_tok, stream);
    before_mmvf_multi(x, n_embd, wu, up, n_ff, n_embd, n_ff, n_tok, stream);
    before_swiglu<<<(unsigned) ((n_ff * n_tok + 127) / 128), 128, 0, cs>>>(gate, up, gate, n_ff * n_tok);
    before_mmvf_multi(gate, n_ff, wd, out, n_embd, n_ff, n_embd, n_tok, stream);
    before_mmvf_multi(x, n_embd, wi, g, 1, n_embd, 1, n_tok, stream);
    before_scale<<<dim3((unsigned) ((n_embd / 4 + 127) / 128), (unsigned) n_tok), 128, 0, cs>>>(reinterpret_cast<float4*>(out), g, n_embd / 4);
}
}  // namespace strata::kernels
