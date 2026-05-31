#pragma once
#include <torch/torch.h>
#include <memory>

namespace armonia {
namespace model {

struct PatchEncoderConfig {
    int64_t hidden_size = 1280;
    int64_t patch_size = 16;
    int64_t max_seq_len = 2048;
    double dropout = 0.1;
};

class PatchEncoderImpl : public torch::nn::Module {
public:
    explicit PatchEncoderImpl(const PatchEncoderConfig& config);
    torch::Tensor forward(const torch::Tensor& token_ids, const torch::Tensor& attention_mask = {});
    torch::Tensor patchify(const torch::Tensor& token_embeddings);
    torch::Tensor unpatchify(const torch::Tensor& patch_embeddings, int64_t seq_len);
    int64_t patch_size() const { return config_.patch_size; }
    int64_t num_patches(int64_t seq_len) const;
private:
    PatchEncoderConfig config_;
    torch::nn::Linear patch_linear_{nullptr};
    torch::nn::LayerNorm patch_norm_{nullptr};
    torch::nn::Embedding bar_position_emb_{nullptr};
    torch::nn::Dropout dropout_{nullptr};
    torch::Tensor causal_padding_;
};
TORCH_MODULE(PatchEncoder);

class BarStreamPatchingImpl : public torch::nn::Module {
public:
    explicit BarStreamPatchingImpl(const PatchEncoderConfig& config);
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> forward(
        const torch::Tensor& note_embeddings,
        const torch::Tensor& bar_indices,
        const torch::Tensor& segment_ids);
    torch::Tensor reconstruct_from_patches(
        const torch::Tensor& patch_outputs,
        const torch::Tensor& bar_indices,
        int64_t original_seq_len);
private:
    PatchEncoder patch_encoder_{nullptr};
};
TORCH_MODULE(BarStreamPatching);

} // namespace model
} // namespace armonia
