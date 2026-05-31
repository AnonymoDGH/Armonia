#include "model/patch_encoder.h"

namespace armonia {
namespace model {

PatchEncoderImpl::PatchEncoderImpl(const PatchEncoderConfig& config)
    : config_(config) {
    patch_linear_ = register_module("patch_linear",
        std::make_shared<torch::nn::LinearImpl>(config.hidden_size * config.patch_size, config.hidden_size));
    patch_norm_ = register_module("patch_norm",
        std::make_shared<torch::nn::LayerNormImpl>(
            torch::nn::LayerNormOptions({config.hidden_size})));
    bar_position_emb_ = register_module("bar_position_emb",
        std::make_shared<torch::nn::EmbeddingImpl>(
            torch::nn::EmbeddingOptions(config.max_seq_len, config.hidden_size)));
    dropout_ = register_module("dropout",
        std::make_shared<torch::nn::DropoutImpl>(config.dropout));
}

torch::Tensor PatchEncoderImpl::patchify(const torch::Tensor& token_embeddings) {
    int64_t batch_size = token_embeddings.size(0);
    int64_t seq_len = token_embeddings.size(1);
    int64_t hidden_size = token_embeddings.size(2);
    int64_t ps = config_.patch_size;

    int64_t num_patches = (seq_len + ps - 1) / ps;
    int64_t padded_len = num_patches * ps;
    auto padded = torch::zeros({batch_size, padded_len, hidden_size},
        token_embeddings.options());
    padded.slice(1, 0, seq_len) = token_embeddings;

    auto patches = padded.view({batch_size, num_patches, ps * hidden_size});
    auto patch_emb = patch_linear_->forward(patches);
    patch_emb = patch_norm_->forward(patch_emb);
    return patch_emb;
}

torch::Tensor PatchEncoderImpl::unpatchify(const torch::Tensor& patch_embeddings, int64_t seq_len) {
    int64_t batch_size = patch_embeddings.size(0);
    int64_t num_patches = patch_embeddings.size(1);
    int64_t hidden_size = config_.hidden_size;
    int64_t ps = config_.patch_size;

    auto flat = torch::nn::Linear(
        torch::nn::LinearOptions(config_.hidden_size, ps * hidden_size)
            .bias(false));
    flat->to(patch_embeddings.device());

    auto patches = flat->forward(patch_embeddings);
    auto output = patches.view({batch_size, num_patches * ps, hidden_size});
    return output.slice(1, 0, seq_len);
}

int64_t PatchEncoderImpl::num_patches(int64_t seq_len) const {
    return (seq_len + config_.patch_size - 1) / config_.patch_size;
}

torch::Tensor PatchEncoderImpl::forward(
    const torch::Tensor& token_ids, const torch::Tensor& attention_mask) {
    auto emb = bar_position_emb_->forward(token_ids);
    auto patches = patchify(emb);
    return dropout_->forward(patches);
}

BarStreamPatchingImpl::BarStreamPatchingImpl(const PatchEncoderConfig& config) {
    patch_encoder_ = register_module("patch_encoder",
        std::make_shared<PatchEncoderImpl>(config));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> BarStreamPatchingImpl::forward(
    const torch::Tensor& note_embeddings,
    const torch::Tensor& bar_indices,
    const torch::Tensor& segment_ids) {

    auto patch_embeds = patch_encoder_->patchify(note_embeddings);
    auto bar_pos = bar_indices.to(torch::kLong);
    auto bar_embeds = patch_encoder_->bar_position_emb_->forward(bar_pos);
    return {patch_embeds + bar_embeds, bar_indices, segment_ids};
}

torch::Tensor BarStreamPatchingImpl::reconstruct_from_patches(
    const torch::Tensor& patch_outputs,
    const torch::Tensor& bar_indices,
    int64_t original_seq_len) {
    return patch_encoder_->unpatchify(patch_outputs, original_seq_len);
}

} // namespace model
} // namespace armonia
