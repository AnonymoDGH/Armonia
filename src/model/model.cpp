#include "model/model.h"

namespace armonia {
namespace model {

ArmoniaModelImpl::ArmoniaModelImpl(const ModelConfig& config)
    : config_(config) {
    token_embedding_ = register_module("token_embedding",
        std::make_shared<EmbeddingImpl>(config.vocab_size, config.hidden_size));

    positional_embedding_ = register_module("positional_embedding",
        std::make_shared<PositionalEmbeddingImpl>(config.max_seq_len, config.hidden_size));

    PatchEncoderConfig patch_cfg;
    patch_cfg.hidden_size = config.hidden_size;
    patch_cfg.patch_size = config.patch_size;
    patch_cfg.max_seq_len = config.max_seq_len;
    patch_cfg.dropout = config.dropout;
    bar_patching_ = register_module("bar_patching",
        std::make_shared<BarStreamPatchingImpl>(patch_cfg));

    core::TransformerConfig dec_cfg;
    dec_cfg.hidden_size = config.hidden_size;
    dec_cfg.intermediate_size = config.intermediate_size;
    dec_cfg.num_layers = config.patch_level_layers;
    dec_cfg.num_heads = config.num_heads;
    dec_cfg.num_kv_heads = config.num_kv_heads;
    dec_cfg.dropout = config.dropout;
    dec_cfg.attention_dropout = config.attention_dropout;
    dec_cfg.use_musical_attention = config.use_musical_attention;
    dec_cfg.max_seq_len = config.max_seq_len;
    dec_cfg.layer_norm_eps = config.layer_norm_eps;
    dec_cfg.pre_norm = config.pre_norm;
    dec_cfg.activation = config.activation;

    patch_level_decoder_ = register_module("patch_level_decoder",
        std::make_shared<core::TransformerDecoderImpl>(dec_cfg));

    dec_cfg.num_layers = config.character_level_layers;
    character_level_decoder_ = register_module("character_level_decoder",
        std::make_shared<core::TransformerDecoderImpl>(dec_cfg));

    lm_head_ = register_module("lm_head",
        std::make_shared<LinearImpl>(config.hidden_size, config.vocab_size, false));

    embedding_dropout_ = register_module("embedding_dropout",
        std::make_shared<torch::nn::DropoutImpl>(config.dropout));
}

bool ArmoniaModelImpl::is_cuda() const {
    return token_embedding_->weight().device().is_cuda();
}

int64_t ArmoniaModelImpl::count_parameters() const {
    int64_t total = 0;
    for (const auto& p : parameters()) {
        total += p.numel();
    }
    return total;
}

torch::Tensor ArmoniaModelImpl::compute_logits(const torch::Tensor& hidden_states) {
    return lm_head_->forward(hidden_states);
}

torch::Tensor ArmoniaModelImpl::hierarchical_forward(
    const torch::Tensor& token_embeds,
    const torch::Tensor& attention_mask,
    const torch::Tensor& bar_ids,
    const torch::Tensor& pitch_ids) {

    auto patched = bar_patching_->forward(token_embeds, bar_ids, pitch_ids);
    auto patch_outputs = std::get<0>(patched);

    auto decoded_patches = patch_level_decoder_->forward(
        patch_outputs, attention_mask, bar_ids, pitch_ids);

    auto output_embeds = bar_patching_->reconstruct_from_patches(
        decoded_patches, bar_ids, token_embeds.size(1));

    auto final_embeds = character_level_decoder_->forward(
        output_embeds, attention_mask, bar_ids, pitch_ids);

    return final_embeds;
}

torch::Tensor ArmoniaModelImpl::forward(
    const torch::Tensor& input_ids,
    const torch::Tensor& attention_mask,
    const torch::Tensor& bar_ids,
    const torch::Tensor& pitch_ids) {

    auto token_embeds = token_embedding_->forward(input_ids);
    auto pos_embeds = positional_embedding_->forward(input_ids.size(1));
    token_embeds = token_embeds + pos_embeds;
    token_embeds = embedding_dropout_->forward(token_embeds);

    auto final_embeds = hierarchical_forward(
        token_embeds, attention_mask, bar_ids, pitch_ids);

    return compute_logits(final_embeds);
}

torch::Tensor ArmoniaModelImpl::generate_next_token(
    const torch::Tensor& input_ids,
    const torch::Tensor& attention_mask,
    const torch::Tensor& bar_ids,
    const torch::Tensor& pitch_ids) {

    auto logits = forward(input_ids, attention_mask, bar_ids, pitch_ids);
    return logits.slice(1, -1, torch::kNone).squeeze(1);
}

void ArmoniaModelImpl::reset_cache() {
    for (auto& p : modules()) {
        if (auto attn = std::dynamic_pointer_cast<core::MultiHeadAttentionImpl>(p.ptr())) {
            attn->reset_kv_cache();
        }
    }
}

} // namespace model
} // namespace armonia
