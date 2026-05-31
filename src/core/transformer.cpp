#include "core/transformer.h"

namespace armonia {
namespace core {

DecoderLayerImpl::DecoderLayerImpl(const TransformerConfig& config, int64_t layer_idx)
    : layer_idx_(layer_idx), config_(config) {
    input_norm_ = register_module(
        "input_norm_" + std::to_string(layer_idx),
        std::make_shared<LayerNormImpl>(config.hidden_size, config.layer_norm_eps));

    if (config.use_musical_attention) {
        AttentionConfig attn_config;
        attn_config.hidden_size = config.hidden_size;
        attn_config.num_heads = config.num_heads;
        attn_config.num_kv_heads = config.num_kv_heads;
        attn_config.dropout = config.attention_dropout;
        attn_config.causal = true;
        attn_config.max_seq_len = config.max_seq_len;
        attention_ = register_module(
            "attention_" + std::to_string(layer_idx),
            std::make_shared<MusicalAttentionImpl>(attn_config));
    } else {
        AttentionConfig attn_config;
        attn_config.hidden_size = config.hidden_size;
        attn_config.num_heads = config.num_heads;
        attn_config.num_kv_heads = config.num_kv_heads;
        attn_config.dropout = config.attention_dropout;
        attn_config.causal = true;
        attention_ = register_module(
            "attention_" + std::to_string(layer_idx),
            std::make_shared<MultiHeadAttentionImpl>(attn_config));
    }

    post_attn_norm_ = register_module(
        "post_attn_norm_" + std::to_string(layer_idx),
        std::make_shared<LayerNormImpl>(config.hidden_size, config.layer_norm_eps));

    feed_forward_ = register_module(
        "ffn_" + std::to_string(layer_idx),
        std::make_shared<FeedForwardImpl>(config.hidden_size, config.intermediate_size, config.dropout));

    dropout_ = register_module(
        "dropout_" + std::to_string(layer_idx),
        std::make_shared<torch::nn::DropoutImpl>(config.dropout));
}

torch::Tensor DecoderLayerImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& attention_mask,
    const torch::Tensor& bar_ids,
    const torch::Tensor& pitch_ids) {

    if (config_.pre_norm) {
        auto norm_x = input_norm_->forward(x);
        torch::Tensor attn_out;

        if (config_.use_musical_attention) {
            auto musical_attn = std::dynamic_pointer_cast<MusicalAttentionImpl>(attention_->ptr());
            attn_out = musical_attn->forward(norm_x, bar_ids, pitch_ids, attention_mask);
        } else {
            auto base_attn = std::dynamic_pointer_cast<MultiHeadAttentionImpl>(attention_->ptr());
            attn_out = base_attn->forward(norm_x, attention_mask, false);
        }

        auto h = x + dropout_->forward(attn_out);
        auto norm_h = post_attn_norm_->forward(h);
        auto ffn_out = feed_forward_->forward(norm_h);
        return h + dropout_->forward(ffn_out);
    } else {
        auto attn_out = attention_->forward(x, attention_mask, bar_ids, pitch_ids);
        auto h = x + dropout_->forward(attn_out);
        auto norm_h = input_norm_->forward(h);
        auto ffn_out = feed_forward_->forward(norm_h);
        auto out = h + dropout_->forward(ffn_out);
        return post_attn_norm_->forward(out);
    }
}

TransformerDecoderImpl::TransformerDecoderImpl(const TransformerConfig& config)
    : config_(config) {
    layers_.reserve(config.num_layers);
    for (int64_t i = 0; i < config.num_layers; ++i) {
        layers_.push_back(register_module(
            "layer_" + std::to_string(i),
            std::make_shared<DecoderLayerImpl>(config, i)));
    }
    final_norm_ = register_module("final_norm",
        std::make_shared<LayerNormImpl>(config.hidden_size, config.layer_norm_eps));
}

torch::Tensor TransformerDecoderImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& attention_mask,
    const torch::Tensor& bar_ids,
    const torch::Tensor& pitch_ids) {

    auto h = x;
    for (auto& layer : layers_) {
        h = layer->forward(h, attention_mask, bar_ids, pitch_ids);
    }
    return final_norm_->forward(h);
}

} // namespace core
} // namespace armonia
