#include "core/attention.h"

namespace armonia {
namespace core {

MultiHeadAttentionImpl::MultiHeadAttentionImpl(const AttentionConfig& config)
    : config_(config) {
    int64_t head_dim = config.hidden_size / config.num_heads;

    q_proj_ = register_module("q_proj",
        std::make_shared<LinearImpl>(config.hidden_size, config.hidden_size, false));
    k_proj_ = register_module("k_proj",
        std::make_shared<LinearImpl>(config.hidden_size, config.hidden_size, false));
    v_proj_ = register_module("v_proj",
        std::make_shared<LinearImpl>(config.hidden_size, config.hidden_size, false));
    o_proj_ = register_module("o_proj",
        std::make_shared<LinearImpl>(config.hidden_size, config.hidden_size, false));
    attn_dropout_ = register_module("attn_dropout",
        std::make_shared<torch::nn::DropoutImpl>(config.attn_dropout));
}

torch::Tensor MultiHeadAttentionImpl::forward(
    const torch::Tensor& hidden_states,
    const torch::Tensor& attention_mask,
    bool use_kv_cache) {

    auto device = hidden_states.device();
    int64_t batch_size = hidden_states.size(0);
    int64_t seq_len = hidden_states.size(1);
    int64_t num_heads = config_.num_heads;
    int64_t head_dim = config_.hidden_size / num_heads;

    auto q = q_proj_->forward(hidden_states);
    auto k = k_proj_->forward(hidden_states);
    auto v = v_proj_->forward(hidden_states);

    q = q.view({batch_size, seq_len, num_heads, head_dim}).transpose(1, 2);
    k = k.view({batch_size, seq_len, num_heads, head_dim}).transpose(1, 2);
    v = v.view({batch_size, seq_len, num_heads, head_dim}).transpose(1, 2);

    if (use_kv_cache) {
        k = torch::cat({k_cache_.to(device), k}, 2);
        v = torch::cat({v_cache_.to(device), v}, 2);
        k_cache_ = k;
        v_cache_ = v;
        cache_seq_len_ = k.size(2);
    }

    torch::Tensor attn_output;
    if (config_.use_flash && torch::cuda::is_available()) {
        attn_output = scaled_dot_product_attention(q, k, v, attention_mask);
    } else {
        auto scores = torch::matmul(q, k.transpose(-2, -1)) / std::sqrt(double(head_dim));
        if (attention_mask.defined()) {
            scores = scores + attention_mask;
        }
        if (config_.causal) {
            auto causal_mask = torch::triu(
                torch::full({scores.size(-2), scores.size(-1)}, -1e9, scores.device()),
                1);
            scores = scores + causal_mask;
        }
        auto attn_weights = torch::softmax(scores, -1);
        attn_weights = attn_dropout_->forward(attn_weights);
        attn_output = torch::matmul(attn_weights, v);
    }

    attn_output = attn_output.transpose(1, 2).contiguous();
    attn_output = attn_output.view({batch_size, seq_len, config_.hidden_size});
    return o_proj_->forward(attn_output);
}

torch::Tensor MultiHeadAttentionImpl::scaled_dot_product_attention(
    const torch::Tensor& q, const torch::Tensor& k,
    const torch::Tensor& v, const torch::Tensor& mask) {
    return torch::scaled_dot_product_attention(q, k, v, mask,
        config_.dropout, config_.causal);
}

void MultiHeadAttentionImpl::reset_kv_cache() {
    k_cache_ = torch::Tensor();
    v_cache_ = torch::Tensor();
    cache_seq_len_ = 0;
}

std::tuple<torch::Tensor, torch::Tensor> MultiHeadAttentionImpl::get_kv_cache() const {
    return {k_cache_, v_cache_};
}

void MultiHeadAttentionImpl::set_kv_cache(const torch::Tensor& k, const torch::Tensor& v) {
    k_cache_ = k;
    v_cache_ = v;
    cache_seq_len_ = k.size(2);
}

MusicalAttentionImpl::MusicalAttentionImpl(const AttentionConfig& config)
    : config_(config) {
    base_attention_ = register_module("base_attention",
        std::make_shared<MultiHeadAttentionImpl>(config));
    bar_bias_ = register_parameter("bar_bias",
        torch::zeros({config.num_heads, config.max_seq_len, config.max_seq_len}));
    pitch_bias_ = register_parameter("pitch_bias",
        torch::zeros({config.num_heads, config.max_seq_len, config.max_seq_len}));
}

torch::Tensor MusicalAttentionImpl::forward(
    const torch::Tensor& hidden_states,
    const torch::Tensor& bar_ids,
    const torch::Tensor& pitch_ids,
    const torch::Tensor& attention_mask) {

    int64_t seq_len = hidden_states.size(1);
    auto bar_bias_slice = bar_bias_.slice(1, 0, seq_len).slice(2, 0, seq_len);
    auto pitch_bias_slice = pitch_bias_.slice(1, 0, seq_len).slice(2, 0, seq_len);
    auto musical_bias = bar_bias_slice + pitch_bias_slice;

    auto combined_mask = attention_mask;
    if (combined_mask.defined()) {
        combined_mask = combined_mask + musical_bias.unsqueeze(0);
    } else {
        combined_mask = musical_bias.unsqueeze(0);
    }

    return base_attention_->forward(hidden_states, combined_mask, false);
}

} // namespace core
} // namespace armonia
