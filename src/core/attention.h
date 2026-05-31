#pragma once
#include <torch/torch.h>
#include <memory>

namespace armonia {
namespace core {

struct AttentionConfig {
    int64_t hidden_size = 1280;
    int64_t num_heads = 20;
    int64_t num_kv_heads = 20;
    double dropout = 0.0;
    double attn_dropout = 0.0;
    bool causal = true;
    bool use_flash = true;
    int64_t max_seq_len = 2048;
};

class MultiHeadAttentionImpl : public torch::nn::Module {
public:
    explicit MultiHeadAttentionImpl(const AttentionConfig& config);
    torch::Tensor forward(
        const torch::Tensor& hidden_states,
        const torch::Tensor& attention_mask = {},
        bool use_kv_cache = false
    );
    void reset_kv_cache();
    std::tuple<torch::Tensor, torch::Tensor> get_kv_cache() const;
    void set_kv_cache(const torch::Tensor& k, const torch::Tensor& v);
private:
    AttentionConfig config_;
    Linear q_proj_{nullptr};
    Linear k_proj_{nullptr};
    Linear v_proj_{nullptr};
    Linear o_proj_{nullptr};
    torch::nn::Dropout attn_dropout_{nullptr};
    torch::Tensor k_cache_;
    torch::Tensor v_cache_;
    int64_t cache_seq_len_{0};

    torch::Tensor scaled_dot_product_attention(
        const torch::Tensor& q,
        const torch::Tensor& k,
        const torch::Tensor& v,
        const torch::Tensor& mask
    );
};
TORCH_MODULE(MultiHeadAttention);

class MusicalAttentionImpl : public torch::nn::Module {
public:
    explicit MusicalAttentionImpl(const AttentionConfig& config);
    torch::Tensor forward(
        const torch::Tensor& hidden_states,
        const torch::Tensor& bar_ids,
        const torch::Tensor& pitch_ids,
        const torch::Tensor& attention_mask = {}
    );
private:
    MultiHeadAttention base_attention_{nullptr};
    torch::nn::Parameter bar_bias_;
    torch::nn::Parameter pitch_bias_;
    AttentionConfig config_;
};
TORCH_MODULE(MusicalAttention);

} // namespace core
} // namespace armonia
