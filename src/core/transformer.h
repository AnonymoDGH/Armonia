#pragma once
#include <torch/torch.h>
#include <memory>
#include <vector>
#include "core/layers.h"
#include "core/attention.h"

namespace armonia {
namespace core {

struct TransformerConfig {
    int64_t hidden_size = 1280;
    int64_t intermediate_size = 5120;
    int64_t num_layers = 20;
    int64_t num_heads = 20;
    int64_t num_kv_heads = 20;
    double dropout = 0.1;
    double attention_dropout = 0.0;
    std::string activation = "silu";
    bool use_musical_attention = true;
    int64_t max_seq_len = 2048;
    double layer_norm_eps = 1e-5;
    bool pre_norm = true;
};

class DecoderLayerImpl : public torch::nn::Module {
public:
    explicit DecoderLayerImpl(const TransformerConfig& config, int64_t layer_idx);
    torch::Tensor forward(
        const torch::Tensor& x,
        const torch::Tensor& attention_mask = {},
        const torch::Tensor& bar_ids = {},
        const torch::Tensor& pitch_ids = {}
    );
private:
    int64_t layer_idx_;
    TransformerConfig config_;
    LayerNorm input_norm_{nullptr};
    LayerNorm post_attn_norm_{nullptr};
    MultiHeadAttention attention_{nullptr};
    FeedForward feed_forward_{nullptr};
    torch::nn::Dropout dropout_{nullptr};
};
TORCH_MODULE(DecoderLayer);

class TransformerDecoderImpl : public torch::nn::Module {
public:
    explicit TransformerDecoderImpl(const TransformerConfig& config);
    torch::Tensor forward(
        const torch::Tensor& x,
        const torch::Tensor& attention_mask = {},
        const torch::Tensor& bar_ids = {},
        const torch::Tensor& pitch_ids = {}
    );
    int64_t num_layers() const { return config_.num_layers; }
    int64_t hidden_size() const { return config_.hidden_size; }
    std::vector<DecoderLayer> layers() const { return layers_; }
private:
    TransformerConfig config_;
    std::vector<DecoderLayer> layers_;
    LayerNorm final_norm_{nullptr};
};
TORCH_MODULE(TransformerDecoder);

} // namespace core
} // namespace armonia
