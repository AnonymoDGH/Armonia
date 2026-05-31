#include "core/layers.h"

namespace armonia {
namespace core {

LayerNormImpl::LayerNormImpl(int64_t hidden_size, double eps)
    : eps_(eps) {
    weight_ = register_parameter("weight", torch::ones(hidden_size));
    bias_ = register_parameter("bias", torch::zeros(hidden_size));
}

torch::Tensor LayerNormImpl::forward(const torch::Tensor& x) {
    return torch::layer_norm(x, {x.size(-1)}, weight_, bias_, eps_);
}

LinearImpl::LinearImpl(int64_t in_features, int64_t out_features, bool bias)
    : in_features_(in_features), out_features_(out_features) {
    weight_ = register_parameter("weight",
        torch::randn({out_features, in_features}) * std::sqrt(2.0 / in_features));
    if (bias) {
        bias_ = register_parameter("bias", torch::zeros(out_features));
    }
}

torch::Tensor LinearImpl::forward(const torch::Tensor& x) {
    if (bias_.defined()) {
        return torch::linear(x, weight_, bias_);
    }
    return torch::linear(x, weight_);
}

EmbeddingImpl::EmbeddingImpl(int64_t vocab_size, int64_t dim)
    : vocab_size_(vocab_size), dim_(dim) {
    weight_ = register_parameter("weight",
        torch::randn({vocab_size, dim}) * std::sqrt(2.0 / dim));
}

torch::Tensor EmbeddingImpl::forward(const torch::Tensor& indices) {
    return torch::embedding(weight_, indices);
}

FeedForwardImpl::FeedForwardImpl(int64_t hidden_size, int64_t intermediate_size, double dropout) {
    gate_proj_ = register_module("gate_proj",
        std::make_shared<LinearImpl>(hidden_size, intermediate_size, false));
    up_proj_ = register_module("up_proj",
        std::make_shared<LinearImpl>(hidden_size, intermediate_size, false));
    down_proj_ = register_module("down_proj",
        std::make_shared<LinearImpl>(intermediate_size, hidden_size, false));
    dropout_layer_ = register_module("dropout",
        std::make_shared<torch::nn::DropoutImpl>(dropout));
}

torch::Tensor FeedForwardImpl::forward(const torch::Tensor& x) {
    auto gate = torch::silu(gate_proj_->forward(x));
    auto up = up_proj_->forward(x);
    return dropout_layer_->forward(down_proj_->forward(gate * up));
}

PositionalEmbeddingImpl::PositionalEmbeddingImpl(int64_t max_seq_len, int64_t dim)
    : max_seq_len_(max_seq_len), dim_(dim) {
    pe_ = torch::zeros({max_seq_len, dim});
    auto position = torch::arange(0, max_seq_len, torch::kFloat).unsqueeze(1);
    auto div_term = torch::exp(torch::arange(0, dim, 2, torch::kFloat) *
        -(std::log(10000.0) / dim));
    pe_.slice(1, 0, torch::kNone, 2) = torch::sin(position * div_term);
    pe_.slice(1, 1, torch::kNone, 2) = torch::cos(position * div_term);
    pe_ = pe_.unsqueeze(0);
    register_buffer("pe", pe_);
}

torch::Tensor PositionalEmbeddingImpl::forward(int64_t seq_len) {
    return pe_.slice(1, 0, seq_len).clone();
}

} // namespace core
} // namespace armonia
