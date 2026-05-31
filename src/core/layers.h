#pragma once
#include <torch/torch.h>
#include <memory>

namespace armonia {
namespace core {

class LayerNormImpl : public torch::nn::Module {
public:
    explicit LayerNormImpl(int64_t hidden_size, double eps = 1e-5);
    torch::Tensor forward(const torch::Tensor& x);
private:
    torch::nn::Parameter weight_;
    torch::nn::Parameter bias_;
    double eps_;
};
TORCH_MODULE(LayerNorm);

class LinearImpl : public torch::nn::Module {
public:
    explicit LinearImpl(int64_t in_features, int64_t out_features, bool bias = true);
    torch::Tensor forward(const torch::Tensor& x);
    int64_t in_features() const { return in_features_; }
    int64_t out_features() const { return out_features_; }
private:
    int64_t in_features_;
    int64_t out_features_;
    torch::nn::Parameter weight_;
    torch::nn::Parameter bias_;
};
TORCH_MODULE(Linear);

class EmbeddingImpl : public torch::nn::Module {
public:
    explicit EmbeddingImpl(int64_t vocab_size, int64_t dim);
    torch::Tensor forward(const torch::Tensor& indices);
    torch::Tensor weight() const { return weight_; }
private:
    int64_t vocab_size_;
    int64_t dim_;
    torch::nn::Parameter weight_;
};
TORCH_MODULE(Embedding);

class FeedForwardImpl : public torch::nn::Module {
public:
    explicit FeedForwardImpl(int64_t hidden_size, int64_t intermediate_size, double dropout = 0.1);
    torch::Tensor forward(const torch::Tensor& x);
private:
    Linear gate_proj_{nullptr};
    Linear up_proj_{nullptr};
    Linear down_proj_{nullptr};
    torch::nn::Dropout dropout_layer_{nullptr};
};
TORCH_MODULE(FeedForward);

class PositionalEmbeddingImpl : public torch::nn::Module {
public:
    explicit PositionalEmbeddingImpl(int64_t max_seq_len, int64_t dim);
    torch::Tensor forward(int64_t seq_len);
private:
    int64_t max_seq_len_;
    int64_t dim_;
    torch::Tensor pe_;
};
TORCH_MODULE(PositionalEmbedding);

} // namespace core
} // namespace armonia
