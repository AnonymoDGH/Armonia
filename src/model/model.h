#pragma once
#include <torch/torch.h>
#include <memory>
#include "core/transformer.h"
#include "core/layers.h"
#include "model/tokenizer.h"
#include "model/patch_encoder.h"

namespace armonia {
namespace model {

struct ModelConfig {
    int64_t vocab_size = 2000;
    int64_t hidden_size = 1280;
    int64_t intermediate_size = 5120;
    int64_t num_layers = 20;
    int64_t patch_level_layers = 20;
    int64_t character_level_layers = 6;
    int64_t num_heads = 20;
    int64_t num_kv_heads = 20;
    int64_t patch_size = 16;
    int64_t max_seq_len = 1024;
    double dropout = 0.1;
    double attention_dropout = 0.0;
    double layer_norm_eps = 1e-5;
    bool use_musical_attention = true;
    bool pre_norm = true;
    std::string activation = "silu";

    static ModelConfig get_config(const std::string& size) {
        ModelConfig cfg;
        if (size == "small") {
            cfg.hidden_size = 768; cfg.intermediate_size = 3072;
            cfg.num_layers = 12; cfg.patch_level_layers = 12;
            cfg.character_level_layers = 3; cfg.num_heads = 12;
            cfg.max_seq_len = 2048;
        } else if (size == "medium") {
            cfg.hidden_size = 1024; cfg.intermediate_size = 4096;
            cfg.num_layers = 16; cfg.patch_level_layers = 16;
            cfg.character_level_layers = 3; cfg.num_heads = 16;
            cfg.max_seq_len = 2048;
        } else if (size == "large") {
            cfg.hidden_size = 1280; cfg.intermediate_size = 5120;
            cfg.num_layers = 20; cfg.patch_level_layers = 20;
            cfg.character_level_layers = 6; cfg.num_heads = 20;
            cfg.max_seq_len = 1024;
        } else if (size == "xl") {
            cfg.hidden_size = 2048; cfg.intermediate_size = 8192;
            cfg.num_layers = 32; cfg.patch_level_layers = 32;
            cfg.character_level_layers = 8; cfg.num_heads = 32;
            cfg.max_seq_len = 2048;
        }
        return cfg;
    }

    int64_t total_parameters() const {
        return (vocab_size * hidden_size) +
               (num_layers * (4 * hidden_size * hidden_size * 3 +
               3 * hidden_size * intermediate_size)) +
               (hidden_size * vocab_size);
    }
};

class ArmoniaModelImpl : public torch::nn::Module {
public:
    explicit ArmoniaModelImpl(const ModelConfig& config);
    torch::Tensor forward(
        const torch::Tensor& input_ids,
        const torch::Tensor& attention_mask = {},
        const torch::Tensor& bar_ids = {},
        const torch::Tensor& pitch_ids = {}
    );
    torch::Tensor generate_next_token(
        const torch::Tensor& input_ids,
        const torch::Tensor& attention_mask = {},
        const torch::Tensor& bar_ids = {},
        const torch::Tensor& pitch_ids = {}
    );
    void reset_cache();
    bool is_cuda() const;
    int64_t count_parameters() const;

    ModelConfig config() const { return config_; }
    std::shared_ptr<ABCTokenizerImpl> tokenizer() const { return tokenizer_; }
    void set_tokenizer(std::shared_ptr<ABCTokenizerImpl> tok) { tokenizer_ = tok; }

private:
    ModelConfig config_;
    Embedding token_embedding_{nullptr};
    PositionalEmbedding positional_embedding_{nullptr};
    BarStreamPatching bar_patching_{nullptr};
    core::TransformerDecoder patch_level_decoder_{nullptr};
    core::TransformerDecoder character_level_decoder_{nullptr};
    Linear lm_head_{nullptr};
    torch::nn::Dropout embedding_dropout_{nullptr};
    std::shared_ptr<ABCTokenizerImpl> tokenizer_;

    torch::Tensor compute_logits(const torch::Tensor& hidden_states);
    torch::Tensor hierarchical_forward(
        const torch::Tensor& token_embeds,
        const torch::Tensor& attention_mask,
        const torch::Tensor& bar_ids,
        const torch::Tensor& pitch_ids
    );
};
TORCH_MODULE(ArmoniaModel);

} // namespace model
} // namespace armonia
