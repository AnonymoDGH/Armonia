#pragma once
#include <torch/torch.h>
#include <string>
#include <vector>
#include <memory>
#include "model/model.h"
#include "model/tokenizer.h"

namespace armonia {
namespace inference {

struct GenerationConfig {
    int64_t max_new_tokens = 1024;
    int64_t min_new_tokens = 32;
    double temperature = 0.8;
    double top_p = 0.9;
    int64_t top_k = 40;
    int64_t repetition_penalty = 1;
    double repetition_penalty_scope = 1.1;
    int64_t num_return_sequences = 1;
    bool do_sample = true;
    int64_t pad_token_id = 0;
    int64_t bos_token_id = 1;
    int64_t eos_token_id = 2;
    int64_t max_seq_len = 1024;
};

struct GenerationResult {
    std::vector<std::string> sequences;
    std::vector<std::vector<int64_t>> token_ids;
    std::vector<double> scores;
    std::string abc_notation;
    std::string prompt_used;
    double generation_time_ms;
};

class GeneratorImpl {
public:
    explicit GeneratorImpl(
        model::ArmoniaModel model,
        std::shared_ptr<model::ABCTokenizerImpl> tokenizer,
        const GenerationConfig& config = {});
    ~GeneratorImpl() = default;

    GenerationResult generate(const std::string& prompt);
    std::vector<GenerationResult> generate_batch(
        const std::vector<std::string>& prompts);

    void set_config(const GenerationConfig& config) { config_ = config; }
    GenerationConfig get_config() const { return config_; }

    std::string generate_to_abc(const std::string& prompt);
    std::string generate_to_musicxml(const std::string& prompt);
    std::string generate_to_midi(const std::string& prompt);

private:
    model::ArmoniaModel model_;
    std::shared_ptr<model::ABCTokenizerImpl> tokenizer_;
    GenerationConfig config_;

    torch::Tensor sample(
        const torch::Tensor& logits,
        const torch::Tensor& input_ids);
    torch::Tensor top_p_filtering(
        const torch::Tensor& logits, double top_p);
    torch::Tensor top_k_filtering(
        const torch::Tensor& logits, int64_t top_k);
    torch::Tensor apply_temperature(
        const torch::Tensor& logits, double temp);
    torch::Tensor apply_repetition_penalty(
        const torch::Tensor& logits,
        const torch::Tensor& input_ids,
        double penalty);
    std::string format_abc_output(const std::string& raw);
    bool contains_eos(const torch::Tensor& ids) const;
};

using Generator = std::shared_ptr<GeneratorImpl>;

} // namespace inference
} // namespace armonia
