#pragma once
#include <torch/torch.h>
#include <memory>
#include "model/model.h"
#include "training/dataset.h"
#include "training/optimizer.h"

namespace armonia {
namespace training {

struct DPOConfig {
    double beta = 0.1;
    double lambda = 10.0;
    int64_t optimization_steps = 10000;
    double learning_rate = 1e-6;
    int64_t data_select_portion = 3;
    std::string reference_model_path;
    std::string clamps_checkpoint_path;
    std::string output_dir = "output/rl/";
    int64_t log_interval = 50;
    int64_t save_interval = 1000;
    int64_t batch_size = 4;
    int64_t max_seq_len = 1024;
};

class DPOTrainerImpl {
public:
    explicit DPOTrainerImpl(
        model::ArmoniaModel policy_model,
        model::ArmoniaModel reference_model,
        const DPOConfig& config);
    ~DPOTrainerImpl() = default;

    void train();
    torch::Tensor compute_dpo_loss(
        const torch::Tensor& policy_chosen_logps,
        const torch::Tensor& policy_rejected_logps,
        const torch::Tensor& ref_chosen_logps,
        const torch::Tensor& ref_rejected_logps);
    void save_policy(const std::string& path);
    void load_policy(const std::string& path);
    void generate_preference_data(
        const std::vector<std::string>& prompts,
        int64_t num_samples_per_prompt);

private:
    model::ArmoniaModel policy_model_;
    model::ArmoniaModel reference_model_;
    DPOConfig config_;
    AdamW optimizer_;
    int64_t global_step_{0};

    std::tuple<torch::Tensor, torch::Tensor> compute_log_probs(
        model::ArmoniaModel model,
        const torch::Tensor& input_ids,
        const torch::Tensor& attention_mask,
        const torch::Tensor& labels);
    std::vector<std::pair<std::string, std::string>> sample_preferences(
        const std::string& prompt, int64_t num_samples);
    double clamps_score(const std::string& abc_text);
};

using DPOTrainer = std::shared_ptr<DPOTrainerImpl>;

} // namespace training
} // namespace armonia
