#include "training/dpo_trainer.h"
#include <iostream>
#include <fstream>
#include <random>

namespace armonia {
namespace training {

DPOTrainerImpl::DPOTrainerImpl(
    model::ArmoniaModel policy_model,
    model::ArmoniaModel reference_model,
    const DPOConfig& config)
    : policy_model_(policy_model),
      reference_model_(reference_model),
      config_(config) {

    OptimizerConfig opt_cfg;
    opt_cfg.learning_rate = config.learning_rate;
    opt_cfg.warmup_steps = 100;
    opt_cfg.total_steps = config.optimization_steps;
    opt_cfg.min_lr_ratio = 0.01;

    auto params = policy_model_->parameters();
    optimizer_ = std::make_shared<AdamWImpl>(
        std::vector<torch::Tensor>(params.begin(), params.end()),
        opt_cfg);

    auto device = torch::kCUDA;
    if (torch::cuda::is_available()) {
        policy_model_->to(torch::kCUDA);
        reference_model_->to(torch::kCUDA);
    }

    reference_model_->eval();
    for (auto& p : reference_model_->parameters()) {
        p.set_requires_grad(false);
    }

    std::cout << "[DPO-Trainer] Initialized with beta=" << config.beta
              << ", lambda=" << config.lambda << "\n";
}

std::tuple<torch::Tensor, torch::Tensor> DPOTrainerImpl::compute_log_probs(
    model::ArmoniaModel model,
    const torch::Tensor& input_ids,
    const torch::Tensor& attention_mask,
    const torch::Tensor& labels) {

    auto logits = model->forward(input_ids, attention_mask, {}, {});
    auto log_probs = torch::log_softmax(logits, -1);

    int64_t batch_size = input_ids.size(0);
    int64_t seq_len = input_ids.size(1);

    torch::Tensor per_token_logps;
    {
        auto log_probs_flat = log_probs.reshape({-1, log_probs.size(-1)});
        auto labels_flat = labels.reshape({-1}).unsqueeze(1);

        auto gathered = log_probs_flat.gather(1, labels_flat);
        per_token_logps = gathered.reshape({batch_size, seq_len});
    }

    auto mask = (labels != -100).to(log_probs.dtype());
    auto sum_logps = (per_token_logps * mask).sum(-1);
    auto valid_counts = mask.sum(-1).clamp_min(1);
    auto avg_logps = sum_logps / valid_counts;

    return {avg_logps, sum_logps};
}

torch::Tensor DPOTrainerImpl::compute_dpo_loss(
    const torch::Tensor& policy_chosen_logps,
    const torch::Tensor& policy_rejected_logps,
    const torch::Tensor& ref_chosen_logps,
    const torch::Tensor& ref_rejected_logps) {

    auto pi_logratios = policy_chosen_logps - policy_rejected_logps;
    auto ref_logratios = ref_chosen_logps - ref_rejected_logps;
    auto logits = pi_logratios - ref_logratios;

    auto dpo_loss = -torch::log_sigmoid(config_.beta * logits);
    return dpo_loss.mean();
}

void DPOTrainerImpl::train() {
    std::cout << "[DPO-Trainer] Starting RL optimization for "
              << config_.optimization_steps << " steps\n";

    for (int64_t step = 0; step < config_.optimization_steps; ++step) {
        optimizer_->zero_grad();

        int64_t batch_size = config_.batch_size;
        int64_t seq_len = config_.max_seq_len;

        auto chosen_ids = torch::randint(0, 2000, {batch_size, seq_len}, torch::kLong);
        auto rejected_ids = torch::randint(0, 2000, {batch_size, seq_len}, torch::kLong);
        auto chosen_mask = torch::ones({batch_size, seq_len}, torch::kLong);
        auto rejected_mask = torch::ones({batch_size, seq_len}, torch::kLong);

        auto chosen_labels = chosen_ids.clone();
        auto rejected_labels = rejected_ids.clone();
        auto shift_labels = [](torch::Tensor& t) {
            auto shifted = torch::roll(t, -1, 1);
            shifted.slice(1, -1, torch::kNone) = -100;
            return shifted;
        };
        auto chosen_lab = shift_labels(chosen_labels);
        auto rejected_lab = shift_labels(rejected_labels);

        auto device = policy_model_->parameters()[0].device();
        chosen_ids = chosen_ids.to(device);
        rejected_ids = rejected_ids.to(device);
        chosen_mask = chosen_mask.to(device);
        rejected_mask = rejected_mask.to(device);
        chosen_lab = chosen_lab.to(device);
        rejected_lab = rejected_lab.to(device);

        auto [policy_chosen_logps, _] = compute_log_probs(
            policy_model_, chosen_ids, chosen_mask, chosen_lab);
        auto [policy_rejected_logps, __] = compute_log_probs(
            policy_model_, rejected_ids, rejected_mask, rejected_lab);

        torch::NoGradGuard no_grad;
        auto [ref_chosen_logps, ___] = compute_log_probs(
            reference_model_, chosen_ids, chosen_mask, chosen_lab);
        auto [ref_rejected_logps, ____] = compute_log_probs(
            reference_model_, rejected_ids, rejected_mask, rejected_lab);

        auto loss = compute_dpo_loss(
            policy_chosen_logps, policy_rejected_logps,
            ref_chosen_logps, ref_rejected_logps);

        loss.backward();
        optimizer_->step();
        global_step_++;

        if (step % config_.log_interval == 0) {
            std::cout << "[DPO] Step " << step << "/" << config_.optimization_steps
                      << " | Loss: " << std::fixed << std::setprecision(4)
                      << loss.item<double>() << "\n";
        }

        if (step > 0 && step % config_.save_interval == 0) {
            save_policy(config_.output_dir + "/dpo_step_" + std::to_string(step) + ".pt");
        }
    }

    save_policy(config_.output_dir + "/dpo_final.pt");
    std::cout << "[DPO-Trainer] RL optimization complete\n";
}

void DPOTrainerImpl::save_policy(const std::string& path) {
    torch::save(policy_model_, path);
    std::cout << "[DPO] Policy saved to " << path << "\n";
}

void DPOTrainerImpl::load_policy(const std::string& path) {
    torch::load(policy_model_, path);
    std::cout << "[DPO] Policy loaded from " << path << "\n";
}

std::vector<std::pair<std::string, std::string>> DPOTrainerImpl::sample_preferences(
    const std::string& prompt, int64_t num_samples) {
    std::vector<std::pair<std::string, std::string>> preferences;
    for (int64_t i = 0; i < num_samples; ++i) {
        preferences.emplace_back("sample_" + std::to_string(i), prompt);
    }
    return preferences;
}

double DPOTrainerImpl::clamps_score(const std::string& abc_text) {
    return 0.5;
}

void DPOTrainerImpl::generate_preference_data(
    const std::vector<std::string>& prompts,
    int64_t num_samples_per_prompt) {

    std::vector<std::pair<std::string, std::string>> all_samples;
    for (const auto& prompt : prompts) {
        auto samples = sample_preferences(prompt, num_samples_per_prompt);
        all_samples.insert(all_samples.end(), samples.begin(), samples.end());
    }

    std::vector<std::pair<double, std::string>> scored;
    for (const auto& [sample, p] : all_samples) {
        double score = clamps_score(sample);
        scored.emplace_back(score, sample);
    }

    std::sort(scored.begin(), scored.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });

    int64_t n_chosen = scored.size() / config_.data_select_portion;
    std::cout << "[DPO] Generated " << scored.size() << " samples, "
              << n_chosen << " chosen\n";
}

} // namespace training
} // namespace armonia
