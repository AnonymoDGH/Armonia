#pragma once
#include <torch/torch.h>
#include <memory>
#include <vector>

namespace armonia {
namespace training {

struct OptimizerConfig {
    double learning_rate = 1e-4;
    double beta1 = 0.9;
    double beta2 = 0.95;
    double eps = 1e-8;
    double weight_decay = 0.1;
    int64_t warmup_steps = 1000;
    int64_t total_steps = 100000;
    double min_lr_ratio = 0.1;
    double max_grad_norm = 1.0;
};

class AdamWImpl {
public:
    explicit AdamWImpl(
        std::vector<torch::Tensor> parameters,
        const OptimizerConfig& config);
    ~AdamWImpl() = default;

    void zero_grad();
    void step();
    void set_lr(double lr);
    double get_lr() const { return current_lr_; }
    double get_current_lr(int64_t step) const;
    int64_t num_parameters() const { return parameters_.size(); }

private:
    std::vector<torch::Tensor> parameters_;
    OptimizerConfig config_;
    double current_lr_;
    int64_t step_{0};

    struct State {
        torch::Tensor exp_avg;
        torch::Tensor exp_avg_sq;
    };
    std::vector<State> state_;

    void adamw_update(torch::Tensor& param, State& state, double lr, int64_t step);
    double compute_lr(int64_t step) const;
};

class LRSchedulerImpl {
public:
    explicit LRSchedulerImpl(const OptimizerConfig& config);
    double get_lr(int64_t step) const;
    int64_t warmup_steps() const { return config_.warmup_steps; }
private:
    OptimizerConfig config_;
};

using AdamW = std::shared_ptr<AdamWImpl>;

} // namespace training
} // namespace armonia
