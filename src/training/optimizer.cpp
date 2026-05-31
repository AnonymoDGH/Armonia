#include "training/optimizer.h"
#include <cmath>
#include <algorithm>

namespace armonia {
namespace training {

AdamWImpl::AdamWImpl(
    std::vector<torch::Tensor> parameters,
    const OptimizerConfig& config)
    : parameters_(std::move(parameters)), config_(config) {
    current_lr_ = config.learning_rate;
    for (size_t i = 0; i < parameters_.size(); ++i) {
        State s;
        s.exp_avg = torch::zeros_like(parameters_[i]);
        s.exp_avg_sq = torch::zeros_like(parameters_[i]);
        state_.push_back(s);
    }
}

void AdamWImpl::zero_grad() {
    for (auto& param : parameters_) {
        if (param.grad().defined()) {
            param.grad().zero_();
        }
    }
}

void AdamWImpl::set_lr(double lr) {
    current_lr_ = lr;
}

double AdamWImpl::compute_lr(int64_t step) const {
    if (step < config_.warmup_steps) {
        return config_.learning_rate * (step + 1) / config_.warmup_steps;
    }
    double progress = double(step - config_.warmup_steps) /
        std::max(1.0, double(config_.total_steps - config_.warmup_steps));
    double cosine_decay = 0.5 * (1.0 + std::cos(M_PI * progress));
    return config_.learning_rate * (config_.min_lr_ratio +
        (1.0 - config_.min_lr_ratio) * cosine_decay);
}

double AdamWImpl::get_current_lr(int64_t step) const {
    return compute_lr(step);
}

void AdamWImpl::adamw_update(
    torch::Tensor& param, State& state,
    double lr, int64_t step) {
    auto grad = param.grad();
    if (!grad.defined()) return;

    double beta1 = config_.beta1;
    double beta2 = config_.beta2;
    double eps = config_.eps;
    double weight_decay = config_.weight_decay;

    state.exp_avg = beta1 * state.exp_avg + (1.0 - beta1) * grad;
    state.exp_avg_sq = beta2 * state.exp_avg_sq +
        (1.0 - beta2) * grad * grad;

    double bias_corr1 = 1.0 - std::pow(beta1, step);
    double bias_corr2 = 1.0 - std::pow(beta2, step);

    auto denom = (state.exp_avg_sq / bias_corr2).sqrt() + eps;
    auto update = (state.exp_avg / bias_corr1) / denom;

    if (weight_decay > 0) {
        param = param - lr * weight_decay * param;
    }
    param = param - lr * update;
}

void AdamWImpl::step() {
    step_++;
    double lr = compute_lr(step_);
    current_lr_ = lr;

    for (size_t i = 0; i < parameters_.size(); ++i) {
        adamw_update(parameters_[i], state_[i], lr, step_);
    }
}

LRSchedulerImpl::LRSchedulerImpl(const OptimizerConfig& config)
    : config_(config) {}

double LRSchedulerImpl::get_lr(int64_t step) const {
    if (step < config_.warmup_steps) {
        return config_.learning_rate * (step + 1) / config_.warmup_steps;
    }
    double progress = double(step - config_.warmup_steps) /
        std::max(1.0, double(config_.total_steps - config_.warmup_steps));
    double cosine_decay = 0.5 * (1.0 + std::cos(M_PI * progress));
    return config_.learning_rate * (config_.min_lr_ratio +
        (1.0 - config_.min_lr_ratio) * cosine_decay);
}

} // namespace training
} // namespace armonia
