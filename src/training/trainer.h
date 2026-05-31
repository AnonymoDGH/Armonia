#pragma once
#include <torch/torch.h>
#include <memory>
#include <vector>
#include <string>
#include "model/model.h"
#include "training/dataset.h"
#include "training/optimizer.h"

namespace armonia {
namespace training {

struct TrainerConfig {
    int64_t num_epochs = 10;
    int64_t log_interval = 10;
    int64_t save_interval = 1000;
    int64_t eval_interval = 500;
    std::string output_dir = "output/";
    std::string checkpoint_prefix = "armonia";
    bool use_amp = true;
    bool use_fp16 = true;
    int64_t gradient_accumulation_steps = 1;
    double label_smoothing = 0.0;
    std::string device = "cuda";
    OptimizerConfig optimizer_config;
};

class TrainerImpl {
public:
    explicit TrainerImpl(
        model::ArmoniaModel model,
        ABCDataset train_dataset,
        ABCDataset eval_dataset,
        const TrainerConfig& config);
    ~TrainerImpl() = default;

    void train();
    void train_epoch();
    torch::Tensor evaluate();
    void save_checkpoint(const std::string& path);
    void load_checkpoint(const std::string& path);
    double get_current_lr() const;

private:
    model::ArmoniaModel model_;
    ABCDataset train_dataset_;
    ABCDataset eval_dataset_;
    TrainerConfig config_;
    AdamW optimizer_;
    LRScheduler scheduler_;
    torch::ScalarType precision_;
    int64_t global_step_{0};
    int64_t current_epoch_{0};
    double best_loss_{std::numeric_limits<double>::max()};

    torch::Tensor compute_loss(
        const torch::Tensor& logits,
        const torch::Tensor& labels);
    void log_metrics(int64_t step, double loss, double lr, double elapsed);
    std::string get_device_str() const;
};

using Trainer = std::shared_ptr<TrainerImpl>;

} // namespace training
} // namespace armonia
