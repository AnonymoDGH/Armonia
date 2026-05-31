#include "training/trainer.h"
#include <iostream>
#include <chrono>
#include <iomanip>
#include <filesystem>

namespace armonia {
namespace training {

TrainerImpl::TrainerImpl(
    model::ArmoniaModel model,
    ABCDataset train_dataset,
    ABCDataset eval_dataset,
    const TrainerConfig& config)
    : model_(model), train_dataset_(train_dataset),
      eval_dataset_(eval_dataset), config_(config),
      scheduler_(config.optimizer_config) {

    if (config.use_amp && torch::cuda::is_available()) {
        precision_ = torch::kHalf;
    } else {
        precision_ = torch::kFloat;
    }

    auto params = model_->parameters();
    optimizer_ = std::make_shared<AdamWImpl>(
        std::vector<torch::Tensor>(params.begin(), params.end()),
        config.optimizer_config);

    if (config.device == "cuda" && torch::cuda::is_available()) {
        model_->to(torch::kCUDA);
        std::cout << "[Armonia] Using CUDA device\n";
    } else {
        std::cout << "[Armonia] Using CPU device\n";
    }

    if (!std::filesystem::exists(config.output_dir)) {
        std::filesystem::create_directories(config.output_dir);
    }

    int64_t num_params = model_->count_parameters();
    std::cout << "[Armonia] Model parameters: "
              << (num_params / 1'000'000) << "M\n";

    auto dtype = (precision_ == torch::kHalf) ? "FP16" : "FP32";
    std::cout << "[Armonia] Precision: " << dtype << "\n";
}

torch::Tensor TrainerImpl::compute_loss(
    const torch::Tensor& logits,
    const torch::Tensor& labels) {
    int64_t vocab_size = logits.size(-1);
    auto logits_flat = logits.reshape({-1, vocab_size});
    auto labels_flat = labels.reshape({-1});

    return torch::cross_entropy_loss(
        logits_flat, labels_flat,
        /*weight=*/{}, torch::kMean,
        -100, config_.label_smoothing);
}

std::string TrainerImpl::get_device_str() const {
    return model_->is_cuda() ? "CUDA" : "CPU";
}

torch::Tensor TrainerImpl::evaluate() {
    model_->eval();
    torch::NoGradGuard no_grad;

    double total_loss = 0.0;
    int64_t num_batches = 0;

    DataLoader eval_loader = std::make_shared<DataLoaderImpl>(
        eval_dataset_, DatasetConfig{});

    while (eval_loader->has_next()) {
        auto batch = eval_loader->next_batch();
        auto device = model_->parameters()[0].device();

        auto input_ids = batch.input_ids.to(device);
        auto labels = batch.labels.to(device);
        auto attention_mask = batch.attention_mask.to(device);
        auto bar_ids = batch.bar_ids.to(device);
        auto pitch_ids = batch.pitch_ids.to(device);

        auto logits = model_->forward(input_ids, attention_mask, bar_ids, pitch_ids);
        auto loss = compute_loss(logits, labels);
        total_loss += loss.item<double>();
        num_batches++;
    }

    model_->train();
    return torch::tensor(total_loss / std::max(num_batches, 1L));
}

void TrainerImpl::train_epoch() {
    DataLoader train_loader = std::make_shared<DataLoaderImpl>(
        train_dataset_, DatasetConfig{});

    int64_t batch_count = 0;
    auto epoch_start = std::chrono::steady_clock::now();
    auto step_start = epoch_start;

    while (train_loader->has_next()) {
        auto batch = train_loader->next_batch();
        auto device = model_->parameters()[0].device();

        auto input_ids = batch.input_ids.to(device);
        auto labels = batch.labels.to(device);
        auto attention_mask = batch.attention_mask.to(device);
        auto bar_ids = batch.bar_ids.to(device);
        auto pitch_ids = batch.pitch_ids.to(device);

        if (precision_ == torch::kHalf) {
            input_ids = input_ids.to(torch::kHalf);
        }

        auto logits = model_->forward(input_ids, attention_mask, bar_ids, pitch_ids);
        auto loss = compute_loss(logits, labels);
        loss.backward();

        if ((global_step_ + 1) % config_.gradient_accumulation_steps == 0) {
            torch::nn::utils::clip_grad_norm_(
                model_->parameters(), config_.optimizer_config.max_grad_norm);
            optimizer_->step();
            optimizer_->zero_grad();
        }

        global_step_++;
        batch_count++;

        auto now = std::chrono::steady_clock::now();
        double step_time = std::chrono::duration<double>(now - step_start).count();
        step_start = now;

        if (global_step_ % config_.log_interval == 0) {
            double epoch_time = std::chrono::duration<double>(
                now - epoch_start).count();
            double lr = optimizer_->get_current_lr(global_step_);
            log_metrics(global_step_, loss.item<double>(), lr, step_time);
        }

        if (global_step_ % config_.eval_interval == 0) {
            auto eval_loss = evaluate();
            std::cout << "[Eval] Step " << global_step_
                      << " | Val Loss: " << std::fixed
                      << std::setprecision(4) << eval_loss.item<double>() << "\n";

            if (eval_loss.item<double>() < best_loss_) {
                best_loss_ = eval_loss.item<double>();
                save_checkpoint(config_.output_dir + "/best_model.pt");
            }
        }

        if (global_step_ % config_.save_interval == 0) {
            save_checkpoint(config_.output_dir + "/" +
                config_.checkpoint_prefix + "_step_" +
                std::to_string(global_step_) + ".pt");
        }
    }

    current_epoch_++;
}

void TrainerImpl::train() {
    std::cout << "[Armonia] Starting training for "
              << config_.num_epochs << " epochs\n";
    std::cout << "[Armonia] Training samples: " << train_dataset_->size() << "\n";
    std::cout << "[Armonia] Eval samples: " << eval_dataset_->size() << "\n";

    auto start = std::chrono::steady_clock::now();

    for (int64_t epoch = 0; epoch < config_.num_epochs; ++epoch) {
        std::cout << "\n=== Epoch " << (epoch + 1) << "/"
                  << config_.num_epochs << " ===\n";
        train_epoch();
        auto eval_loss = evaluate();
        std::cout << "[Epoch " << (epoch + 1) << "] Val Loss: "
                  << std::fixed << std::setprecision(4)
                  << eval_loss.item<double>() << "\n";
    }

    auto end = std::chrono::steady_clock::now();
    double total_time = std::chrono::duration<double>(end - start).count();
    std::cout << "\n[Armonia] Training complete in "
              << std::fixed << std::setprecision(2)
              << (total_time / 3600.0) << " hours\n";

    save_checkpoint(config_.output_dir + "/final_model.pt");
}

void TrainerImpl::log_metrics(int64_t step, double loss, double lr, double elapsed) {
    std::cout << "[" << get_device_str() << "] Step " << step
              << " | Loss: " << std::fixed << std::setprecision(4) << loss
              << " | LR: " << std::scientific << std::setprecision(2) << lr
              << " | " << std::fixed << std::setprecision(2)
              << (1.0 / elapsed) << " steps/s\n";
}

void TrainerImpl::save_checkpoint(const std::string& path) {
    torch::save(model_, path);
    std::cout << "[Checkpoint] Saved to " << path << "\n";
}

void TrainerImpl::load_checkpoint(const std::string& path) {
    torch::load(model_, path);
    std::cout << "[Checkpoint] Loaded from " << path << "\n";
}

double TrainerImpl::get_current_lr() const {
    return optimizer_->get_lr();
}

} // namespace training
} // namespace armonia
