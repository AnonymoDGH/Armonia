#include <iostream>
#include <memory>
#include <chrono>
#include <iomanip>
#include <cstdlib>
#include <torch/torch.h>
#include "model/model.h"
#include "model/tokenizer.h"
#include "training/trainer.h"
#include "training/dataset.h"
#include "training/optimizer.h"
#include "utils/config.h"
#include "utils/checkpoint.h"

using namespace armonia;

int main(int argc, char* argv[]) {
    std::cout << R"(
    ╔═══════════════════════════════════════════╗
    ║         Armonia - Training Tool           ║
    ║     AI Sheet Music Generation Engine       ║
    ╚═══════════════════════════════════════════╝
    )" << "\n\n";

    std::string config_path = "configs/notagen_large.yaml";
    if (argc > 1) config_path = argv[1];

    auto config_mgr = std::make_shared<utils::ConfigManagerImpl>(config_path);
    auto config = config_mgr->load();

    std::cout << config.to_string() << "\n\n";

    if (torch::cuda::is_available()) {
        std::cout << "[Armonia] CUDA available: "
                  << torch::cuda::get_device_name(0) << "\n";
        std::cout << "[Armonia] CUDA memory: "
                  << torch::cuda::get_device_properties(0).total_memory / 1e9
                  << " GB\n\n";
    } else {
        std::cout << "[Armonia] CUDA not available, using CPU\n";
        std::cout << "[Armonia] Warning: CPU training will be slow\n\n";
    }

    std::cout << "[Armonia] Initializing tokenizer...\n";
    auto tokenizer = std::make_shared<model::ABCTokenizerImpl>(
        model::TokenizerConfig{});
    if (!config.model_config.vocab_size) {
        config.model_config.vocab_size = tokenizer->vocab_size();
    }

    std::cout << "[Armonia] Initializing model...\n";
    auto model = std::make_shared<model::ArmoniaModelImpl>(config.model_config);
    model->set_tokenizer(tokenizer);

    if (!config.model_path.empty()) {
        std::cout << "[Armonia] Loading checkpoint: " << config.model_path << "\n";
        try {
            torch::load(model, config.model_path);
        } catch (const std::exception& e) {
            std::cout << "[Armonia] Checkpoint load failed: " << e.what() << "\n";
            std::cout << "[Armonia] Starting from scratch\n";
        }
    }

    std::cout << "[Armonia] Model parameters: "
              << (model->count_parameters() / 1'000'000) << "M\n";

    if (torch::cuda::is_available()) {
        model->to(torch::kCUDA);
    }

    std::cout << "[Armonia] Loading training data...\n";
    auto train_dataset = std::make_shared<training::ABCDatasetImpl>(
        config.dataset_config, tokenizer);

    auto [train_samples, eval_samples] = train_dataset->train_eval_split(0.1);
    std::cout << "[Armonia] Training samples: " << train_samples.size() << "\n";
    std::cout << "[Armonia] Eval samples: " << eval_samples.size() << "\n";

    std::cout << "[Armonia] Initializing trainer...\n";
    auto trainer = std::make_shared<training::TrainerImpl>(
        model,
        std::make_shared<training::ABCDatasetImpl>(config.dataset_config, tokenizer),
        std::make_shared<training::ABCDatasetImpl>(config.dataset_config, tokenizer),
        config.trainer_config);

    std::cout << "\n[Armonia] Starting training...\n";
    auto start = std::chrono::steady_clock::now();

    trainer->train();

    auto end = std::chrono::steady_clock::now();
    double hours = std::chrono::duration<double>(end - start).count() / 3600.0;

    std::cout << "\n═══════════════════════════════════════\n";
    std::cout << "[Armonia] Training complete!\n";
    std::cout << "[Armonia] Total time: " << std::fixed
              << std::setprecision(2) << hours << " hours\n";
    std::cout << "[Armonia] Final model saved to: "
              << config.trainer_config.output_dir << "\n";
    std::cout << "═══════════════════════════════════════\n";

    return 0;
}
