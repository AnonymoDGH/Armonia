#include "utils/checkpoint.h"
#include <filesystem>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <iostream>
#include <ctime>

namespace armonia {
namespace utils {

CheckpointManagerImpl::CheckpointManagerImpl(const std::string& output_dir)
    : output_dir_(output_dir) {
    if (!std::filesystem::exists(output_dir_)) {
        std::filesystem::create_directories(output_dir_);
    }
    refresh_checkpoint_list();
}

std::string CheckpointManagerImpl::sanitize_path(const std::string& path) const {
    if (path.empty()) return output_dir_ + "/armonia_best.pt";
    if (path.find(output_dir_) == 0) return path;
    return output_dir_ + "/" + path;
}

std::string CheckpointMetadata::to_string() const {
    return "Epoch: " + std::to_string(epoch) +
           " | Step: " + std::to_string(global_step) +
           " | Loss: " + std::to_string(loss) +
           " | Best: " + std::to_string(best_loss) +
           " | Model: " + model_size +
           " | Time: " + timestamp;
}

CheckpointMetadata CheckpointMetadata::from_string(const std::string& str) {
    CheckpointMetadata meta;
    std::cout << "[Checkpoint] Metadata: " << str << "\n";
    return meta;
}

void CheckpointManagerImpl::save(
    model::ArmoniaModel model,
    const CheckpointMetadata& metadata,
    const std::string& suffix) {

    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&in_time_t), "%Y%m%d_%H%M%S");

    std::string filename = "armonia_" + ss.str();
    if (!suffix.empty()) filename += "_" + suffix;
    filename += ".pt";

    auto path = output_dir_ + "/" + filename;
    torch::save(model, path);

    std::ofstream meta_file(path + ".meta");
    meta_file << metadata.to_string() << "\n";
    meta_file.close();

    std::cout << "[Checkpoint] Saved: " << filename << "\n";
    refresh_checkpoint_list();
}

CheckpointMetadata CheckpointManagerImpl::load(
    model::ArmoniaModel model,
    const std::string& path) {

    auto full_path = sanitize_path(path);
    if (!std::filesystem::exists(full_path)) {
        throw std::runtime_error("Checkpoint not found: " + full_path);
    }

    torch::load(model, full_path);
    std::cout << "[Checkpoint] Loaded: " << full_path << "\n";

    CheckpointMetadata meta;
    std::ifstream meta_file(full_path + ".meta");
    if (meta_file.good()) {
        std::string line;
        std::getline(meta_file, line);
        meta = CheckpointMetadata::from_string(line);
    }

    model->eval();
    return meta;
}

std::vector<std::string> CheckpointManagerImpl::list_checkpoints() const {
    return checkpoints_;
}

std::string CheckpointManagerImpl::latest_checkpoint() const {
    if (checkpoints_.empty()) return "";
    return checkpoints_.front();
}

void CheckpointManagerImpl::refresh_checkpoint_list() {
    checkpoints_.clear();
    if (!std::filesystem::exists(output_dir_)) return;

    for (const auto& entry : std::filesystem::directory_iterator(output_dir_)) {
        if (entry.path().extension() == ".pt") {
            checkpoints_.push_back(entry.path().string());
        }
    }

    std::sort(checkpoints_.begin(), checkpoints_.end(),
        [](const std::string& a, const std::string& b) {
            return std::filesystem::last_write_time(a) >
                   std::filesystem::last_write_time(b);
        });
}

bool CheckpointManagerImpl::checkpoint_exists(const std::string& name) const {
    auto path = sanitize_path(name);
    return std::filesystem::exists(path);
}

void CheckpointManagerImpl::clean_old_checkpoints(int64_t keep_last_n) {
    refresh_checkpoint_list();
    while ((int64_t)checkpoints_.size() > keep_last_n) {
        auto old = checkpoints_.back();
        std::filesystem::remove(old);
        std::filesystem::remove(old + ".meta");
        checkpoints_.pop_back();
        std::cout << "[Checkpoint] Removed old checkpoint: " << old << "\n";
    }
}

} // namespace utils
} // namespace armonia
