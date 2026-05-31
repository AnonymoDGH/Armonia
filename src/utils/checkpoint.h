#pragma once
#include <torch/torch.h>
#include <string>
#include <memory>
#include "model/model.h"
#include "training/optimizer.h"

namespace armonia {
namespace utils {

struct CheckpointMetadata {
    int64_t epoch;
    int64_t global_step;
    double loss;
    double best_loss;
    std::string model_size;
    std::string timestamp;
    int64_t vocab_size;
    int64_t hidden_size;
    int64_t num_layers;

    std::string to_string() const;
    static CheckpointMetadata from_string(const std::string& str);
};

class CheckpointManagerImpl {
public:
    explicit CheckpointManagerImpl(const std::string& output_dir);
    ~CheckpointManagerImpl() = default;

    void save(
        model::ArmoniaModel model,
        const CheckpointMetadata& metadata,
        const std::string& suffix = "");

    CheckpointMetadata load(
        model::ArmoniaModel model,
        const std::string& path);

    std::vector<std::string> list_checkpoints() const;
    std::string latest_checkpoint() const;
    void clean_old_checkpoints(int64_t keep_last_n = 5);

    bool checkpoint_exists(const std::string& name) const;
    int64_t total_checkpoints() const { return checkpoints_.size(); }

private:
    std::string output_dir_;
    std::vector<std::string> checkpoints_;
    void refresh_checkpoint_list();
    std::string sanitize_path(const std::string& path) const;
};

using CheckpointManager = std::shared_ptr<CheckpointManagerImpl>;

} // namespace utils
} // namespace armonia
