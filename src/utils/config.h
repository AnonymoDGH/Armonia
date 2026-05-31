#pragma once
#include <string>
#include <unordered_map>
#include <yaml-cpp/yaml.h>
#include "model/model.h"
#include "training/trainer.h"
#include "training/dpo_trainer.h"
#include "inference/generator.h"

namespace armonia {
namespace utils {

struct FullConfig {
    std::string model_size = "large";
    std::string model_path;
    std::string output_dir = "output";
    std::string data_dir = "data";
    std::string device = "cuda";
    int64_t seed = 42;
    bool verbose = true;

    model::ModelConfig model_config;
    training::DatasetConfig dataset_config;
    training::TrainerConfig trainer_config;
    training::DPOConfig dpo_config;
    inference::GenerationConfig generation_config;

    static FullConfig from_yaml(const std::string& path);
    static FullConfig defaults();
    void to_yaml(const std::string& path) const;

    void validate() const;
    std::string to_string() const;
};

class ConfigManagerImpl {
public:
    explicit ConfigManagerImpl(const std::string& path = "");
    ~ConfigManagerImpl() = default;

    FullConfig load();
    void save(const FullConfig& config);
    void set(const std::string& key, const std::string& value);
    std::string get(const std::string& key) const;

    FullConfig config() const { return config_; }
    std::string path() const { return config_path_; }

private:
    std::string config_path_;
    FullConfig config_;
    void apply_env_overrides();
    void merge_with_defaults();
};

using ConfigManager = std::shared_ptr<ConfigManagerImpl>;

} // namespace utils
} // namespace armonia
