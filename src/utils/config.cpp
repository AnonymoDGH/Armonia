#include "utils/config.h"
#include <fstream>
#include <iostream>
#include <cstdlib>

namespace armonia {
namespace utils {

FullConfig FullConfig::defaults() {
    FullConfig cfg;
    cfg.model_config = model::ModelConfig::get_config("large");
    cfg.dataset_config.batch_size = 4;
    cfg.dataset_config.max_seq_len = 1024;
    cfg.trainer_config.num_epochs = 10;
    cfg.trainer_config.save_interval = 1000;
    cfg.trainer_config.output_dir = "output/";
    cfg.dpo_config.beta = 0.1;
    cfg.dpo_config.optimization_steps = 10000;
    cfg.generation_config.temperature = 0.8;
    cfg.generation_config.top_p = 0.9;
    cfg.generation_config.top_k = 40;
    cfg.generation_config.max_new_tokens = 1024;
    return cfg;
}

FullConfig FullConfig::from_yaml(const std::string& path) {
    auto config = defaults();

    if (path.empty() || !std::ifstream(path).good()) {
        std::cout << "[Config] No config file found, using defaults\n";
        return config;
    }

    try {
        YAML::Node yaml = YAML::LoadFile(path);

        if (yaml["model_size"]) config.model_size = yaml["model_size"].as<std::string>();
        if (yaml["output_dir"]) config.output_dir = yaml["output_dir"].as<std::string>();
        if (yaml["data_dir"]) config.data_dir = yaml["data_dir"].as<std::string>();
        if (yaml["device"]) config.device = yaml["device"].as<std::string>();
        if (yaml["seed"]) config.seed = yaml["seed"].as<int64_t>();
        if (yaml["model_path"]) config.model_path = yaml["model_path"].as<std::string>();

        if (yaml["model"]) {
            auto& m = yaml["model"];
            if (m["hidden_size"]) config.model_config.hidden_size = m["hidden_size"].as<int64_t>();
            if (m["num_layers"]) config.model_config.num_layers = m["num_layers"].as<int64_t>();
            if (m["num_heads"]) config.model_config.num_heads = m["num_heads"].as<int64_t>();
            if (m["dropout"]) config.model_config.dropout = m["dropout"].as<double>();
        }

        if (yaml["training"]) {
            auto& t = yaml["training"];
            if (t["batch_size"]) config.dataset_config.batch_size = t["batch_size"].as<int64_t>();
            if (t["epochs"]) config.trainer_config.num_epochs = t["epochs"].as<int64_t>();
            if (t["learning_rate"]) config.trainer_config.optimizer_config.learning_rate =
                    t["learning_rate"].as<double>();
        }

        if (yaml["generation"]) {
            auto& g = yaml["generation"];
            if (g["temperature"]) config.generation_config.temperature = g["temperature"].as<double>();
            if (g["top_p"]) config.generation_config.top_p = g["top_p"].as<double>();
            if (g["max_new_tokens"]) config.generation_config.max_new_tokens = g["max_new_tokens"].as<int64_t>();
        }

    } catch (const YAML::Exception& e) {
        std::cerr << "[Config] Error parsing YAML: " << e.what() << "\n";
        std::cout << "[Config] Falling back to defaults\n";
    }

    config.model_config = model::ModelConfig::get_config(config.model_size);
    return config;
}

void FullConfig::to_yaml(const std::string& path) const {
    YAML::Node yaml;
    yaml["model_size"] = model_size;
    yaml["output_dir"] = output_dir;
    yaml["data_dir"] = data_dir;
    yaml["device"] = device;
    yaml["seed"] = seed;

    YAML::Node model_node;
    model_node["hidden_size"] = model_config.hidden_size;
    model_node["num_layers"] = model_config.num_layers;
    model_node["num_heads"] = model_config.num_heads;
    model_node["dropout"] = model_config.dropout;
    yaml["model"] = model_node;

    YAML::Node training_node;
    training_node["batch_size"] = dataset_config.batch_size;
    training_node["epochs"] = trainer_config.num_epochs;
    training_node["learning_rate"] = trainer_config.optimizer_config.learning_rate;
    yaml["training"] = training_node;

    YAML::Node gen_node;
    gen_node["temperature"] = generation_config.temperature;
    gen_node["top_p"] = generation_config.top_p;
    gen_node["max_new_tokens"] = generation_config.max_new_tokens;
    yaml["generation"] = gen_node;

    std::ofstream file(path);
    file << yaml;
}

void FullConfig::validate() const {
    if (model_config.hidden_size <= 0) throw std::runtime_error("hidden_size must be > 0");
    if (model_config.num_layers <= 0) throw std::runtime_error("num_layers must be > 0");
    if (model_config.num_heads <= 0) throw std::runtime_error("num_heads must be > 0");
    if (model_config.vocab_size <= 0) throw std::runtime_error("vocab_size must be > 0");
    if (dataset_config.batch_size <= 0) throw std::runtime_error("batch_size must be > 0");
}

std::string FullConfig::to_string() const {
    return "Armonia Config:\n"
           "  Model: " + model_size + " (" +
           std::to_string(model_config.hidden_size) + "d, " +
           std::to_string(model_config.num_layers) + " layers, " +
           std::to_string(model_config.num_heads) + " heads)\n"
           "  Batch size: " + std::to_string(dataset_config.batch_size) + "\n"
           "  Epochs: " + std::to_string(trainer_config.num_epochs) + "\n"
           "  Device: " + device + "\n"
           "  Output: " + output_dir;
}

ConfigManagerImpl::ConfigManagerImpl(const std::string& path)
    : config_path_(path) {
    config_ = FullConfig::defaults();
}

FullConfig ConfigManagerImpl::load() {
    if (!config_path_.empty()) {
        config_ = FullConfig::from_yaml(config_path_);
    }
    apply_env_overrides();
    return config_;
}

void ConfigManagerImpl::save(const FullConfig& config) {
    config_ = config;
    if (!config_path_.empty()) {
        config_.to_yaml(config_path_);
    }
}

void ConfigManagerImpl::set(const std::string& key, const std::string& value) {
    if (key == "model_size") config_.model_size = value;
    else if (key == "device") config_.device = value;
    else if (key == "output_dir") config_.output_dir = value;
    else if (key == "temperature") config_.generation_config.temperature = std::stod(value);
    else std::cout << "[Config] Unknown key: " << key << "\n";
}

std::string ConfigManagerImpl::get(const std::string& key) const {
    if (key == "model_size") return config_.model_size;
    if (key == "device") return config_.device;
    if (key == "output_dir") return config_.output_dir;
    return "unknown";
}

void ConfigManagerImpl::apply_env_overrides() {
    if (auto env_lr = std::getenv("ARMONIA_LR")) {
        config_.trainer_config.optimizer_config.learning_rate = std::stod(env_lr);
    }
    if (auto env_bs = std::getenv("ARMONIA_BATCH_SIZE")) {
        config_.dataset_config.batch_size = std::stoll(env_bs);
    }
    if (auto env_device = std::getenv("ARMONIA_DEVICE")) {
        config_.device = env_device;
    }
}

} // namespace utils
} // namespace armonia
