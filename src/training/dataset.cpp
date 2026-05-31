#include "training/dataset.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <filesystem>

namespace armonia {
namespace training {

ABCDatasetImpl::ABCDatasetImpl(
    const DatasetConfig& config,
    std::shared_ptr<model::ABCTokenizerImpl> tokenizer)
    : config_(config), tokenizer_(tokenizer) {

    if (!config.train_index_path.empty() && std::filesystem::exists(config.train_index_path)) {
        load_from_jsonl(config.train_index_path);
    }
}

int64_t ABCDatasetImpl::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return samples_.size();
}

void ABCDatasetImpl::load_from_jsonl(const std::string& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    samples_.clear();
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        samples_.push_back(parse_abc_line(line));
    }
    samples_.shrink_to_fit();
}

std::vector<int64_t> ABCDatasetImpl::create_bar_ids(const std::string& abc) {
    std::vector<int64_t> ids;
    int64_t bar_count = 0;
    for (size_t i = 0; i < abc.size(); ++i) {
        if (abc[i] == '|') {
            bar_count++;
        }
        ids.push_back(bar_count);
    }
    return ids;
}

std::vector<int64_t> ABCDatasetImpl::create_pitch_ids(const std::string& abc) {
    std::vector<int64_t> ids;
    for (size_t i = 0; i < abc.size(); ++i) {
        char c = abc[i];
        if (c >= 'A' && c <= 'G') ids.push_back(c - 'A' + 1);
        else if (c >= 'a' && c <= 'g') ids.push_back(c - 'a' + 8);
        else if (c == ',') ids.push_back(-1);
        else if (c == '\'') ids.push_back(-2);
        else ids.push_back(0);
    }
    return ids;
}

Sample ABCDatasetImpl::parse_abc_line(const std::string& line) {
    Sample sample;
    auto ids = tokenizer_->encode(line, true);
    int64_t seq_len = ids.size();
    if (seq_len > config_.max_seq_len) {
        ids.resize(config_.max_seq_len);
        seq_len = config_.max_seq_len;
    }

    auto bar_ids = create_bar_ids(line);
    auto pitch_ids = create_pitch_ids(line);

    if (bar_ids.size() > config_.max_seq_len) bar_ids.resize(config_.max_seq_len);
    if (pitch_ids.size() > config_.max_seq_len) pitch_ids.resize(config_.max_seq_len);

    sample.input_ids = ids;
    sample.bar_ids = bar_ids;
    sample.pitch_ids = pitch_ids;
    sample.raw_abc = line;
    sample.length = seq_len;
    return sample;
}

void ABCDatasetImpl::shuffle() {
    std::lock_guard<std::mutex> lock(mutex_);
    static std::mt19937 rng(std::random_device{}());
    std::shuffle(samples_.begin(), samples_.end(), rng);
}

std::tuple<std::vector<Sample>, std::vector<Sample>>
ABCDatasetImpl::train_eval_split(double eval_ratio) {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t eval_size = std::max(size_t(1), size_t(samples_.size() * eval_ratio));
    size_t train_size = samples_.size() - eval_size;
    std::vector<Sample> train(samples_.begin(), samples_.begin() + train_size);
    std::vector<Sample> eval(samples_.begin() + train_size, samples_.end());
    return {train, eval};
}

Sample ABCDatasetImpl::get(int64_t idx) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return samples_[idx % samples_.size()];
}

std::vector<Sample> ABCDatasetImpl::get_batch(const std::vector<int64_t>& indices) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Sample> batch;
    for (auto idx : indices) {
        batch.push_back(samples_[idx % samples_.size()]);
    }
    return batch;
}

DataLoaderImpl::DataLoaderImpl(ABCDataset dataset, const DatasetConfig& config)
    : dataset_(dataset), config_(config) {
    indices_.resize(dataset->size());
    std::iota(indices_.begin(), indices_.end(), 0);
    if (config.shuffle) reshuffle();
}

void DataLoaderImpl::reshuffle() {
    static std::mt19937 rng(std::random_device{}());
    std::shuffle(indices_.begin(), indices_.end(), rng);
}

bool DataLoaderImpl::has_next() const {
    return current_idx_ < (int64_t)indices_.size();
}

int64_t DataLoaderImpl::num_batches() const {
    return (indices_.size() + config_.batch_size - 1) / config_.batch_size;
}

Batch DataLoaderImpl::next_batch() {
    int64_t batch_size = std::min(config_.batch_size,
        (int64_t)(indices_.size() - current_idx_));

    std::vector<Sample> batch_samples;
    int64_t max_len = 0;
    for (int64_t i = 0; i < batch_size; ++i) {
        auto sample = dataset_->get(indices_[current_idx_ + i]);
        batch_samples.push_back(sample);
        max_len = std::max(max_len, sample.length);
    }
    current_idx_ += batch_size;

    if (current_idx_ >= (int64_t)indices_.size()) {
        epoch_++;
        reshuffle();
        current_idx_ = 0;
    }

    max_len = std::min(max_len, config_.max_seq_len);
    Batch batch;
    batch.batch_size = batch_size;
    batch.input_ids = torch::full({batch_size, max_len},
        model::ABCTokenizerImpl::encode_to_tensor("").item<int64_t>(),
        torch::kLong);
    batch.labels = torch::full({batch_size, max_len}, -100, torch::kLong);
    batch.attention_mask = torch::zeros({batch_size, max_len}, torch::kLong);
    batch.bar_ids = torch::zeros({batch_size, max_len}, torch::kLong);
    batch.pitch_ids = torch::zeros({batch_size, max_len}, torch::kLong);

    for (int64_t i = 0; i < batch_size; ++i) {
        const auto& sample = batch_samples[i];
        int64_t len = std::min((int64_t)sample.input_ids.size(), max_len);
        auto input_t = torch::tensor(
            std::vector<int64_t>(sample.input_ids.begin(), sample.input_ids.begin() + len));
        auto bar_t = torch::tensor(
            std::vector<int64_t>(sample.bar_ids.begin(), sample.bar_ids.begin() + len));
        auto pitch_t = torch::tensor(
            std::vector<int64_t>(sample.pitch_ids.begin(), sample.pitch_ids.begin() + len));

        batch.input_ids.slice(0, i, i + 1).slice(1, 0, len) = input_t.unsqueeze(0);
        batch.bar_ids.slice(0, i, i + 1).slice(1, 0, len) = bar_t.unsqueeze(0);
        batch.pitch_ids.slice(0, i, i + 1).slice(1, 0, len) = pitch_t.unsqueeze(0);
        batch.attention_mask.slice(0, i, i + 1).slice(1, 0, len) = torch::ones({1, len});
        batch.labels.slice(0, i, i + 1).slice(1, 0, len - 1) =
            input_t.slice(0, 1, len).unsqueeze(0);
    }

    return batch;
}

void DataLoaderImpl::reset() {
    current_idx_ = 0;
    if (config_.shuffle) reshuffle();
}

} // namespace training
} // namespace armonia
