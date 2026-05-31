#pragma once
#include <torch/torch.h>
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include "model/tokenizer.h"

namespace armonia {
namespace training {

struct Sample {
    std::vector<int64_t> input_ids;
    std::vector<int64_t> bar_ids;
    std::vector<int64_t> pitch_ids;
    std::string prompt;
    std::string raw_abc;
    int64_t length;
};

struct DatasetConfig {
    std::string train_index_path = "data/train.jsonl";
    std::string eval_index_path = "data/eval.jsonl";
    int64_t max_seq_len = 1024;
    int64_t min_seq_len = 32;
    int64_t batch_size = 4;
    int64_t num_workers = 2;
    bool shuffle = true;
    double eval_split = 0.1;
    std::string cache_dir = "data/cache/";
};

class ABCDatasetImpl {
public:
    explicit ABCDatasetImpl(
        const DatasetConfig& config,
        std::shared_ptr<model::ABCTokenizerImpl> tokenizer);
    ~ABCDatasetImpl() = default;

    int64_t size() const;
    Sample get(int64_t idx) const;
    std::vector<Sample> get_batch(const std::vector<int64_t>& indices) const;
    void load_from_jsonl(const std::string& path);
    void shuffle();
    std::tuple<std::vector<Sample>, std::vector<Sample>> train_eval_split(double eval_ratio = 0.1);

    const std::vector<Sample>& samples() const { return samples_; }
    DatasetConfig config() const { return config_; }

private:
    DatasetConfig config_;
    std::shared_ptr<model::ABCTokenizerImpl> tokenizer_;
    std::vector<Sample> samples_;
    mutable std::mutex mutex_;
    int64_t current_epoch_{0};

    Sample parse_abc_line(const std::string& line);
    std::vector<int64_t> create_bar_ids(const std::string& abc);
    std::vector<int64_t> create_pitch_ids(const std::string& abc);
    std::string extract_header(const std::string& abc);
    std::string extract_body(const std::string& abc);
};

using ABCDataset = std::shared_ptr<ABCDatasetImpl>;

struct Batch {
    torch::Tensor input_ids;
    torch::Tensor attention_mask;
    torch::Tensor labels;
    torch::Tensor bar_ids;
    torch::Tensor pitch_ids;
    int64_t batch_size;
};

class DataLoaderImpl {
public:
    explicit DataLoaderImpl(ABCDataset dataset, const DatasetConfig& config);
    ~DataLoaderImpl() = default;
    Batch next_batch();
    bool has_next() const;
    void reset();
    int64_t num_batches() const;
    int64_t epoch() const { return epoch_; }
private:
    ABCDataset dataset_;
    DatasetConfig config_;
    std::vector<int64_t> indices_;
    int64_t current_idx_{0};
    int64_t epoch_{0};
    void reshuffle();
    Sample pad_sample(const Sample& sample, int64_t max_len) const;
};

using DataLoader = std::shared_ptr<DataLoaderImpl>;

} // namespace training
} // namespace armonia
