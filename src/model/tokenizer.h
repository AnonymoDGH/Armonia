#pragma once
#include <torch/torch.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace armonia {
namespace model {

struct TokenizerConfig {
    int64_t vocab_size = 2000;
    int64_t max_seq_len = 2048;
    std::string vocab_path = "data/vocab.json";
    std::string merges_path = "data/merges.txt";
};

struct ABCPiece {
    std::string token;
    int64_t id;
    bool is_special = false;
};

class ABCTokenizerImpl {
public:
    explicit ABCTokenizerImpl(const TokenizerConfig& config);
    ~ABCTokenizerImpl() = default;

    std::vector<int64_t> encode(const std::string& text, bool add_special_tokens = true);
    std::string decode(const std::vector<int64_t>& ids);
    std::vector<int64_t> encode_batch(const std::vector<std::string>& texts);

    int64_t vocab_size() const { return config_.vocab_size; }
    int64_t pad_token_id() const { return pad_id_; }
    int64_t bos_token_id() const { return bos_id_; }
    int64_t eos_token_id() const { return eos_id_; }
    int64_t unk_token_id() const { return unk_id_; }

    void load_vocab(const std::string& path);
    void save_vocab(const std::string& path);
    void build_from_corpus(const std::vector<std::string>& corpus, int64_t vocab_size);

    torch::Tensor encode_to_tensor(const std::string& text);
    std::vector<std::string> tokenize(const std::string& text);

private:
    TokenizerConfig config_;
    std::unordered_map<std::string, int64_t> token_to_id_;
    std::unordered_map<int64_t, std::string> id_to_token_;
    std::vector<std::pair<std::string, int64_t>> bpe_ranks_;
    int64_t pad_id_{0};
    int64_t bos_id_{1};
    int64_t eos_id_{2};
    int64_t unk_id_{3};
    std::string unk_token_ = "<unk>";

    std::vector<std::string> pre_tokenize_abc(const std::string& text);
    std::vector<std::string> apply_bpe(const std::vector<std::string>& words);
    std::string find_best_pair(const std::string& word);
    std::vector<std::pair<std::string, std::string>> get_pairs(const std::string& word);
    int64_t get_rank(const std::string& pair);
    void add_special_tokens();
};

using ABCTokenizer = std::shared_ptr<ABCTokenizerImpl>;

} // namespace model
} // namespace armonia
