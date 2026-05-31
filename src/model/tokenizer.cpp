#include "model/tokenizer.h"
#include <fstream>
#include <sstream>
#include <regex>
#include <algorithm>

namespace armonia {
namespace model {

ABCTokenizerImpl::ABCTokenizerImpl(const TokenizerConfig& config)
    : config_(config) {
    add_special_tokens();
    if (!config.vocab_path.empty()) {
        std::ifstream f(config.vocab_path);
        if (f.good()) {
            load_vocab(config.vocab_path);
        }
    }
}

void ABCTokenizerImpl::add_special_tokens() {
    token_to_id_["<pad>"] = 0;   pad_id_ = 0;
    token_to_id_["<s>"]   = 1;   bos_id_ = 1;
    token_to_id_["</s>"]  = 2;   eos_id_ = 2;
    token_to_id_["<unk>"] = 3;   unk_id_ = 3;

    id_to_token_[0] = "<pad>";
    id_to_token_[1] = "<s>";
    id_to_token_[2] = "</s>";
    id_to_token_[3] = "<unk>";
}

std::vector<std::string> ABCTokenizerImpl::pre_tokenize_abc(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if (std::isspace(c) || c == '|' || c == ':' || c == '[' || c == ']') {
            if (!current.empty()) {
                tokens.push_back(current);
                current.clear();
            }
            tokens.push_back(std::string(1, c));
        } else if (c == '\n') {
            if (!current.empty()) {
                tokens.push_back(current);
                current.clear();
            }
            tokens.push_back("<newline>");
        } else {
            current += c;
        }
    }
    if (!current.empty()) tokens.push_back(current);
    return tokens;
}

std::vector<std::pair<std::string, std::string>> ABCTokenizerImpl::get_pairs(const std::string& word) {
    std::vector<std::pair<std::string, std::string>> pairs;
    std::vector<std::string> symbols;
    std::stringstream ss(word);
    std::string item;
    while (std::getline(ss, item, ' ')) {
        if (!item.empty()) symbols.push_back(item);
    }
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
        pairs.emplace_back(symbols[i], symbols[i + 1]);
    }
    return pairs;
}

int64_t ABCTokenizerImpl::get_rank(const std::string& pair) {
    for (size_t i = 0; i < bpe_ranks_.size(); ++i) {
        if (bpe_ranks_[i].first == pair) return bpe_ranks_[i].second;
    }
    return std::numeric_limits<int64_t>::max();
}

std::vector<std::string> ABCTokenizerImpl::apply_bpe(const std::vector<std::string>& words) {
    std::vector<std::string> output;
    for (const auto& word : words) {
        std::string current = word;
        while (true) {
            auto pairs = get_pairs(current);
            if (pairs.empty()) break;
            auto best_pair = pairs[0];
            int64_t best_rank = get_rank(best_pair.first + " " + best_pair.second);
            for (size_t i = 1; i < pairs.size(); ++i) {
                auto rank = get_rank(pairs[i].first + " " + pairs[i].second);
                if (rank < best_rank) {
                    best_rank = rank;
                    best_pair = pairs[i];
                }
            }
            if (best_rank == std::numeric_limits<int64_t>::max()) break;
            std::string merged = best_pair.first + best_pair.second;
            std::string sep = best_pair.first + " " + best_pair.second;
            size_t pos = current.find(sep);
            if (pos == std::string::npos) break;
            current.replace(pos, sep.length(), merged);
        }
        output.push_back(current);
    }
    return output;
}

std::vector<std::string> ABCTokenizerImpl::tokenize(const std::string& text) {
    auto pre_tokens = pre_tokenize_abc(text);
    return apply_bpe(pre_tokens);
}

std::vector<int64_t> ABCTokenizerImpl::encode(const std::string& text, bool add_special_tokens) {
    std::vector<int64_t> ids;
    if (add_special_tokens) ids.push_back(bos_id_);
    auto tokens = tokenize(text);
    std::stringstream ss;
    for (const auto& t : tokens) ss << t << " ";
    std::string merged = ss.str();
    if (!merged.empty()) merged.pop_back();

    std::stringstream token_stream(merged);
    std::string tok;
    while (token_stream >> tok) {
        auto it = token_to_id_.find(tok);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            ids.push_back(unk_id_);
        }
    }
    if (add_special_tokens && ids.size() < config_.max_seq_len) {
        ids.push_back(eos_id_);
    }
    if (ids.size() > config_.max_seq_len) {
        ids.resize(config_.max_seq_len);
    }
    return ids;
}

std::string ABCTokenizerImpl::decode(const std::vector<int64_t>& ids) {
    std::string text;
    for (auto id : ids) {
        if (id == pad_id_ || id == bos_id_ || id == eos_id_) continue;
        auto it = id_to_token_.find(id);
        if (it != id_to_token_.end()) {
            text += it->second;
        }
    }
    return text;
}

std::vector<int64_t> ABCTokenizerImpl::encode_batch(const std::vector<std::string>& texts) {
    std::vector<int64_t> all_ids;
    for (const auto& text : texts) {
        auto ids = encode(text);
        all_ids.insert(all_ids.end(), ids.begin(), ids.end());
    }
    return all_ids;
}

torch::Tensor ABCTokenizerImpl::encode_to_tensor(const std::string& text) {
    auto ids = encode(text);
    return torch::tensor(ids, torch::kLong).unsqueeze(0);
}

void ABCTokenizerImpl::load_vocab(const std::string& path) {
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        auto pos = line.find(' ');
        if (pos != std::string::npos) {
            std::string token = line.substr(0, pos);
            int64_t id = std::stoll(line.substr(pos + 1));
            token_to_id_[token] = id;
            id_to_token_[id] = token;
        }
    }
}

void ABCTokenizerImpl::save_vocab(const std::string& path) {
    std::ofstream file(path);
    for (const auto& [token, id] : token_to_id_) {
        file << token << " " << id << "\n";
    }
}

void ABCTokenizerImpl::build_from_corpus(const std::vector<std::string>& corpus, int64_t vocab_size) {
    std::unordered_map<std::string, int64_t> pair_freq;
    std::unordered_map<std::string, int64_t> word_freq;

    for (const auto& text : corpus) {
        auto tokens = pre_tokenize_abc(text);
        for (const auto& t : tokens) {
            word_freq[t]++;
        }
    }

    std::vector<std::string> sorted_words;
    for (const auto& [w, f] : word_freq) {
        sorted_words.push_back(w);
    }

    int64_t current_vocab = token_to_id_.size();
    for (const auto& w : sorted_words) {
        if (token_to_id_.find(w) == token_to_id_.end()) {
            token_to_id_[w] = current_vocab;
            id_to_token_[current_vocab] = w;
            current_vocab++;
        }
    }
}

} // namespace model
} // namespace armonia
