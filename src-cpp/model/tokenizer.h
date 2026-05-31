#pragma once
#include "core/tensor.h"
#include <unordered_map>
#include <string>
#include <vector>

namespace armonia {

struct ABCTokenizer {
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<int, std::string> id_to_token;
    int vocab_size;
    const int pad_id = 0, bos_id = 1, eos_id = 2, unk_id = 3;

    ABCTokenizer() {
        token_to_id["<pad>"] = 0; id_to_token[0] = "<pad>";
        token_to_id["<s>"]   = 1; id_to_token[1] = "<s>";
        token_to_id["</s>"]  = 2; id_to_token[2] = "</s>";
        token_to_id["<unk>"] = 3; id_to_token[3] = "<unk>";
        token_to_id["<bar>"] = 4; id_to_token[4] = "<bar>";
        token_to_id["\n"]    = 5; id_to_token[5] = "\n";
        token_to_id[" "]     = 6; id_to_token[6] = " ";
        vocab_size = 7;
    }

    std::vector<std::string> pre_tokenize(const std::string& text) {
        std::vector<std::string> tokens;
        std::string current;
        for (char c : text) {
            if (c == '|' || c == '\n' || c == ' ' || c == ':' ||
                c == '[' || c == ']' || c == '(' || c == ')') {
                if (!current.empty()) { tokens.push_back(current); current.clear(); }
                if (c == '|') tokens.push_back("<bar>");
                else if (c == '\n') tokens.push_back("\n");
                else if (c == ' ') tokens.push_back(" ");
                else tokens.push_back(std::string(1, c));
            } else if (c == ',' || c == '\'') {
                current += c;
            } else {
                current += c;
            }
        }
        if (!current.empty()) tokens.push_back(current);
        return tokens;
    }

    std::vector<int> encode(const std::string& text, bool add_special = true) {
        std::vector<int> ids;
        if (add_special) ids.push_back(bos_id);
        auto tokens = pre_tokenize(text);
        for (const auto& t : tokens) {
            auto it = token_to_id.find(t);
            ids.push_back(it != token_to_id.end() ? it->second : unk_id);
        }
        if (add_special) ids.push_back(eos_id);
        return ids;
    }

    std::string decode(const std::vector<int>& ids) {
        std::string result;
        for (int id : ids) {
            if (id == pad_id || id == bos_id || id == eos_id) continue;
            auto it = id_to_token.find(id);
            if (it != id_to_token.end()) {
                if (it->second == "<bar>") result += "|";
                else if (it->second == "\n") result += "\n";
                else result += it->second;
            }
        }
        return result;
    }

    void build_from_corpus(const std::vector<std::string>& corpus, int target_size = 2000) {
        std::unordered_map<std::string, int> freq;
        for (const auto& text : corpus) {
            auto tokens = pre_tokenize(text);
            for (const auto& t : tokens) freq[t]++;
        }

        std::vector<std::pair<int, std::string>> sorted;
        for (const auto& [t, f] : freq)
            sorted.push_back({f, t});
        std::sort(sorted.begin(), sorted.end(),
            [](auto& a, auto& b) { return a.first > b.first; });

        int next_id = vocab_size;
        for (auto& [f, t] : sorted) {
            if (token_to_id.count(t)) continue;
            if (next_id >= target_size) break;
            token_to_id[t] = next_id;
            id_to_token[next_id] = t;
            next_id++;
        }
        vocab_size = next_id;
    }

    void save(const std::string& path) {
        std::ofstream file(path);
        for (const auto& [t, id] : token_to_id)
            file << id << " " << t << "\n";
    }

    void load(const std::string& path) {
        std::ifstream file(path);
        std::string line, token;
        int id;
        while (std::getline(file, line)) {
            std::stringstream ss(line);
            ss >> id;
            std::getline(ss, token);
            if (!token.empty() && token[0] == ' ') token = token.substr(1);
            token_to_id[token] = id;
            id_to_token[id] = token;
        }
        vocab_size = token_to_id.size();
    }
};

struct ABCSample {
    std::vector<int> input_ids;
    std::string raw_abc;
};

struct ABCDataset {
    std::vector<ABCSample> samples;
    ABCTokenizer* tokenizer;

    ABCDataset(ABCTokenizer* tok) : tokenizer(tok) {}

    void load_jsonl(const std::string& path) {
        std::ifstream file(path);
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty()) continue;
            auto ids = tokenizer->encode(line, true);
            samples.push_back({ids, line});
        }
    }

    size_t size() const { return samples.size(); }
};

} // namespace armonia
