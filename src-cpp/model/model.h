#pragma once
#include "core/tensor.h"
#include "core/attention.h"
#include "core/layers.h"
#include <vector>
#include <string>

namespace armonia {

struct PatchEncoder : Module {
    Linear patch_linear;
    Embedding bar_position_emb;
    int patch_size, hidden_size;

    PatchEncoder(int hidden_size_, int patch_size_ = 16, int max_seq_len = 2048)
        : patch_linear(hidden_size_ * patch_size_, hidden_size_, false),
          bar_position_emb(max_seq_len, hidden_size_),
          patch_size(patch_size_), hidden_size(hidden_size_) {}

    Matrix patchify(const Matrix& token_embeddings) {
        int seq_len = token_embeddings.rows();
        int h_dim = token_embeddings.cols();
        int ps = patch_size;
        int num_patches = (seq_len + ps - 1) / ps;
        int padded_len = num_patches * ps;

        Matrix padded = Matrix::Zero(padded_len, h_dim);
        padded.topRows(seq_len) = token_embeddings;

        Matrix patches(num_patches, ps * h_dim);
        for (int i = 0; i < num_patches; i++) {
            patches.row(i) = padded.block(i * ps, 0, ps, h_dim)
                .transpose().reshaped<Eigen::RowMajor>(1, ps * h_dim);
        }
        return patch_linear.forward(patches);
    }

    Matrix unpatchify(const Matrix& patch_embeddings, int seq_len) {
        int num_patches = patch_embeddings.rows();
        int h_dim = patch_embeddings.cols();
        int ps = patch_size;

        Matrix out = Matrix::Zero(num_patches * ps, h_dim);
        for (int i = 0; i < num_patches; i++) {
            Matrix patch_flat = patch_linear.forward_backward(
                Matrix::Identity(1, h_dim), patch_embeddings.row(i));
            out.block(i * ps, 0, ps, h_dim) = patch_flat.reshaped(ps, h_dim);
        }
        return out.topRows(seq_len);
    }

    std::vector<Tensor*> parameters() override { return patch_linear.parameters(); }
};

struct ArmoniaModel : Module {
    Embedding token_embedding;
    PositionalEncoding pos_encoding;
    PatchEncoder patch_encoder;
    TransformerDecoder patch_level_decoder;
    TransformerDecoder char_level_decoder;
    Linear lm_head;

    int vocab_size, hidden_size, num_heads, intermediate_size;
    int patch_level_layers, char_level_layers;

    ArmoniaModel(int vocab_size_ = 2000, int hidden_size_ = 1280,
                 int num_heads_ = 20, int intermediate_size_ = 5120,
                 int patch_level_layers_ = 20, int char_level_layers_ = 6,
                 int patch_size_ = 16, int max_seq_len_ = 1024)
        : token_embedding(vocab_size_, hidden_size_),
          pos_encoding(max_seq_len_, hidden_size_),
          patch_encoder(hidden_size_, patch_size_, max_seq_len_),
          patch_level_decoder(patch_level_layers_, hidden_size_, num_heads_, intermediate_size_),
          char_level_decoder(char_level_layers_, hidden_size_, num_heads_, intermediate_size_),
          lm_head(hidden_size_, vocab_size_, false),
          vocab_size(vocab_size_), hidden_size(hidden_size_),
          num_heads(num_heads_), intermediate_size(intermediate_size_),
          patch_level_layers(patch_level_layers_), char_level_layers(char_level_layers_) {}

    Matrix forward(const std::vector<int>& input_ids, bool causal = true) {
        int seq_len = input_ids.size();
        Matrix token_embeds = token_embedding.forward(input_ids);
        Matrix pos_embeds_val = pos_encoding.forward(seq_len);
        token_embeds = token_embeds + pos_embeds_val;

        Matrix patches = patch_encoder.patchify(token_embeds);
        Matrix patch_out = patch_level_decoder.forward(patches, causal);
        Matrix unpatched = patch_encoder.unpatchify(patch_out, seq_len);
        Matrix final_embeds = char_level_decoder.forward(unpatched, causal);
        return lm_head.forward(final_embeds);
    }

    Matrix forward_backward(const std::vector<int>& input_ids,
                            const Matrix& grad_output, bool causal = true) {
        int seq_len = input_ids.size();
        Matrix token_embeds = token_embedding.forward(input_ids);
        Matrix pos_embeds_val = pos_encoding.forward(seq_len);
        token_embeds = token_embeds + pos_embeds_val;

        Matrix patches = patch_encoder.patchify(token_embeds);
        Matrix patch_out = patch_level_decoder.forward(patches, causal);
        Matrix unpatched = patch_encoder.unpatchify(patch_out, seq_len);
        Matrix final_embeds = char_level_decoder.forward(unpatched, causal);

        // LM head backward
        Matrix grad_lm = lm_head.forward_backward(final_embeds, grad_output);

        // Char decoder backward
        Matrix grad_char = char_level_decoder.forward_backward(unpatched, grad_lm, causal);

        // Unpatchify backward (approximate)
        Matrix grad_patches = patch_level_decoder.forward_backward(patches, grad_char, causal);

        // Embedding backward
        Matrix grad_embed(token_embeds.rows(), token_embeds.cols());
        // Simplified: just pass through
        return grad_embed;
    }

    std::vector<int> generate(const std::vector<int>& input_ids, int max_new_tokens = 256,
                              float temperature = 0.8f, int top_k = 40) {
        std::vector<int> result = input_ids;
        static std::mt19937 gen(std::random_device{}());

        for (int i = 0; i < max_new_tokens; i++) {
            Matrix logits = forward(result, true);
            Vector last_logits = logits.row(logits.rows() - 1);

            // Temperature
            if (temperature > 0) last_logits /= temperature;

            // Top-k filtering
            if (top_k > 0 && top_k < vocab_size) {
                std::vector<std::pair<float, int>> sorted;
                for (int j = 0; j < vocab_size; j++)
                    sorted.push_back({last_logits(j), j});
                std::sort(sorted.begin(), sorted.end(),
                    [](auto& a, auto& b) { return a.first > b.first; });
                float threshold = sorted[top_k - 1].first;
                for (int j = 0; j < vocab_size; j++)
                    if (last_logits(j) < threshold)
                        last_logits(j) = -1e9f;
            }

            // Softmax + sample
            float max_val = last_logits.maxCoeff();
            Vector probs = (last_logits.array() - max_val).exp();
            probs /= probs.sum();

            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            float r = dist(gen);
            float cumsum = 0.0f;
            int next_token = 2; // EOS
            for (int j = 0; j < vocab_size; j++) {
                cumsum += probs(j);
                if (r < cumsum) { next_token = j; break; }
            }

            if (next_token == 2) break; // EOS
            result.push_back(next_token);
        }
        return result;
    }

    std::vector<Tensor*> parameters() override {
        auto p = token_embedding.parameters();
        auto pp = patch_encoder.parameters();
        auto lp = patch_level_decoder.parameters();
        auto cp = char_level_decoder.parameters();
        auto hp = lm_head.parameters();
        p.insert(p.end(), pp.begin(), pp.end());
        p.insert(p.end(), lp.begin(), lp.end());
        p.insert(p.end(), cp.begin(), cp.end());
        p.insert(p.end(), hp.begin(), hp.end());
        return p;
    }
};

} // namespace armonia
