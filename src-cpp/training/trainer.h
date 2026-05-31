#pragma once
#include "core/tensor.h"
#include "core/layers.h"
#include "core/attention.h"
#include <cmath>
#include <random>
#include <fstream>
#include <vector>

namespace armonia {

struct ABCDataset {
    std::vector<int> all_ids;
    std::vector<int> seq_lens;
    int num_sequences;
    int vocab_size;  // known from tokenizer

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::cerr << "Cannot open " << path << std::endl; return false; }
        int n; f.read((char*)&n, sizeof(int));
        num_sequences = n;
        seq_lens.resize(n);
        f.read((char*)seq_lens.data(), n * sizeof(int));
        int total = 0;
        for (int l : seq_lens) total += l;
        all_ids.resize(total);
        f.read((char*)all_ids.data(), total * sizeof(int));
        // Auto-detect vocab size from max ID
        int max_id = 0;
        for (int id : all_ids) if (id > max_id) max_id = id;
        vocab_size = max_id + 1;
        std::cout << "Loaded " << num_sequences << " sequences, " << total << " tokens, vocab=" << vocab_size << std::endl;
        return true;
    }

    // Get a batch of sequences as a flat vector (batch_size sequences, each of length ctx)
    std::vector<std::vector<int>> get_batch(int offset, int batch_size, int ctx) {
        std::vector<std::vector<int>> batch;
        for (int i = 0; i < batch_size; i++) {
            int idx = (offset + i) % num_sequences;
            int len = seq_lens[idx];
            int start = 0;
            for (int j = 0; j < idx; j++) start += seq_lens[j];
            int ctx_actual = std::min(ctx, len - 1);
            std::vector<int> x(all_ids.begin() + start, all_ids.begin() + start + ctx_actual);
            batch.push_back(x);
        }
        return batch;
    }
};

struct AdamW {
    std::vector<Tensor*> params;
    float lr, beta1, beta2, eps, wd;
    int t = 0;
    std::vector<Matrix> m, v;

    AdamW(std::vector<Tensor*> p, float lr_ = 3e-4f, float wd_ = 0.01f)
        : params(p), lr(lr_), beta1(0.9f), beta2(0.999f), eps(1e-8f), wd(wd_) {
        for (auto* pp : params) if (pp) { m.push_back(Matrix::Zero(pp->data.rows(), pp->data.cols())); v.push_back(Matrix::Zero(pp->data.rows(), pp->data.cols())); }
    }

    void step() {
        t++;
        for (size_t i = 0; i < params.size(); i++) {
            auto* p = params[i]; if (!p) continue;
            p->data *= (1.0f - lr * wd);
            m[i] = beta1 * m[i] + (1.0f - beta1) * p->grad;
            v[i] = beta2 * v[i] + (1.0f - beta2) * p->grad.cwiseProduct(p->grad);
            float bc1 = 1.0f - std::pow(beta1, t), bc2 = 1.0f - std::pow(beta2, t);
            p->data -= lr * (m[i] / bc1).cwiseQuotient((v[i] / bc2).array().sqrt().matrix() + Matrix::Constant(v[i].rows(), v[i].cols(), eps));
        }
    }
};

struct Trainer {
    ArmoniaModel* model;
    ABCDataset* dataset;
    AdamW optim;
    int step = 0, total_steps, batch_size, ctx_len;

    Trainer(ArmoniaModel* m, ABCDataset* d, int steps, float lr = 3e-4f, int bs = 4, int ctx = 128)
        : model(m), dataset(d), optim(m->params(), lr), total_steps(steps), batch_size(bs), ctx_len(ctx) {}

    float train_step() {
        int offset = (step * batch_size) % dataset->num_sequences;
        std::vector<std::vector<int>> batch = dataset->get_batch(offset, batch_size, ctx_len);

        float total_loss = 0;
        model->zero_grad();

        for (int s = 0; s < batch_size; s++) {
            auto& seq = batch[s];
            if ((int)seq.size() < 2) continue;

            auto& x = seq; // input: first N-1 tokens
            std::vector<int> y(seq.size());
            for (size_t i = 0; i + 1 < seq.size(); i++) y[i] = seq[i + 1];
            y.pop_back();
            x.pop_back();

            Matrix logits = model->forward(x, true);
            float loss = cross_entropy(logits, y);
            total_loss += loss;

            Matrix grad = ce_grad(logits, y);
            model->backward(x, grad);
        }

        total_loss /= batch_size;

        // gradient accumulation: divide by batch size
        auto params = model->params();
        for (auto* p : params) if (p) p->grad /= (float)batch_size;

        // clip
        float gn = 0;
        for (auto* p : params) if (p) gn += p->grad.squaredNorm();
        gn = std::sqrt(gn);
        if (gn > 5.0f) { float s = 5.0f / gn; for (auto* p : params) if (p) p->grad *= s; }

        optim.step();
        step++;

        // LR schedule: cosine with warmup
        float warmup = total_steps * 0.02f;
        if (step < warmup) optim.lr = 3e-4f * step / warmup;
        else {
            float p = (float)(step - warmup) / (total_steps - warmup);
            optim.lr = 3e-4f * 0.5f * (1.0f + std::cos(M_PI * p));
        }

        return total_loss;
    }

    void save(const std::string& path) {
        std::ofstream f(path, std::ios::binary);
        if (!f) return;
        auto params = model->params();
        int n = params.size(); f.write((char*)&n, sizeof(int));
        for (auto* p : params) { if (!p) continue; int r = p->data.rows(), c = p->data.cols(); f.write((char*)&r, sizeof(int)); f.write((char*)&c, sizeof(int)); f.write((char*)p->data.data(), r * c * sizeof(float)); }
    }

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return;
        int n; f.read((char*)&n, sizeof(int));
        auto params = model->params();
        for (int i = 0; i < n && i < (int)params.size(); i++) { auto* p = params[i]; if (!p) continue; int r, c; f.read((char*)&r, sizeof(int)); f.read((char*)&c, sizeof(int)); f.read((char*)p->data.data(), r * c * sizeof(float)); }
    }
};

} // namespace armonia
