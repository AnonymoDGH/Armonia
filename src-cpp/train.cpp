#include "core/tensor.h"
#include "core/layers.h"
#include "core/attention.h"
#include "training/trainer.h"
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>

using namespace armonia;

std::vector<std::string> load_vocab_bin(const std::string& path) {
    std::vector<std::string> itos;
    std::ifstream f(path, std::ios::binary);
    if (!f) return itos;
    int n;
    f.read((char*)&n, sizeof(int));
    itos.resize(n);
    for (int i = 0; i < n; i++) {
        int len;
        f.read((char*)&len, sizeof(int));
        std::string s(len, '\0');
        f.read(&s[0], len);
        itos[i] = s;
    }
    return itos;
}

std::string decode(const std::vector<int>& tokens, const std::vector<std::string>& itos) {
    std::string out;
    for (int t : tokens) {
        if ((int)itos.size() <= t) continue;
        if (t == 1) continue; // BOS
        if (t == 2) break;    // EOS
        std::string s = itos[t];
        if (s.empty() || s[0] == '<') continue; // skip PAD/UNK
        out += s;
    }
    return out;
}

int main() {
    std::cout << "Armonia - Training on IrishMAN (real ABC music data)" << std::endl;

    // Load vocab
    auto itos = load_vocab_bin("../data/vocab.bin");
    std::cout << "Loaded vocab with " << itos.size() << " tokens" << std::endl;

    // Load dataset
    ABCDataset dataset;
    if (!dataset.load("../data/sequences.bin")) {
        std::cerr << "Run python/download_irishman.py first!" << std::endl;
        return 1;
    }

    int vocab = dataset.vocab_size;
    int hidden = 128;
    int heads = 2;
    int n_layers = 2;
    int inter = 512;
    int max_len = 256;

    ArmoniaModel model(vocab, hidden, heads, inter, n_layers, max_len);
    std::cout << "Model: " << model.num_params() << " params" << std::endl;
    std::cout << "Arch: vocab=" << vocab << " hidden=" << hidden
              << " heads=" << heads << " layers=" << n_layers << std::endl;

    int steps = 2000;
    int batch_size = 1;
    int ctx = 64;
    Trainer trainer(&model, &dataset, steps, 3e-4f, batch_size, ctx);

    auto start = std::chrono::steady_clock::now();

    for (int step = 0; step < steps; step++) {
        float loss = trainer.train_step();

        if (step % 250 == 0 || step == steps - 1) {
            if (step == 0) {} // no-op
            auto now = std::chrono::steady_clock::now();
            float elapsed = std::chrono::duration<float>(now - start).count();
            float rate = (step + 1) / elapsed;
            std::cout << "Step " << step << "/" << steps
                      << " loss: " << loss
                      << " lr: " << trainer.optim.lr
                      << " (" << elapsed << "s, " << rate << " step/s)" << std::endl;
        }
    }

    auto end = std::chrono::steady_clock::now();
    float total = std::chrono::duration<float>(end - start).count();
    std::cout << "\nTraining complete in " << total << "s" << std::endl;

    std::cout << "Saving checkpoint..." << std::endl;
    trainer.save("armonia_checkpoint.bin");

    // Generate ABC music
    std::cout << "\n--- Generating ABC music ---" << std::endl;
    std::vector<int> prompt = {1, 40}; // <BOS>, 'X' (start of ABC header)
    auto tokens = model.generate(prompt, 300, 0.65f, 12);
    std::string abc = decode(tokens, itos);
    std::cout << "Generated ABC:\n" << abc << std::endl;

    // Save ABC output
    std::ofstream abc_out("generated.abc");
    abc_out << abc;
    abc_out.close();
    std::cout << "\nSaved to generated.abc" << std::endl;

    std::cout << "\nDone!" << std::endl;
    return 0;
}
