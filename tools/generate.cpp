#include <iostream>
#include <memory>
#include <chrono>
#include <iomanip>
#include <string>
#include <torch/torch.h>
#include "model/model.h"
#include "model/tokenizer.h"
#include "inference/generator.h"
#include "utils/config.h"
#include "utils/checkpoint.h"

using namespace armonia;

int main(int argc, char* argv[]) {
    std::cout << R"(
    ╔═══════════════════════════════════════════╗
    ║      Armonia - Sheet Music Generator       ║
    ╚═══════════════════════════════════════════╝
    )" << "\n";

    std::string config_path = "configs/notagen_large.yaml";
    std::string prompt;
    std::string checkpoint_path;
    std::string output_format = "abc";
    int64_t num_samples = 1;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-c" && i + 1 < argc) config_path = argv[++i];
        else if (arg == "-m" && i + 1 < argc) checkpoint_path = argv[++i];
        else if (arg == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "-f" && i + 1 < argc) output_format = argv[++i];
        else if (arg == "-n" && i + 1 < argc) num_samples = std::stoll(argv[++i]);
        else if (arg == "-h") {
            std::cout << "Usage: armonia_generate [options]\n"
                      << "  -c <config>     Config file path\n"
                      << "  -m <checkpoint> Model checkpoint\n"
                      << "  -p <prompt>     Text prompt for generation\n"
                      << "  -f <format>     Output format: abc, musicxml, midi\n"
                      << "  -n <count>      Number of samples to generate\n"
                      << "  -h              Show this help\n";
            return 0;
        }
    }

    if (prompt.empty()) {
        std::cout << "Enter your prompt: ";
        std::getline(std::cin, prompt);
    }

    std::cout << "\n[Armonia] Loading config...\n";
    auto config_mgr = std::make_shared<utils::ConfigManagerImpl>(config_path);
    auto config = config_mgr->load();

    std::cout << "[Armonia] Initializing tokenizer...\n";
    auto tokenizer = std::make_shared<model::ABCTokenizerImpl>(
        model::TokenizerConfig{});

    std::cout << "[Armonia] Initializing model...\n";
    auto model = std::make_shared<model::ArmoniaModelImpl>(config.model_config);
    model->set_tokenizer(tokenizer);

    if (!checkpoint_path.empty()) {
        std::cout << "[Armonia] Loading checkpoint: " << checkpoint_path << "\n";
        torch::load(model, checkpoint_path);
    } else if (!config.model_path.empty()) {
        std::cout << "[Armonia] Loading checkpoint: " << config.model_path << "\n";
        torch::load(model, config.model_path);
    } else {
        std::cout << "[Armonia] Warning: No checkpoint loaded, using random weights\n";
    }

    if (torch::cuda::is_available()) {
        std::cout << "[Armonia] Using CUDA\n";
        model->to(torch::kCUDA);
    } else {
        std::cout << "[Armonia] Using CPU\n";
    }

    auto gen_config = config.generation_config;
    gen_config.num_return_sequences = num_samples;

    auto generator = std::make_shared<inference::GeneratorImpl>(
        model, tokenizer, gen_config);

    std::cout << "\n[Armonia] Generating from prompt:\n";
    std::cout << "  \"" << prompt << "\"\n\n";

    auto start = std::chrono::steady_clock::now();

    std::string result;
    if (output_format == "musicxml") {
        result = generator->generate_to_musicxml(prompt);
    } else if (output_format == "midi") {
        result = generator->generate_to_midi(prompt);
    } else {
        result = generator->generate_to_abc(prompt);
    }

    auto end = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "═══════════════════════════════════════\n";
    std::cout << "Generated Output (" << output_format << "):\n";
    std::cout << "═══════════════════════════════════════\n";
    std::cout << result << "\n";
    std::cout << "═══════════════════════════════════════\n";
    std::cout << "Generation time: " << std::fixed << std::setprecision(1)
              << ms << " ms\n";
    std::cout << "Output format: " << output_format << "\n";

    std::string output_file = "output/generated_" +
        std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) +
        "." + output_format;
    std::ofstream out(output_file);
    if (out) {
        out << result;
        std::cout << "Saved to: " << output_file << "\n";
    }

    return 0;
}
