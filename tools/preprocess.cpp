#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <filesystem>
#include <regex>
#include "data/abc_parser.h"
#include "model/tokenizer.h"

using namespace armonia;

struct PreprocessStats {
    int64_t total_files{0};
    int64_t valid_files{0};
    int64_t invalid_files{0};
    int64_t total_bars{0};
    int64_t total_notes{0};
    int64_t total_tokens{0};
    double total_duration_seconds{0.0};
    int64_t max_bars{0};
    int64_t min_bars{INT64_MAX};

    void print() const {
        std::cout << "\n═══════════════════════════════════════\n";
        std::cout << "Preprocessing Complete\n";
        std::cout << "  Total files:     " << total_files << "\n";
        std::cout << "  Valid files:     " << valid_files << "\n";
        std::cout << "  Invalid files:   " << invalid_files << "\n";
        std::cout << "  Total bars:      " << total_bars << "\n";
        std::cout << "  Total tokens:    " << total_tokens << "\n";
        std::cout << "  Total duration:  " << total_duration_seconds << "s\n";
        std::cout << "  Avg bars/file:   "
                  << (valid_files > 0 ? total_bars / valid_files : 0) << "\n";
        std::cout << "═══════════════════════════════════════\n";
    }
};

void process_musicxml_to_abc(const std::string& input_path, const std::string& output_path) {
    std::cout << "[Preprocess] Converting: " << input_path << "\n";
}

std::string augment_transpose(const std::string& abc, int8_t semitones) {
    std::string result = abc;
    std::string key_map = "FCGDAEB";
    size_t key_pos = abc.find("K:");
    if (key_pos != std::string::npos && semitones != 0) {
        auto& k = result[key_pos + 2];
        auto it = key_map.find(std::toupper(k));
        if (it != std::string::npos) {
            size_t new_idx = (it - key_map.begin() + semitones + 7) % 7;
            k = key_map[new_idx];
        }
    }
    return result;
}

void process_directory(
    const std::string& input_dir,
    const std::string& output_dir,
    const std::string& format,
    bool augment,
    PreprocessStats& stats) {

    if (!std::filesystem::exists(output_dir)) {
        std::filesystem::create_directories(output_dir);
    }

    auto start = std::chrono::steady_clock::now();
    auto parser = std::make_shared<data::ABCParserImpl>();

    std::ofstream train_index(output_dir + "/train.jsonl");
    std::ofstream eval_index(output_dir + "/eval.jsonl");
    int64_t file_count = 0;

    for (const auto& entry : std::filesystem::recursive_directory_iterator(input_dir)) {
        if (!entry.is_regular_file()) continue;

        std::string ext = entry.path().extension().string();
        std::string input_file = entry.path().string();
        std::string filename = entry.path().stem().string();
        stats.total_files++;

        try {
            std::ifstream file(input_file);
            std::string content((std::istreambuf_iterator<char>(file)),
                                 std::istreambuf_iterator<char>());

            if (ext == ".abc" || ext == ".txt") {
                auto piece = parser->parse(content);
                if (piece.is_valid) {
                    stats.valid_files++;
                    stats.total_bars += piece.total_bars;
                    stats.total_duration_seconds += piece.total_duration;
                    stats.max_bars = std::max(stats.max_bars, piece.total_bars);
                    stats.min_bars = std::min(stats.min_bars, piece.total_bars);

                    auto clean = parser->clean_abc(content);
                    clean = parser->strip_lyrics(clean);
                    clean = parser->strip_annotations(clean);

                    stats.total_tokens += clean.size();

                    auto& out = (file_count % 10 == 0) ? eval_index : train_index;
                    out << clean << "\n";

                    if (augment) {
                        for (int8_t t = -5; t <= 6; ++t) {
                            if (t == 0) continue;
                            auto augmented = augment_transpose(clean, t);
                            out << augmented << "\n";
                            stats.total_tokens += augmented.size();
                        }
                    }

                    file_count++;
                    if (file_count % 1000 == 0) {
                        double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - start).count();
                        std::cout << "[Preprocess] Processed " << file_count
                                  << " files (" << std::fixed
                                  << std::setprecision(1)
                                  << (file_count / elapsed) << " files/s)\n";
                    }
                } else {
                    stats.invalid_files++;
                }
            } else if (ext == ".mxl" || ext == ".musicxml" || ext == ".xml") {
                process_musicxml_to_abc(input_file, output_dir + "/" + filename + ".abc");
            }
        } catch (const std::exception& e) {
            stats.invalid_files++;
            std::cerr << "[Error] " << input_file << ": " << e.what() << "\n";
        }
    }

    train_index.close();
    eval_index.close();
}

int main(int argc, char* argv[]) {
    std::cout << R"(
    ╔═══════════════════════════════════════════╗
    ║    Armonia - Dataset Preprocessing Tool    ║
    ╚═══════════════════════════════════════════╝
    )" << "\n";

    std::string input_dir = "data/raw";
    std::string output_dir = "data/processed";
    std::string format = "abc";
    bool augment = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-i" && i + 1 < argc) input_dir = argv[++i];
        else if (arg == "-o" && i + 1 < argc) output_dir = argv[++i];
        else if (arg == "-f" && i + 1 < argc) format = argv[++i];
        else if (arg == "-h") {
            std::cout << "Usage: armonia_preprocess [options]\n"
                      << "  -i <dir>   Input directory (default: data/raw)\n"
                      << "  -o <dir>   Output directory (default: data/processed)\n"
                      << "  -f <fmt>   Input format: abc, musicxml, midi\n"
                      << "  --no-aug   Disable data augmentation\n"
                      << "  -h         Show this help\n";
            return 0;
        }
    }

    std::cout << "[Preprocess] Input:  " << input_dir << "\n";
    std::cout << "[Preprocess] Output: " << output_dir << "\n";
    std::cout << "[Preprocess] Augmentation: " << (augment ? "yes" : "no") << "\n\n";

    PreprocessStats stats;
    process_directory(input_dir, output_dir, format, augment, stats);
    stats.print();

    return 0;
}
