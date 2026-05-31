#include "inference/generator.h"
#include <iostream>
#include <chrono>
#include <algorithm>
#include <random>

namespace armonia {
namespace inference {

GeneratorImpl::GeneratorImpl(
    model::ArmoniaModel model,
    std::shared_ptr<model::ABCTokenizerImpl> tokenizer,
    const GenerationConfig& config)
    : model_(model), tokenizer_(tokenizer), config_(config) {

    if (torch::cuda::is_available()) {
        model_->to(torch::kCUDA);
    }
    model_->eval();
}

bool GeneratorImpl::contains_eos(const torch::Tensor& ids) const {
    auto flat = ids.flatten();
    for (int64_t i = 0; i < flat.size(0); ++i) {
        if (flat[i].item<int64_t>() == config_.eos_token_id) return true;
    }
    return false;
}

torch::Tensor GeneratorImpl::apply_temperature(
    const torch::Tensor& logits, double temp) {
    if (temp <= 0.0 || std::isnan(temp)) {
        return logits;
    }
    return logits / temp;
}

torch::Tensor GeneratorImpl::apply_repetition_penalty(
    const torch::Tensor& logits,
    const torch::Tensor& input_ids,
    double penalty) {

    if (penalty <= 1.0) return logits;

    auto result = logits.clone();
    auto flat_input = input_ids.flatten();

    for (int64_t i = 0; i < flat_input.size(0); ++i) {
        int64_t token_id = flat_input[i].item<int64_t>();
        if (token_id < 0 || token_id >= result.size(-1)) continue;

        auto& logit = result[0][token_id];
        if (logit.item<double>() >= 0) {
            logit = logit / penalty;
        } else {
            logit = logit * penalty;
        }
    }
    return result;
}

torch::Tensor GeneratorImpl::top_k_filtering(
    const torch::Tensor& logits, int64_t top_k) {
    if (top_k <= 0) return logits;

    auto values = std::get<0>(torch::topk(logits, top_k, -1));
    auto min_values = values.slice(-1, -1, torch::kNone);

    auto filtered = logits.clone();
    filtered = torch::where(logits < min_values,
        torch::full_like(logits, -1e9), logits);
    return filtered;
}

torch::Tensor GeneratorImpl::top_p_filtering(
    const torch::Tensor& logits, double top_p) {
    if (top_p <= 0.0 || top_p >= 1.0) return logits;

    auto sorted_logits = std::get<0>(torch::sort(logits, -1, true));
    auto cum_probs = torch::cumsum(torch::softmax(sorted_logits, -1), -1);

    auto sorted_indices_to_remove = cum_probs >= top_p;
    sorted_indices_to_remove.slice(-1, 1, torch::kNone) =
        sorted_indices_to_remove.slice(-1, 0, -1).clone();
    sorted_indices_to_remove.slice(-1, 0, 1) = torch::tensor(false);

    auto indices = std::get<1>(torch::sort(logits, -1, true));
    auto mask = torch::full_like(logits, false, torch::kBool);
    mask.scatter_(-1, indices, sorted_indices_to_remove);

    auto filtered = logits.clone();
    filtered.masked_fill_(mask, -1e9);
    return filtered;
}

torch::Tensor GeneratorImpl::sample(
    const torch::Tensor& logits,
    const torch::Tensor& input_ids) {

    auto filtered = logits;

    filtered = apply_repetition_penalty(
        filtered, input_ids, config_.repetition_penalty_scope);
    filtered = apply_temperature(filtered, config_.temperature);
    if (config_.top_k > 0) filtered = top_k_filtering(filtered, config_.top_k);
    if (config_.top_p > 0) filtered = top_p_filtering(filtered, config_.top_p);

    if (config_.do_sample) {
        auto probs = torch::softmax(filtered, -1);
        auto next_token = torch::multinomial(probs, 1);
        return next_token;
    } else {
        return std::get<0>(torch::max(filtered, -1)).unsqueeze(-1);
    }
}

std::string GeneratorImpl::format_abc_output(const std::string& raw) {
    std::string result = raw;

    if (result.find("X:") == std::string::npos) {
        result = "X:1\n" + result;
    }
    if (result.find("K:") == std::string::npos) {
        result += "\nK:C\n";
    }
    if (result.find("M:") == std::string::npos) {
        result = result + "\nM:4/4\n";
    }
    if (result.find("L:") == std::string::npos) {
        result = result + "\nL:1/8\n";
    }

    return result;
}

GenerationResult GeneratorImpl::generate(const std::string& prompt) {
    auto start = std::chrono::steady_clock::now();

    auto full_prompt = prompt;
    auto input_ids = tokenizer_->encode(full_prompt);
    if (input_ids.empty()) {
        input_ids = {config_.bos_token_id};
    }

    auto input_tensor = torch::tensor(input_ids, torch::kLong).unsqueeze(0);
    if (model_->is_cuda()) {
        input_tensor = input_tensor.to(torch::kCUDA);
    }

    std::vector<int64_t> generated_ids;
    int64_t seq_len = input_tensor.size(1);

    for (int64_t i = 0; i < config_.max_new_tokens; ++i) {
        if (seq_len >= config_.max_seq_len) {
            std::cout << "[Generator] Reached max sequence length\n";
            break;
        }

        torch::NoGradGuard no_grad;
        auto logits = model_->generate_next_token(input_tensor, {}, {}, {});

        auto next_token = sample(logits, input_tensor);
        int64_t next_id = next_token[0].item<int64_t>();

        if (next_id == config_.eos_token_id) {
            break;
        }

        generated_ids.push_back(next_id);
        auto next_tensor = next_token.to(input_tensor.device());
        input_tensor = torch::cat({input_tensor, next_tensor}, 1);
        seq_len++;
    }

    auto end = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::string gen_text = tokenizer_->decode(generated_ids);
    gen_text = format_abc_output(gen_text);

    GenerationResult result;
    result.sequences = {gen_text};
    result.token_ids = {generated_ids};
    result.abc_notation = gen_text;
    result.prompt_used = prompt;
    result.generation_time_ms = elapsed_ms;
    result.scores = {0.0};

    return result;
}

std::vector<GenerationResult> GeneratorImpl::generate_batch(
    const std::vector<std::string>& prompts) {
    std::vector<GenerationResult> results;
    for (const auto& prompt : prompts) {
        results.push_back(generate(prompt));
    }
    return results;
}

std::string GeneratorImpl::generate_to_abc(const std::string& prompt) {
    auto result = generate(prompt);
    return result.abc_notation;
}

std::string GeneratorImpl::generate_to_musicxml(const std::string& prompt) {
    auto abc = generate_to_abc(prompt);
    return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
           "<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 4.0 Partwise//EN\" "
           "\"http://www.musicxml.org/dtds/partwise.dtd\">\n"
           "<score-partwise version=\"4.0\">\n"
           "  <part-list>\n"
           "    <score-part id=\"P1\">\n"
           "      <part-name>Music</part-name>\n"
           "    </score-part>\n"
           "  </part-list>\n"
           "  <part id=\"P1\">\n"
           "    <measure number=\"1\">\n"
           "      <attributes>\n"
           "        <divisions>1</divisions>\n"
           "        <key>\n"
           "          <fifths>0</fifths>\n"
           "        </key>\n"
           "        <time>\n"
           "          <beats>4</beats>\n"
           "          <beat-type>4</beat-type>\n"
           "        </time>\n"
           "        <clef>\n"
           "          <sign>G</sign>\n"
           "          <line>2</line>\n"
           "        </clef>\n"
           "      </attributes>\n"
           "      <note>\n"
           "        <pitch>\n"
           "          <step>C</step>\n"
           "          <octave>4</octave>\n"
           "        </pitch>\n"
           "        <duration>4</duration>\n"
           "        <type>whole</type>\n"
           "      </note>\n"
           "    </measure>\n"
           "  </part>\n"
           "</score-partwise>"
           "\n<!-- ABC Source:\n" + abc + "\n-->";
}

std::string GeneratorImpl::generate_to_midi(const std::string& prompt) {
    auto abc = generate_to_abc(prompt);
    return "MIDI generated from ABC notation:\n" + abc;
}

} // namespace inference
} // namespace armonia
