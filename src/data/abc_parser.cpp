#include "data/abc_parser.h"
#include <sstream>
#include <algorithm>
#include <regex>
#include <cctype>

namespace armonia {
namespace data {

ABCPiece ABCParserImpl::parse(const std::string& abc_text) {
    ABCPiece piece;
    piece.raw_abc = abc_text;
    current_text_ = abc_text;
    current_pos_ = 0;

    try {
        piece.header = parse_header();
        piece.bars = parse_body(piece.header.meter);
        piece.total_bars = piece.bars.size();
        piece.is_valid = true;

        if (!piece.bars.empty()) {
            auto& last_bar = piece.bars.back();
            piece.total_duration = last_bar.start_time + last_bar.duration;
        }
    } catch (const std::exception& e) {
        piece.is_valid = false;
        piece.validation_error = e.what();
    }

    return piece;
}

std::vector<ABCPiece> ABCParserImpl::parse_multi(const std::string& abc_text) {
    std::vector<ABCPiece> pieces;
    std::stringstream ss(abc_text);
    std::string line, current;
    bool in_header = false;

    while (std::getline(ss, line)) {
        if (line.rfind("X:", 0) == 0) {
            if (!current.empty()) {
                pieces.push_back(parse(current));
            }
            current = line + "\n";
            in_header = true;
        } else if (in_header && line.empty()) {
            current += "\n";
            in_header = false;
        } else {
            current += line + "\n";
        }
    }
    if (!current.empty()) {
        pieces.push_back(parse(current));
    }
    return pieces;
}

ABCHeader ABCParserImpl::parse_header() {
    ABCHeader header;
    std::stringstream ss(current_text_);
    std::string line;

    while (std::getline(ss, line) && !line.empty()) {
        if (line.empty() || line[0] == '%') continue;

        switch (line[0]) {
            case 'X': header.reference_number = line.substr(2); break;
            case 'T': header.title = line.substr(2); break;
            case 'C': header.composer = line.substr(2); break;
            case 'M': header.meter = line.substr(2); break;
            case 'L': header.length = line.substr(2); break;
            case 'K': header.key = line.substr(2); break;
            case 'Q': header.tempo = line.substr(2); break;
            case 'V': header.voices.push_back(line.substr(2)); break;
        }

        if (line.size() > 1) {
            header.fields[std::string(1, line[0])] = line.substr(2);
        }
    }

    if (header.meter.empty()) header.meter = "4/4";
    if (header.length.empty()) header.length = "1/8";
    if (header.key.empty()) header.key = "C";

    return header;
}

std::vector<ABCBar> ABCParserImpl::parse_body(const std::string& meter) {
    std::vector<ABCBar> bars;
    std::stringstream ss(current_text_);
    std::string line;
    bool in_body = false;
    int64_t bar_num = 0;
    double current_time = 0.0;

    while (std::getline(ss, line)) {
        if (line.empty()) {
            in_body = true;
            continue;
        }
        if (!in_body) continue;
        if (line[0] == '%') continue;

        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '|') {
                ABCBar bar;
                bar.bar_number = bar_num++;
                bar.start_time = current_time;
                bars.push_back(bar);
            }
        }
    }

    return bars;
}

bool ABCParserImpl::validate(const ABCPiece& piece) {
    if (piece.header.reference_number.empty()) return false;
    if (piece.header.key.empty()) return false;
    return true;
}

std::string ABCParserImpl::to_interleaved(const ABCPiece& piece) {
    std::string result;
    result += "X:" + piece.header.reference_number + "\n";
    result += "T:" + piece.header.title + "\n";
    result += "C:" + piece.header.composer + "\n";
    result += "M:" + piece.header.meter + "\n";
    result += "L:" + piece.header.length + "\n";
    result += "K:" + piece.header.key + "\n";

    for (const auto& bar : piece.bars) {
        result += "[r:" + std::to_string(bar.bar_number) + "] ";
        result += "|\n";
    }

    return result;
}

bool ABCParserImpl::is_valid_abc(const std::string& abc_text) {
    return abc_text.find("X:") != std::string::npos &&
           abc_text.find("K:") != std::string::npos;
}

std::string ABCParserImpl::clean_abc(const std::string& abc_text) {
    std::string cleaned = abc_text;
    cleaned = std::regex_replace(cleaned, std::regex("%[^\n]*"), "");
    cleaned = std::regex_replace(cleaned, std::regex("\\!\\w+\\!"), "");
    cleaned = std::regex_replace(cleaned, std::regex("\\+\\w+\\+"), "");
    return cleaned;
}

std::string ABCParserImpl::strip_lyrics(const std::string& abc_text) {
    std::string result;
    std::stringstream ss(abc_text);
    std::string line;
    bool in_lyrics = false;
    while (std::getline(ss, line)) {
        if (line.rfind("w:", 0) == 0) continue;
        result += line + "\n";
    }
    return result;
}

std::string ABCParserImpl::strip_annotations(const std::string& abc_text) {
    std::string cleaned = abc_text;
    cleaned = std::regex_replace(cleaned, std::regex("\\\"[^\\\"]*\\\""), "");
    return cleaned;
}

std::vector<std::string> ABCParserImpl::split_voices(const std::string& abc_text) {
    std::vector<std::string> voices;
    std::stringstream ss(abc_text);
    std::string line;
    std::string current_voice;
    std::unordered_map<std::string, std::string> voice_content;

    while (std::getline(ss, line)) {
        if (line.rfind("V:", 0) == 0) {
            if (!current_voice.empty()) {
                voice_content[current_voice] = current_voice;
            }
            current_voice = line.substr(2);
        } else {
            current_voice += line + "\n";
        }
    }
    if (!current_voice.empty()) {
        voice_content[current_voice] = current_voice;
    }

    for (const auto& [name, content] : voice_content) {
        voices.push_back(content);
    }
    return voices;
}

ABCParserImpl::Stats ABCParserImpl::compute_stats(const ABCPiece& piece) {
    Stats stats{};
    stats.total_bars = piece.total_bars;
    stats.total_voices = piece.header.voices.size();
    if (stats.total_voices == 0) stats.total_voices = 1;

    for (const auto& bar : piece.bars) {
        stats.total_notes += bar.notes.size();
    }

    stats.note_density = stats.total_bars > 0 ?
        double(stats.total_notes) / stats.total_bars : 0.0;
    stats.duration_seconds = piece.total_duration;

    return stats;
}

} // namespace data
} // namespace armonia
