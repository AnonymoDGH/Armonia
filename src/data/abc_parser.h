#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace armonia {
namespace data {

struct ABCHeader {
    std::string reference_number;
    std::string title;
    std::string composer;
    std::string meter;
    std::string length;
    std::string key;
    std::string tempo;
    std::string unit_note_length;
    std::string macro;
    std::string voice_tags;
    std::vector<std::string> voices;
    std::unordered_map<std::string, std::string> fields;
};

struct ABCNote {
    char pitch;
    int8_t octave;
    double duration;
    bool is_rest;
    bool is_chord;
    bool is_tie;
    std::string accidental;
    std::vector<std::string> decorations;
    double start_time;
};

struct ABCBar {
    int64_t bar_number;
    std::vector<ABCNote> notes;
    std::string barline_type;
    double start_time;
    double duration;
};

struct ABCPiece {
    ABCHeader header;
    std::vector<ABCBar> bars;
    std::string raw_abc;
    double total_duration;
    int64_t total_bars;
    bool is_valid;
    std::string validation_error;
};

class ABCParserImpl {
public:
    ABCParserImpl() = default;
    ~ABCParserImpl() = default;

    ABCPiece parse(const std::string& abc_text);
    std::vector<ABCPiece> parse_multi(const std::string& abc_text);
    bool validate(const ABCPiece& piece);
    std::string to_interleaved(const ABCPiece& piece);
    std::string to_midi_events(const ABCPiece& piece);
    std::string to_musicxml(const ABCPiece& piece);

    std::vector<std::string> split_voices(const std::string& abc_text);
    std::vector<ABCBar> extract_bars(const std::string& body);
    std::string extract_header_value(const std::string& header, char field);

    bool is_valid_abc(const std::string& abc_text);
    std::string clean_abc(const std::string& abc_text);
    std::string strip_lyrics(const std::string& abc_text);
    std::string strip_annotations(const std::string& abc_text);

    struct Stats {
        int64_t total_bars;
        int64_t total_notes;
        int64_t total_voices;
        int64_t unique_pitches;
        double duration_seconds;
        double note_density;
    };
    Stats compute_stats(const ABCPiece& piece);

private:
    int64_t current_pos_{0};
    std::string current_text_;

    ABCHeader parse_header();
    std::vector<ABCBar> parse_body(const std::string& meter);
    ABCNote parse_note(const std::string& token);
    double parse_duration(const std::string& token);
    char parse_pitch(const std::string& token);
    double meter_to_beats_per_bar(const std::string& meter);
    double get_note_duration_multiplier(char pitch, int8_t octave);
};

using ABCParser = std::shared_ptr<ABCParserImpl>;

} // namespace data
} // namespace armonia
