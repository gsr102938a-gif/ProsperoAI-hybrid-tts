#include "runtime_residency.hpp"
// SPDX-License-Identifier: GPL-3.0-or-later
// Speech through kokoro.cpp on the shared ggml/Vulkan backend. This replaces the prebuilt
// OpenCL archive, whose wall time sat in its own CPU code rather than in any kernel the PS5
// OpenCL shim could forward to the GPU.
#include "kokoro.h"
#include "generated_voice_catalog.hpp"
#include "runtime_voice_catalog.hpp"
#include "ggml-vulkan.h"
#include "storage.hpp"
#include "../../../include/generated_output_path.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C"
{
    int sceKernelDebugOutText(int, const char *);
    std::uint64_t sceKernelGetProcessTime(void);
}

namespace
{
// The voice pack that ships with the model folder. Other packs are additional GGUF files.
constexpr char kModelFile[] = "kokoro-82m-f16.gguf";
std::string voice_file(const char *voice)
{
    if (voice && *voice)
    {
        for (const auto &entry : prospero_voice::runtime_voices(false))
            if (entry.id == voice || entry.filename == voice)
                return entry.filename;
        std::string stem;
        if (prospero_voice::safe_voice_stem(voice, stem))
            return stem + ".gguf";
    }
    return prospero_voice::kokoro[0].filename;
}

void log_line(const char *text)
{
    char line[512];
    std::snprintf(line, sizeof(line), "[prosperoai] %s", text);
    sceKernelDebugOutText(0, line);
}

void forward_log(enum kokoro_log_level, const char *message, void *)
{
    if (!message)
        return;
    char line[512];
    std::snprintf(line, sizeof(line), "[prosperoai] kokoro %s\n", message);
    sceKernelDebugOutText(0, line);
}

std::int16_t to_pcm16(float value)
{
    const float scaled = value * 32767.0f;
    if (scaled > 32767.0f)
        return 32767;
    if (scaled < -32768.0f)
        return -32768;
    return static_cast<std::int16_t>(scaled < 0 ? scaled - 0.5f : scaled + 0.5f);
}

void write_u32(std::FILE *file, std::uint32_t value)
{
    const unsigned char bytes[4] = {static_cast<unsigned char>(value & 0xFF),
                                    static_cast<unsigned char>((value >> 8) & 0xFF),
                                    static_cast<unsigned char>((value >> 16) & 0xFF),
                                    static_cast<unsigned char>((value >> 24) & 0xFF)};
    std::fwrite(bytes, 1, sizeof(bytes), file);
}

void write_u16(std::FILE *file, std::uint16_t value)
{
    const unsigned char bytes[2] = {static_cast<unsigned char>(value & 0xFF),
                                    static_cast<unsigned char>((value >> 8) & 0xFF)};
    std::fwrite(bytes, 1, sizeof(bytes), file);
}

// Kokoro enforces a 512-phoneme ceiling per synthesis call. Keep each chunk safely
// below ~400 bytes, preferring sentence boundaries, then secondary punctuation, then words.
constexpr std::size_t kKokoroMaxChunkBytes = 380;

std::string trim_ascii(const std::string &input)
{
    std::size_t begin = 0;
    while (begin < input.size() && std::isspace(static_cast<unsigned char>(input[begin])))
        ++begin;
    std::size_t end = input.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(input[end - 1])))
        --end;
    return input.substr(begin, end - begin);
}

std::size_t utf8_safe_cut(const std::string &text, std::size_t limit)
{
    if (limit >= text.size())
        return text.size();
    std::size_t cut = limit;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80)
        --cut;
    return cut > 0 ? cut : limit;
}

std::vector<std::string> split_long_chunk(const std::string &text, std::size_t max_bytes)
{
    std::vector<std::string> out;
    std::size_t pos = 0;
    while (pos < text.size())
    {
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])))
            ++pos;
        if (pos >= text.size())
            break;
        const std::size_t remaining = text.size() - pos;
        if (remaining <= max_bytes)
        {
            out.push_back(trim_ascii(text.substr(pos)));
            break;
        }
        const std::size_t limit = pos + max_bytes;
        std::size_t split = 0;
        // Prefer secondary punctuation followed by whitespace.
        for (std::size_t i = limit; i > pos; --i)
        {
            const char c = text[i - 1];
            if ((c == ',' || c == ';' || c == ':') &&
                (i == text.size() || std::isspace(static_cast<unsigned char>(text[i]))))
            {
                split = i;
                break;
            }
        }
        // Fall back to word boundary.
        if (split == 0)
        {
            for (std::size_t i = limit; i > pos; --i)
            {
                if (std::isspace(static_cast<unsigned char>(text[i - 1])))
                {
                    split = i;
                    break;
                }
            }
        }
        // Fall back to a UTF-8 codepoint boundary for unbroken long tokens.
        if (split <= pos)
            split = pos + utf8_safe_cut(text.substr(pos), max_bytes);
        std::string part = trim_ascii(text.substr(pos, split - pos));
        if (!part.empty())
            out.push_back(std::move(part));
        pos = split;
    }
    return out;
}

std::vector<std::string> split_kokoro_chunks(const std::string &raw,
                                             std::size_t max_bytes = kKokoroMaxChunkBytes)
{
    const std::string text = trim_ascii(raw);
    std::vector<std::string> chunks;
    if (text.empty())
        return chunks;
    if (text.size() <= max_bytes)
    {
        chunks.push_back(text);
        return chunks;
    }

    // First pass: split on paragraph newlines and sentence-ending punctuation.
    std::vector<std::string> sentences;
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size(); ++i)
    {
        const char c = text[i];
        bool boundary = false;
        std::size_t end = i + 1;
        if (c == '\n')
        {
            boundary = true;
        }
        else if (c == '.' || c == '!' || c == '?')
        {
            while (end < text.size() &&
                   (text[end] == '.' || text[end] == '!' || text[end] == '?' ||
                    text[end] == '"' || text[end] == '\'' || text[end] == ')' || text[end] == ']'))
                ++end;
            if (end >= text.size() || std::isspace(static_cast<unsigned char>(text[end])))
                boundary = true;
        }
        if (boundary)
        {
            std::string seg = trim_ascii(text.substr(start, end - start));
            if (!seg.empty())
                sentences.push_back(std::move(seg));
            i = end - 1;
            start = end;
        }
    }
    if (start < text.size())
    {
        std::string tail = trim_ascii(text.substr(start));
        if (!tail.empty())
            sentences.push_back(std::move(tail));
    }

    // Second pass: greedily merge short sentences, subdividing any oversized segment.
    std::string current;
    for (const auto &seg : sentences)
    {
        if (seg.size() > max_bytes)
        {
            if (!current.empty())
            {
                chunks.push_back(std::move(current));
                current.clear();
            }
            auto parts = split_long_chunk(seg, max_bytes);
            for (auto &part : parts)
                chunks.push_back(std::move(part));
            continue;
        }
        if (current.empty())
            current = seg;
        else if (current.size() + 1 + seg.size() <= max_bytes)
            current += " " + seg;
        else
        {
            chunks.push_back(std::move(current));
            current = seg;
        }
    }
    if (!current.empty())
        chunks.push_back(std::move(current));
    return chunks;
}

// 16-bit mono PCM, which is what ps5_media_play_wav and the web client already read.
bool write_wav_pcm16(const char *path, const std::vector<std::int16_t> &samples, int rate)
{
    if (samples.empty() || rate <= 0 || samples.size() > (0xFFFFFFFFu - 36u) / 2u)
        return false;
    std::FILE *file = std::fopen(path, "wbx");
    if (!file)
        return false;
    const std::uint32_t data_bytes = static_cast<std::uint32_t>(samples.size()) * 2u;
    std::fwrite("RIFF", 1, 4, file);
    write_u32(file, 36u + data_bytes);
    std::fwrite("WAVEfmt ", 1, 8, file);
    write_u32(file, 16u);
    write_u16(file, 1u); // PCM
    write_u16(file, 1u); // mono
    write_u32(file, static_cast<std::uint32_t>(rate));
    write_u32(file, static_cast<std::uint32_t>(rate) * 2u);
    write_u16(file, 2u);
    write_u16(file, 16u);
    std::fwrite("data", 1, 4, file);
    write_u32(file, data_bytes);
    for (const std::int16_t value : samples)
        write_u16(file, static_cast<std::uint16_t>(value));
    const bool complete = std::ferror(file) == 0;
    return std::fclose(file) == 0 && complete;
}
} // namespace

extern "C" int ps5_kokoro_tts_generate(const char *root, const char *voice_id, const char *prompt, char *response,
                                       std::size_t response_capacity,
                                       std::uint64_t *elapsed_microseconds,
                                       void (*progress)(const char *))
{
    if (!root || !*root || !prompt || !*prompt || !response || response_capacity == 0)
        return 1;
    const std::vector<std::string> chunks = split_kokoro_chunks(prompt);
    if (chunks.empty())
    {
        std::snprintf(response, response_capacity, "Speech prompt is empty.");
        return 1;
    }
    char output[160];
    if (!prospero_generated_output_path(output, sizeof(output), "voice", "kokoro-speech", "wav"))
        return 1;
    if (progress)
        progress("Synthesizing speech on the GPU");
    kokoro_log_set(forward_log, nullptr);

    const std::string base(root);
    const std::string model = base + "/" + kModelFile;
    const std::string voice_filename = voice_file(voice_id);
    std::string voice = prospero::storage().data_root + "/voices/kokoro/" + voice_filename;
    std::FILE *voice_check = std::fopen(voice.c_str(), "rb");
    if (!voice_check)
        voice = base + "/" + voice_filename;
    else
        std::fclose(voice_check);
    // espeak-ng reads its dictionaries from the model folder's assets, not from a system path.
    const std::string espeak_data = base + "/assets";
    setenv("KOKORO_ESPEAK_DATA_PATH", espeak_data.c_str(), 1);
    // Keep the Vulkan TTS stages serial on PS5. The harmonic source is CPU work,
    // but running it concurrently with GGML's Vulkan scheduler is not safe on
    // this console's single shared inference device.
    setenv("KOKORO_HAR_OVERLAP", "0", 1);

    // The speech model needs room on the Vulkan heap; say how much there is before asking
    // for it, so a failure here is a number rather than a guess.
    std::size_t free_bytes = 0, total_bytes = 0;
    ggml_backend_vk_get_device_memory(0, &free_bytes, &total_bytes);
    char memory_line[160];
    std::snprintf(memory_line, sizeof(memory_line), "kokoro_memory free=%zu MiB total=%zu MiB\n",
                  free_bytes >> 20, total_bytes >> 20);
    log_line(memory_line);

    const std::uint64_t start = sceKernelGetProcessTime();
    kokoro_context_params params = kokoro_context_default_params();
    params.backend = KOKORO_BACKEND_VULKAN;
    params.n_threads = 4;
    kokoro_context *context = kokoro_init_from_file(model.c_str(), params);
    prospero_runtime::set_model_resident(context != nullptr);
    if (!context)
    {
        std::snprintf(response, response_capacity, "Could not load the speech model: %s",
                      kokoro_last_error());
        return 2;
    }
    if (kokoro_load_voice_pack(context, voice.c_str()) != KOKORO_STATUS_OK)
    {
        std::snprintf(response, response_capacity, "Could not load the voice pack: %s",
                      kokoro_last_error());
        kokoro_free(context);
        prospero_runtime::set_model_resident(false);
        return 3;
    }

    std::vector<std::int16_t> combined_pcm;
    int sample_rate = 0;
    float peak = 0.0f;
    constexpr std::size_t kMaxWavSamples = (0xFFFFFFFFu - 36u) / 2u;

    for (std::size_t chunk_index = 0; chunk_index < chunks.size(); ++chunk_index)
    {
        kokoro_audio audio = {};
        const enum kokoro_status status =
            kokoro_synthesize_audio(context, chunks[chunk_index].c_str(), &audio);
        if (status != KOKORO_STATUS_OK || !audio.samples || audio.n_samples <= 0 ||
            audio.sample_rate <= 0)
        {
            std::snprintf(response, response_capacity, "Speech synthesis failed: %s",
                          kokoro_last_error());
            kokoro_audio_free(&audio);
            kokoro_free(context);
            prospero_runtime::set_model_resident(false);
            return 4;
        }
        if (sample_rate == 0)
            sample_rate = audio.sample_rate;
        else if (audio.sample_rate != sample_rate)
        {
            std::snprintf(response, response_capacity,
                          "Speech synthesis returned inconsistent sample rates (%d vs %d Hz).",
                          sample_rate, audio.sample_rate);
            kokoro_audio_free(&audio);
            kokoro_free(context);
            prospero_runtime::set_model_resident(false);
            return 4;
        }
        const std::size_t count = static_cast<std::size_t>(audio.n_samples);
        if (combined_pcm.size() > kMaxWavSamples - count)
        {
            std::snprintf(response, response_capacity,
                          "Synthesized speech exceeds the maximum WAV file size.");
            kokoro_audio_free(&audio);
            kokoro_free(context);
            prospero_runtime::set_model_resident(false);
            return 4;
        }
        combined_pcm.reserve(combined_pcm.size() + count);
        for (int i = 0; i < audio.n_samples; ++i)
        {
            const float sample = audio.samples[i];
            const float magnitude = sample < 0 ? -sample : sample;
            if (magnitude > peak)
                peak = magnitude;
            combined_pcm.push_back(to_pcm16(sample));
        }
        kokoro_audio_free(&audio);
    }

    const std::uint64_t elapsed = sceKernelGetProcessTime() - start;
    if (elapsed_microseconds)
        *elapsed_microseconds = elapsed;

    char line[256];
    std::snprintf(line, sizeof(line),
                  "kokoro_output samples=%zu rate=%d peak=%.4f chunks=%zu backend=%s elapsed_us=%llu\n",
                  combined_pcm.size(), sample_rate, static_cast<double>(peak), chunks.size(),
                  kokoro_backend_name(context), static_cast<unsigned long long>(elapsed));
    log_line(line);

    const bool written = write_wav_pcm16(output, combined_pcm, sample_rate);
    kokoro_free(context);
    prospero_runtime::set_model_resident(false);
    if (!written)
    {
        std::remove(output);
        std::snprintf(response, response_capacity, "Could not write %s", output);
        return 5;
    }
    std::snprintf(response, response_capacity, "Speech generated locally: %s", output);
    return 0;
}
