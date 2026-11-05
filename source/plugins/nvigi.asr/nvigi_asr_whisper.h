// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once
#include "nvigi_ai.h"

namespace nvigi
{
namespace plugin::asr::ggml::cuda
{
constexpr PluginID kId = {{0x731fdb34, 0x8c5b, 0x4bd5,{0xb6, 0xd0, 0x09, 0xad, 0xdf, 0x89, 0x8b, 0x2b}}, 0x4429e2}; // {731FDB34-8C5B-4BD5-B6D0-09ADDF898B2B} [nvigi.plugin.asr.ggml.cuda]
}
namespace plugin::asr::ggml::cpu
{
constexpr PluginID kId = {{0x2654567f, 0x2cf4, 0x4e4e,{0x95, 0x45, 0x5d, 0xa8, 0x39, 0x69, 0x5c, 0x43}}, 0x87c5d4};  // {2654567F-2CF4-4E4E-9545-5DA839695C43} [nvigi.plugin.asr.ggml.cpu]
}
namespace plugin::asr::ggml::vulkan
{
constexpr PluginID kId = { {0xe604e2bb, 0xe08d, 0x4573,{0x9d, 0xdd, 0x81, 0xe1, 0xb0, 0x10, 0x66, 0x61}}, 0x70731d }; //{E604E2BB-E08D-4573-9DDD-81E1B0106661} [nvigi.plugin.asr.ggml.vulkan]
}
namespace plugin::asr::ggml::d3d12
{
constexpr PluginID kId = { {0x65dbd120, 0x3a70, 0x45c9,{0x80, 0x8b, 0x80, 0x99, 0xa2, 0x46, 0xba, 0x0d}}, 0xe4faf }; //{65DBD120-3A70-45C9-808B-8099A246BA0D} [nvigi.plugin.asr.ggml.d3d12]
}



//! Data slot keys
constexpr const char* kASRWhisperDataSlotAudio = "audio";
constexpr const char* kASRWhisperDataSlotTranscribedText = "text";

//! Available sampling strategies
enum class ASRWhisperSamplingStrategy : uint32_t
{
    eGreedy,      // similar to OpenAI's GreedyDecoder
    eBeamSearch, // similar to OpenAI's BeamSearchDecoder
};

// {08DB14D4-A87F-4BBB-B3FF-5C848259EDFD}
struct alignas(8) ASRWhisperCreationParameters {
    ASRWhisperCreationParameters() {}; 
    NVIGI_UID(UID({ 0x8db14d4, 0xa87f, 0x4bbb,{ 0xb3, 0xff, 0x5c, 0x84, 0x82, 0x59, 0xed, 0xfd } }), kStructVersion3);
    //! Defaults to "en" if not specified
    const char* language{};

    //! v2
    bool flashAtt{}; // Use flash attenuation
    //! v3
    bool translate{}; // if true, translates to english
    bool detectLanguage{}; // if true, auto-detects the spoken language
    int32_t lengthMs = 60000; // length of audio segments, in milliseconds
    int32_t keepMs = 200; // amount of previous audio to keep as context for streaming mode, in milliseconds
    int32_t stepMs = 2000; // step size for streaming mode, in milliseconds

    //! v4+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(ASRWhisperCreationParameters)

// {53068401-DD81-41B8-9896-FE9DD613F852}
struct alignas(8) ASRWhisperRuntimeParameters {
    ASRWhisperRuntimeParameters() {}; 
    NVIGI_UID(UID({ 0x53068401, 0xdd81, 0x41b8,{ 0x98, 0x96, 0xfe, 0x9d, 0xd6, 0x13, 0xf8, 0x52 } }), kStructVersion2);
    ASRWhisperSamplingStrategy sampling = ASRWhisperSamplingStrategy::eGreedy;
    int32_t bestOf = 1; // for greedy sampling, number of candidates to consider, 1 = disabled
    int32_t beamSize = -1; // for beam search, number of beams, -1 = disabled
    //! v2
    const char* prompt{}; // optional prompt to guide the transcription
    bool noContext = true; // if true, do not use previous context to influence the transcription
    bool suppressBlank = true; // if true, suppresses the blank token in the output
    bool suppressNonSpeechTokens = false; // if true, suppresses all non-speech tokens in the output
    float temperature = 0.0f; // temperature for sampling, 0.0 = greedy, higher values = more random
    float entropyThold = 2.4f; // threshold for entropy-based suppression, 0.0 = disabled
    float logprobThold = -1.0f; // threshold for log-probability-based suppression, 0.0 = disabled
    float noSpeechThold = 0.6f; // threshold for no-speech detection, 0.0 = disabled

    //! v3+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(ASRWhisperRuntimeParameters)

// {C8A416E6-F387-4E88-A333-A755054A2F3B}
struct alignas(8) ASRWhisperCapabilitiesAndRequirements {
    ASRWhisperCapabilitiesAndRequirements() {}; 
    NVIGI_UID(UID({ 0xc8a416e6, 0xf387, 0x4e88,{ 0xa3, 0x33, 0xa7, 0x55, 0x5, 0x4a, 0x2f, 0x3b } }), kStructVersion1);
    CommonCapabilitiesAndRequirements* common;
    //! "auto" indicates multi-language support with optional auto detection
    const char** supportedLanguages{};
    
    //! v2+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(ASRWhisperCapabilitiesAndRequirements)

using IAutoSpeechRecognition = InferenceInterface;

//! ASR (Whisper) performance metrics.
//!
//! Chained to nvigi::PerformanceEvent via BaseStructure.next, delivered with
//! PerformanceEventKind::eIntervalReport and eventName "asr.evaluate" ONCE PER STREAM (one complete
//! utterance). Whisper streaming runs many sliding-window inferences per stream; fields are totals.
//! Receivers locate it with findStruct<ASRWhisperPerformanceData>(event). See <nvigi_perf.h>.
//!
//! {08694A09-7B04-46AE-B63C-9D53285E2685}
struct alignas(8) ASRWhisperPerformanceData {
    ASRWhisperPerformanceData() {};
    NVIGI_UID(UID({ 0x08694a09, 0x7b04, 0x46ae,{ 0xb6, 0x3c, 0x9d, 0x53, 0x28, 0x5e, 0x26, 0x85 } }), kStructVersion1)

    float contextStallMs{};       // stream start -> first inference. Startup overhead: audio buffering + worker spin-up.
    float timeToFirstTextMs{};    // stream start -> first non-empty segment delivered. Counts no-speech
                                  // markers ([BLANK_AUDIO]) the app may strip, so it is a delivery time
                                  // rather than a "user saw words" time. 0 if no segment was produced.
    float inferenceTimeMs{};      // total compute: summed whisper_full time over every window. Excludes idle waiting.
    float wallClockMs{};          // stream span. NOT compute - for live mic this is mostly the user talking.

    uint32_t inputAudioMs{};      // speech duration. New audio only: excludes sliding overlap and silence padding.
    uint32_t outputTextByteSize{};// UTF-8 bytes of final transcript (finalized segments only, not interim partials).
    uint32_t outputTokens{};      // tokens across finalized segments. With inputAudioMs gives speech density.
    uint32_t windowCount{};       // whisper_full calls. Denominator for per-inference cost; also catches starvation.
    uint64_t qpcStartTicks{};     // stream-start tick, same clock as PerformanceEvent::qpcTicks.

    // Derived metrics are intentionally omitted (compute at the consumer):
    //   compute RTF        = inferenceTimeMs / inputAudioMs
    //                        < 1.0 means the backend keeps up with real-time speech. THE headroom number.
    //   per-window cost    = inferenceTimeMs / windowCount
    //                        cost of one sliding-window inference. Total scales with windowCount, i.e. with
    //                        1/stepMs, so raising stepMs is the direct lever on total compute.
    //   idle fraction      = 1 - inferenceTimeMs / wallClockMs
    //                        share of the stream the worker sat waiting for audio. Near 0 = saturated.
    //   audio starvation   = windowCount vs wallClockMs / stepMs (your configured stepMs)
    //                        well under expected -> the app was not feeding audio fast enough.

    //! v2+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(ASRWhisperPerformanceData)

}