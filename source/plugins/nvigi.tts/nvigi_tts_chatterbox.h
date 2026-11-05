// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once

#include "nvigi_ai.h"

namespace nvigi
{
namespace plugin::tts::chatterbox::ggml::cuda
{
    constexpr PluginID kId = {{0xc67eeed6, 0xddc0, 0x4239,{0xb4, 0x62, 0x67, 0xba, 0xa2, 0x93, 0x99, 0x26}}, 0x53a12d}; //{C67EEED6-DDC0-4239-B462-67BAA2939926} [nvigi.plugin.tts.chatterbox-ggml.cuda]
}
namespace plugin::tts::chatterbox::ggml::vulkan
{
    constexpr PluginID kId = {{0x3acd82e6, 0x6357, 0x4e51,{0xa3, 0x69, 0x53, 0xe4, 0xc5, 0xbf, 0x1a, 0x70}}, 0xb281fa}; //{3ACD82E6-6357-4E51-A369-53E4C5BF1A70} [nvigi.plugin.tts.chatterbox-ggml.vulkan]
}
namespace plugin::tts::chatterbox::ggml::d3d12
{
    constexpr PluginID kId = {{0xa1913113, 0x4e27, 0x4d4d,{0xbc, 0xcc, 0x83, 0x1a, 0x5b, 0x74, 0xee, 0x3c}}, 0x1ccd1b}; //{A1913113-4E27-4D4D-BCCC-831A5B74EE3C} [nvigi.plugin.tts.chatterbox-ggml.d3d12]
}

//! Data slot keys for Chatterbox
constexpr const char* kTTSDataSlotPrompt = "text";
constexpr const char* kTTSDataSlotGeneratedAudio = "audio";

//! Sentinel string to signal end of asynchronous evaluation.
//! When using evaluateAsync() to stream multiple text prompts, send this as the
//! final prompt to signal that no more text is coming. The plugin will respond
//! with a callback using kInferenceExecutionStateDone.
constexpr const char* END_PROMPT_ASYNC = "END_PROMPT_ASYNC";

//! Model type enum for Chatterbox TTS models
enum class TTSChatterboxModelType : uint32_t
{
    eTurbo = 0,         //!< Turbo model (faster, no CFG)
    eMultilingual = 1   //!< Multilingual model (23 languages, CFG always on)
};


//! Interface 'TTSChatterboxCreationParameters'
//!
//! {24D28B3E-67D1-4350-9A91-91BFEE30965D}
struct alignas(8) TTSChatterboxCreationParameters
{
    TTSChatterboxCreationParameters() {};
    NVIGI_UID(UID({ 0x24d28b3e, 0x67d1, 0x4350,{0x9a, 0x91, 0x91, 0xbf, 0xee, 0x30, 0x96, 0x5d} }), kStructVersion1)

        //! v1 members go here, please do NOT break the C ABI compatibility:

        //! * do not use virtual functions, volatile, STL (e.g. std::vector) or any other C++ high level functionality
        //! * do not use nested structures, always use pointer members
        //! * do not use internal types in _public_ interfaces (like for example 'nvigi::types::vector' etc.)
        //! * do not change or move any existing members once interface has shipped

        //! Model type selection (affects which model files are loaded)
        //! eTurbo: Turbo model (text_emb, S3Gen, gpt2_backbone) - faster, no CFG
        TTSChatterboxModelType modelType = TTSChatterboxModelType::eTurbo;

        //! v2+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(TTSChatterboxCreationParameters)

//! Interface 'TTSChatterboxRuntimeParameters'
//!
//! {C5EA64F4-6D7F-4ABF-8D02-29D44EE886D5}
struct alignas(8) TTSChatterboxRuntimeParameters
{
    TTSChatterboxRuntimeParameters() {};
    NVIGI_UID(UID({ 0xc5ea64f4, 0x6d7f, 0x4abf,{0x8d, 0x02, 0x29, 0xd4, 0x4e, 0xe8, 0x86, 0xd5} }), kStructVersion2);

    //! v1 members go here, please do NOT break the C ABI compatibility:

    //! * do not use virtual functions, volatile, STL (e.g. std::vector) or any other C++ high level functionality
    //! * do not use nested structures, always use pointer members
    //! * do not use internal types in _public_ interfaces (like for example 'nvigi::types::vector' etc.)
    //! * do not change or move any existing members once interface has shipped

    uint32_t max_new_tokens = 768;
    int gpu_device = 0;                       // GPU device ID to use (default: 0)
    int n_gpu_layers = 99;                    // Number of GPU layers for LLaMA (default: 99)
    float temperature = 0.8f;

    //! Path to speaker embeddings JSON file containing cond_emb, prompt_token, prompt_feat, and embedding data
    const char* speaker_json_path{};

    //! Maximum words per chunk for text chunking (default: 40)
    //! Set to 0 to disable chunking
    int32_t maxWordsPerChunk = 40;

    //! Model type
    TTSChatterboxModelType modelType = TTSChatterboxModelType::eTurbo;

    //! ISO language code for the multilingual model. Only used when modelType == eMultilingual.
    //! Set to nullptr or "" for default (English).
    //! The 23 supported codes are:
    //!   "ar" (Arabic),   "da" (Danish),  "de" (German),     "el" (Greek),
    //!   "en" (English),  "es" (Spanish), "fi" (Finnish),    "fr" (French),
    //!   "he" (Hebrew),   "hi" (Hindi),   "it" (Italian),    "ja" (Japanese),
    //!   "ko" (Korean),   "ms" (Malay),   "nl" (Dutch),      "no" (Norwegian),
    //!   "pl" (Polish),   "pt" (Portuguese), "ru" (Russian), "sv" (Swedish),
    //!   "sw" (Swahili),  "tr" (Turkish), "zh" (Chinese)
    const char* language_id{};
        
    //! v2 members
    //! CFG weight for Classifier-Free Guidance (controls speech pacing).
    //! Lower values (0.3-0.5) produce slower, more natural speech.
    //! Higher values (1.0-3.0) produce faster, more text-aligned speech.
    //! Default 0.5 matches PyTorch reference. Only used when modelType == eMultilingual.
    float cfg_weight = 0.5f;

    //! v3+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(TTSChatterboxRuntimeParameters)

//! Interface 'TTSChatterboxCapabilitiesAndRequirements'
//!
//! {C2D50F0C-B10B-4F0C-A5F7-0E1C5A1D974E}
struct alignas(8) TTSChatterboxCapabilitiesAndRequirements
{
    TTSChatterboxCapabilitiesAndRequirements() {};
    NVIGI_UID(UID({ 0xc2d50f0c, 0xb10b, 0x4f0c,{0xa5, 0xf7, 0x0e, 0x1c, 0x5a, 0x1d, 0x97, 0x4e} }), kStructVersion2)

        //! v1 members go here, please do NOT break the C ABI compatibility:

        //! * do not use virtual functions, volatile, STL (e.g. std::vector) or any other C++ high level functionality
        //! * do not use nested structures, always use pointer members
        //! * do not use internal types in _public_ interfaces (like for example 'nvigi::types::vector' etc.)
        //! * do not change or move any existing members once interface has shipped
        CommonCapabilitiesAndRequirements* common;
        //! "auto" indicates multi-language support with optional auto detection
        const char** supportedLanguages{};
        //! Model types for each supported model (read from nvigi.model.config.json "type" field)
        const TTSChatterboxModelType* modelTypes{};

        //! v2 members:
        //! Number of entries in supportedLanguages array
        uint32_t n_languages{};
        //! Number of entries in modelTypes array
        uint32_t n_modelTypes{};
};

NVIGI_VALIDATE_STRUCT(TTSChatterboxCapabilitiesAndRequirements)

using ITextToSpeech = InferenceInterface;

//! Chatterbox TTS performance metrics.
//!
//! Chained to nvigi::PerformanceEvent via BaseStructure.next, delivered with
//! PerformanceEventKind::eIntervalReport and eventName "tts.evaluate" ONCE PER SYNTHESIS (one prompt).
//! In async mode a session spans many prompts; each one reports separately, so the waiting between
//! prompts is never counted as compute.
//! Receivers locate it with findStruct<TTSChatterboxPerformanceData>(event). See <nvigi_perf.h>.
//!
//! {B5970E7E-FA39-4945-843C-3A0E7395D4B8}
struct alignas(8) TTSChatterboxPerformanceData {
    TTSChatterboxPerformanceData() {};
    NVIGI_UID(UID({ 0xb5970e7e, 0xfa39, 0x4945,{ 0x84, 0x3c, 0x3a, 0x0e, 0x73, 0x95, 0xd4, 0xb8 } }), kStructVersion1)

    float contextStallMs{};       // entry -> first model run. Setup: speaker-embedding load, text chunking.
    float timeToFirstAudioMs{};   // entry -> first audio chunk ready (TTFA). Perceived latency; stamped
                                  // before the callback, so the app's own consumption cost is excluded.
    float inferenceTimeMs{};      // whole synthesis. All compute: the input text is complete at call time,
                                  // and time spent inside your audio callback is excluded.

    uint32_t promptByteSize{};    // input text, UTF-8 bytes.
    uint32_t outputAudioMs{};     // generated audio duration, summed over delivered chunks.
    uint32_t chunkCount{};        // audio chunks delivered. Streaming granularity, set by maxWordsPerChunk.
    uint64_t qpcStartTicks{};     // synthesis-start tick, same clock as PerformanceEvent::qpcTicks.

    // Derived metrics are intentionally omitted (compute at the consumer):
    //   RTF            = inferenceTimeMs / outputAudioMs
    //                    < 1.0 means synthesis outruns playback. THE headroom number. Defined compute
    //                    over audio, the same direction as ASR's, so the two are directly comparable.
    //   per-chunk cost = inferenceTimeMs / chunkCount
    //   streaming gain = inferenceTimeMs - timeToFirstAudioMs
    //                    audio the user can already hear while the rest still generates.
    //                    chunkCount == 1 => gain is 0: nothing is heard until synthesis completes.
    //                    Lower maxWordsPerChunk to cut TTFA, at the cost of chunk-boundary artifacts.

    //! v2+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(TTSChatterboxPerformanceData)

}
