// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once

#include "nvigi_ai.h"

namespace nvigi
{
namespace plugin
{
namespace gpt
{
namespace ggml::cuda{
constexpr PluginID kId  = { {0x54bbefba, 0x535f, 0x4d77,{0x9c, 0x3f, 0x46, 0x38, 0x39, 0x2d, 0x23, 0xac}}, 0x4b9ee9 };  // {54BBEFBA-535F-4D77-9C3F-4638392D23AC} [nvigi.plugin.gpt.ggml.cuda]
}
namespace ggml::cpu{
constexpr PluginID kId   = { {0x1119fd8b, 0xfc4b, 0x425d,{0xa3, 0x72, 0xcc, 0xe7, 0xd5, 0x27, 0x34, 0x10}}, 0xaae2ed };  // {1119FD8B-FC4B-425D-A372-CCE7D5273410} [nvigi.plugin.gpt.ggml.cpu]
}
namespace cloud::rest
{
constexpr PluginID kId = { {0x3553c9f3, 0x686c, 0x4f08,{0x83, 0x8e, 0xf2, 0xe3, 0xb4, 0x01, 0x9a, 0x72}}, 0xa589b7 }; //{3553C9F3-686C-4F08-838E-F2E3B4019A72} [nvigi.plugin.gpt.cloud.rest]
}
namespace ggml::vulkan
{
constexpr PluginID kId = { {0xc36d66a8, 0x067c, 0x48e3,{0x98, 0x99, 0x6d, 0xd2, 0x36, 0x10, 0xca, 0x08}}, 0xdb9f72 }; //{C36D66A8-067C-48E3-9899-6DD23610CA08} [nvigi.plugin.gpt.ggml.vulkan]
}
namespace ggml::d3d12
{
constexpr PluginID kId = { {0xf007256a, 0xe71e, 0x4ffe,{0xb3, 0xa8, 0x30, 0xd7, 0x7e, 0x42, 0x58, 0x14}}, 0xb530c8 }; //{F007256A-E71E-4FFE-B3A8-30D77E425814} [nvigi.plugin.gpt.ggml.d3d12]
}


}
}

constexpr const char* kGPTDataSlotSystem = "system";
constexpr const char* kGPTDataSlotUser = "text"; // matching ASR output when used in a pipeline
constexpr const char* kGPTDataSlotAssistant = "assistant";
constexpr const char* kGPTDataSlotImage = "image"; // Begin VLM Addition -- Added for VLM -- End VLM Addition
constexpr const char* kGPTDataSlotResponse = "text";
constexpr const char* kGPTDataSlotJSON = "json"; // JSON input/output for the cloud.rest implementation

//! NOTE: Not all quantized GGML types are necessarily allowed with the KV cache.
//! 
constexpr int32_t kQuantizedTypeFP32 = 0;
constexpr int32_t kQuantizedTypeFP16 = 1;
constexpr int32_t kQuantizedTypeQ4_0 = 2;
constexpr int32_t kQuantizedTypeQ8_0 = 8;

//! GPT Creation Parameters
//! 
//! NOTE: Chain GPTRuntimeParameters to this structure to provide runtime parameters
//! 
//! {506C5935-67C6-4136-9550-36BBA83C93BC}
struct alignas(8) GPTCreationParameters {
    GPTCreationParameters() {};
    NVIGI_UID(UID({ 0x506c5935, 0x67c6, 0x4136,{ 0x95, 0x50, 0x36, 0xbb, 0xa8, 0x3c, 0x93, 0xbc } }), kStructVersion4);
    int32_t maxNumTokensToPredict = 200;
    int32_t contextSize = 512;
    int32_t seed = -1;
    // v2
    bool flashAttention = false;                // if true, the model will use flash attention
    int32_t batchSize = 2048;                   // batch size for prompt processing (must be >=32 to use BLAS and can NOT be increased at runtime)
    int32_t physicalBatchSize = 512;            // physical batch size for prompt processing (must be >=32 to use BLAS)
    int32_t cacheTypeK = kQuantizedTypeFP16;    // optional, only supported by the GGML backend and maps directly to ggml_type, default fp16
    int32_t cacheTypeV = kQuantizedTypeFP16;    // optional, only supported by the GGML backend and maps directly to ggml_type, default fp16

    // v3 
    size_t numLoras{};          // num loras specified.
    const char** loraNames{};   // names of the loras that should be loaded
    const float* loraScales{};  // optional: the scales that should be applied to the lora, between 0 and 1.  If not present, must set in runtime parameters to activate.

    //! v4+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
    const char* llamaArgsJsonCStr{};  // string in json format for llama args to activate.  Works for LLAMA_EXAMPLE_COMPLETION Llama command line arguments.
};

NVIGI_VALIDATE_STRUCT(GPTCreationParameters)

// {FEB5F4A9-8A02-4864-8757-081F42381160}
struct alignas(8) GPTRuntimeParameters {
    GPTRuntimeParameters() {}; 
    NVIGI_UID(UID({ 0xfeb5f4a9, 0x8a02, 0x4864,{ 0x87, 0x57, 0x8, 0x1f, 0x42, 0x38, 0x11, 0x60 } }), kStructVersion6);
    uint32_t seed = 0xFFFFFFFF;     // RNG seed
    int32_t tokensToPredict = -1;   // new tokens to predict
    int32_t batchSize = 512;        // batch size for prompt processing (must be >=32 to use BLAS)
    int32_t tokensToKeep = 0;       // number of tokens to keep from initial prompt
    int32_t tokensToDraft = 16;     // number of tokens to draft during speculative decoding
    int32_t numChunks = -1;         // max number of chunks to process (-1 = unlimited)
    int32_t numParallel = 1;        // number of parallel sequences to decode
    int32_t numSequences = 1;       // number of sequences to decode
    float temperature = 0.2f;       // <= 0.0 to sample greedily, 0.0 to not output probabilities
    float topP = 0.7f;              // 1.0 = disabled
    bool interactive = true;        // chat mode by default
    const char* reversePrompt{};    // reverse prompt for the interactive mode
    const char* prefix{};           // prefix for the user input
    const char* suffix{};           // suffix for the user input
    //! v2
    float frameTimeMs = 0.0f;           // optional, used to limit the token generation rate, disabled by default
    int32_t targetTokensPerSecond = -1; // optional, used to limit the token generation rate, disabled by default
    //! v3
    bool promptPretemplatized = false;   // if true, will not attempt to apply any sort of prompt templatization from the model.  User is responsible for getting it right.
    //! v4
    size_t numLoras{};              // num loras being updated
    const char** loraNames{};       // names of the loras being updated.  Must match one of the names set during GPTCreationParameters
    const float* loraScales{};      // scale of the loras being updated.  Can use this to dynamically turn on/off loras per evaluate call.
    //! v5
    bool useJinja = true;           // if true use jinja formatting for prompt templates
    const char* chatTemplate{};     // provide custom template to use instead of the internal one (if any). It is recommended to provide custom template when using new models since internal defaults might not work correctly.
    //! v6
    float maxTimeoutSeconds = 60.0f; // max time (in seconds) to wait for async operations to complete (e.g. waiting for previous generation to finish before starting a new one)

    //! New members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(GPTRuntimeParameters)


//! Interface 'GPTSamplerParameters'
//!
//! OPTIONAL - not necessarily supported by all backends!
//! 
//! Use 'getCapsAndRequirements' API to obtain 'CommonCapabilitiesAndRequirements' then check if this structure is chained to it
//! 
//! {FD183AA9-6E50-4021-9B0E-A7AEAB6EEF49}
struct alignas(8) GPTSamplerParameters
{
    GPTSamplerParameters() { };
    NVIGI_UID(UID({ 0xfd183aa9, 0x6e50, 0x4021,{0x9b, 0x0e, 0xa7, 0xae, 0xab, 0x6e, 0xef, 0x49} }), kStructVersion2)

    int32_t numPrev = 64;               // number of previous tokens to remember
    int32_t numProbs = 0;               // if greater than 0, output the probabilities of top n_probs tokens.
    int32_t minKeep = 0;                // 0 = disabled, otherwise samplers should return at least min_keep tokens
    int32_t topK = 40;                  // <= 0 to use vocab size
    float   minP = 0.05f;               // 0.0 = disabled
    float   xtcProbability = 0.00f;     // 0.0 = disabled
    float   xtcThreshold = 0.10f;       // > 0.5 disables XTC
    float   tfsZ = 1.00f;               // DEPRECATED
    float   typP = 1.00f;               // typical_p, 1.0 = disabled
    float   dynatempRange = 0.00f;      // 0.0 = disabled
    float   dynatempExponent = 1.00f;   // controls how entropy maps to temperature in dynamic temperature sampler
    int32_t penaltyLastN = 64;          // last n tokens to penalize (0 = disable penalty, -1 = context size)
    float   penaltyRepeat = 1.00f;      // 1.0 = disabled
    float   penaltyFreq = 0.00f;        // 0.0 = disabled
    float   penaltyPresent = 0.00f;     // 0.0 = disabled
    int32_t mirostat = 0;               // 0 = disabled, 1 = mirostat, 2 = mirostat 2.0
    float   mirostatTAU = 5.00f;        // target entropy
    float   mirostatETA = 0.10f;        // learning rate
    bool    penalizeNewLine = false;    // DEPRECATED
    bool    ignoreEOS = false;

    // v2
    bool persistentKVCache = false;         // if true, the KV cache will NOT be cleared between calls in instruct mode or when new system prompt is provided in chat (interactive) mode
    const char* grammar{};                  // optional BNF-like grammar to constrain sampling
    const char* utf8PathToSessionCache{};   // optional path to a session file to load/save the session state

    //! v3+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(GPTSamplerParameters)

//! GPT session state interface (KV cache save/restore)
//!
//! Implemented by the GGML backend only. Use nvigiGetInterfaceDynamic(plugin_id, &iSessionState, ...)
//! to obtain it. Session must be idle. Per-sequence (llama slot) state only — maps to llama_state_seq_*.
//!
//! {8E7F6D5C-4B3A-2918-0736-455463728190}
struct alignas(8) IGPTSessionState {
    IGPTSessionState() {};
    NVIGI_UID(UID({ 0x8e7f6d5c, 0x4b3a, 0x2918,{ 0x07, 0x36, 0x45, 0x54, 0x63, 0x72, 0x81, 0x90 } }), kStructVersion1)

    //! Required buffer size in bytes for seq_get_data. Returns 0 if session not idle or error.
    size_t(*seq_get_data_size)(const InferenceInstance* instance) {};
    //! Serialize this session's slot state into buffer. out_n_past must be passed to seq_set_data.
    size_t(*seq_get_data)(const InferenceInstance* instance, unsigned char* buffer, size_t buffer_size, int* out_n_past) {};
    //! Restore this session's slot state from buffer. n_past must be the value returned from seq_get_data.
    bool (*seq_set_data)(const InferenceInstance* instance, const unsigned char* buffer, size_t buffer_size, int n_past) {};

    //! v3+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(IGPTSessionState)


//! GPT reranker interface (LlamaCPP reranking models)
//!
//! Implemented by the GGML backend only. Use nvigiGetInterfaceDynamic(plugin_id, &iReranker, ...)
//! to obtain it. Stateless — does not use the session's KV cache. The loaded model's config
//! (nvigi.model.config.json) must set "reranker": true to enable reranking mode on the llama.cpp
//! server (pooling_type == LLAMA_POOLING_TYPE_RANK); otherwise calls return 0. Maps to
//! llama_server_rerank — given a query and one or more documents, returns a relevance score per
//! document (higher = more relevant).
//!
//! {2F3E4D5C-6B7A-8918-1736-465463728190}
struct alignas(8) IGPTReranker {
    IGPTReranker() {};
    NVIGI_UID(UID({ 0x2f3e4d5c, 0x6b7a, 0x8918,{ 0x17, 0x36, 0x46, 0x54, 0x63, 0x72, 0x81, 0x90 } }), kStructVersion1)

    //! Compute relevance scores for documents against a query. Higher score = more relevant.
    //! @param instance    Inference instance for this session.
    //! @param query       Null-terminated query string.
    //! @param docs        Array of n_docs null-terminated document strings.
    //! @param n_docs      Number of documents in docs[].
    //! @param top_n       If > 0, only the top_n highest-scoring documents are scored; remaining
    //!                    out_scores[] entries are filled with -infinity. 0 means score every doc.
    //! @param out_scores  Caller-allocated buffer of at least n_docs floats; receives one score per
    //!                    document at its original index. Entries not in the top_n result set
    //!                    (when top_n > 0 and < n_docs) are set to -infinity.
    //! @return Number of scores written (== n_docs when top_n == 0, == min(top_n, n_docs) otherwise),
    //!         or 0 on error.
    size_t (*rerank)(const InferenceInstance* instance,
                     const char* query,
                     const char* const* docs,
                     size_t n_docs,
                     size_t top_n,
                     float* out_scores) {};

    //! Returns true if the loaded model was started in reranking mode ("reranker": true in
    //! nvigi.model.config.json). Use this to distinguish a reranker instance from a regular
    //! GPT instance before calling rerank().
    bool (*is_reranker_model)(const InferenceInstance* instance) {};

    //! v2+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(IGPTReranker)



//! General Purpose Transformer (GPT) interface
//! 
using IGeneralPurposeTransformer = InferenceInterface;

//! GPT performance metrics.
//!
//! Chained to a nvigi::PerformanceEvent via BaseStructure.next and delivered to
//! IPerformanceTelemetry callbacks with PerformanceEventKind::eIntervalReport once per
//! model run. PerformanceEvent::eventName identifies the run: "gpt.evaluate" for a generate
//! call, or "gpt.evaluate.prompt" for an implicit prompt-only submission that caches the prompt
//! without generating. For the latter, llama.cpp may forward-pass some prompt tokens immediately
//! and defer the rest to the next call, so prefillTimeMs covers only the synchronous work and
//! outputTokens / timeToFirstTokenMs are 0.
//! Receivers locate it with findStruct<GPTPerformanceData>(event). See <nvigi_perf.h> for the
//! event / interface definitions.
//!
//! {6D3E5A7B-2C1F-4983-B045-8E6F9A1D2C73}
struct alignas(8) GPTPerformanceData {
    GPTPerformanceData() {};
    NVIGI_UID(UID({ 0x6d3e5a7b, 0x2c1f, 0x4983,{ 0xb0, 0x45, 0x8e, 0x6f, 0x9a, 0x1d, 0x2c, 0x73 } }), kStructVersion1)

    float contextStallMs{};         // setup/header overhead before the model runs: from evaluate() entry to the start of prefill
    float prefillTimeMs{};          // prefill phase: forward pass over the prompt tokens added this call
    float timeToFirstTokenMs{};     // TTFT = contextStallMs + prefillTimeMs + first-decode latency. Only measured for
                                    // streaming (async) calls; 0 for blocking/sync calls and for prefill-only events.
    float decodeTimeMs{};           // decode phase: wall-clock generating the output tokens (throughput = outputTokens / decodeTimeMs)
    float totalTimeMs{};            // end-to-end time (entry to generation complete) = contextStallMs + prefillTimeMs + decodeTimeMs + overhead(e.g. async dispatch)
    uint32_t promptByteSize{};      // length THIS turn's new message text only. Excludes the chat-template / special tokens the server applies during tokenization
    uint32_t inputTokens{};         // total prompt tokens the model conditions on this turn = reused KV-cache prefix + tokens prefilled this call
    uint32_t cachedTokens{};        // subset of inputTokens already resident in the session KV cache
    uint32_t outputTokens{};        // tokens produced by the model
    uint32_t tokensToPredict{};     // configured max tokens for this call (n_predict)
    uint64_t qpcStartTicks{};       // inference-start tick on the same clock as PerformanceEvent::qpcTicks
                                    //
                                    // Derived metrics are intentionally omitted (compute at the consumer):
                                    //   cache-reuse ratio = cachedTokens / inputTokens
                                    //   tokensPerSecond   = outputTokens / (decodeTimeMs / 1000)

    //! v2+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(GPTPerformanceData)

}