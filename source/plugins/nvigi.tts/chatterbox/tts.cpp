// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//


#include "_artifacts/gitVersion.h"
#include "source/core/nvigi.api/nvigi.h"
#include "nvigi_stl_helpers.h"

#include "source/plugins/nvigi.tts/nvigi_tts_chatterbox.h"
#include "../../../../nvigi_core/source/core/nvigi.system/system.h"
#include "source/core/nvigi.exception/exception.h"
#include "source/core/nvigi.extra/extra.h"
#include "source/core/nvigi.log/log.h"
#include "source/core/nvigi.plugin/plugin.h"
#include "source/utils/nvigi.ai/ai.h"
#include "source/plugins/nvigi.tts/chatterbox/versions.h"
#include "source/utils/nvigi.ai/ai_data_helpers.h"
#include "source/shared/nvigi_perf.h"
#include "source/shared/perf_telemetry_host.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <queue>
#include <cctype>
#include <cstring>
#include <regex>
#include <sstream>
#include <nvigi_result.h>
#include <nvigi_struct.h>
#include <string>
#include "chatterbox.h"
#include "chatterbox_helper.h"
// Backend-specific includes
#if GGML_USE_CUDA
#include "source/shared/nvigi_cuda_driver.h"
#include "source/core/nvigi.api/nvigi_cuda.h"
#include "source/utils/nvigi.hwi/cuda/runtime_context_scope.h"
#include "source/utils/nvigi.hwi/cuda/push_poppable_cuda_context.h"
#include <cuda.h>
#include <cuda_runtime.h>

// Forward declaration of ggml_backend_cuda_reg, used to pre-init the CUDA
// device-info singleton on the outer (empty) driver-context stack before we
// push the CIG context. This matches the pattern used by every other
// ggml-backed NVIGI plugin in the SDK (gpt, embed, stt).
struct ggml_backend_reg;
typedef struct ggml_backend_reg* ggml_backend_reg_t;
extern "C" ggml_backend_reg_t ggml_backend_cuda_reg(void);
#elif defined(GGML_USE_VULKAN)
#include "source/core/nvigi.api/nvigi_vulkan.h"
#include "external/vulkanSDK/include/vulkan/vulkan.h"
#include "source/shared/nvigi_vulkan_scheduling.h"
// Extern declaration for ggml_set_vk_params - function is compiled in chatterbox_cpp/ggml-vulkan.cpp
// but not declared in the public header. This allows us to inject Vulkan context for CIG support.
extern void ggml_set_vk_params(VkPhysicalDevice physicalDevice, VkDevice device, VkQueue cmd_queue_direct, VkQueue cmd_queue_compute, VkQueue cmd_queue_copy,
                               nvigi::PFun_allocateMemoryCallback* allocateMemory, nvigi::PFun_freeMemoryCallback* freeMemory,
                               void* userContextAlloc, void* userContextFree);
#elif defined(GGML_USE_D3D12)
#include "source/core/nvigi.api/nvigi_d3d12.h"
#include "external/agility-sdk/build/native/include/d3d12.h"
#include "source/plugins/nvigi.hwi/d3d12/nvigi_hwi_d3d12.h"
#include "source/utils/nvigi.d3d12/d3d12_helpers.h"

namespace nvigi {
    // Function pointer type for D3D12 command list actions (matching GGML interface)
    using PFun_commandListAction = void(ID3D12CommandList* pCommandList, int action);
}

// A 64x increase over the old 256 KiB allocation is required to avoid the
// D3D12 silence glitch. Keep every context initialization tied to one value.
constexpr uint32_t kD3D12ConstantBufferSize = 16u * 1024u * 1024u;
static_assert(kD3D12ConstantBufferSize == 16u * 1024u * 1024u);

// D3D12 context struct for GGML backend (must match llamacpp's definition)

struct ggml_d3d12_ctx
{
    ID3D12Device* device = nullptr;
    ID3D12CommandQueue* cmd_queue_direct = nullptr;
    ID3D12CommandQueue* cmd_queue_compute = nullptr;
    ID3D12CommandQueue* cmd_queue_copy = nullptr;
    nvigi::PFun_createCommittedResource* createCommittedResource = nullptr;
    nvigi::PFun_destroyResource* destroyResource = nullptr;
    nvigi::PFun_commandListAction* commandListAction = nullptr;
    void* userContextCreate = nullptr;
    void* userContextDestroy = nullptr;
    bool allowReBAR = true;
    uint64_t bufferPadBytes = 0;
    uint32_t maxDescriptorSets = 32 * 1024;
    uint32_t constantBufferSize = kD3D12ConstantBufferSize;
    uint32_t coreCount = 0;
    uint32_t architecture = 0;
    bool allowAutoTuning = false;
};

// Extern declaration for ggml_d3d12_set_params - function to inject D3D12 context into GGML
extern void ggml_d3d12_set_params(const ggml_d3d12_ctx& ctx);
#endif


using json = nlohmann::json;

constexpr nvigi::StreamSignal kStreamTypeNone = nvigi::StreamSignal::eStreamSignalStart;
constexpr float kMaxAudioBufferSizeMs = 5 * 60 * 1000;
constexpr int kAvailableAudioBufferSize = 0;

// Constants for text chunking (from Python implementation)
constexpr float kTrimStartMs = 20.0f;  // Trim first 20ms from subsequent chunks
constexpr float kFadeInMs = 10.0f;     // 10ms fade-in duration
constexpr int kSampleRate = 24000;

// ============================================================================
// Audio Processing Functions
// ============================================================================

// Apply fade-in to audio to reduce artifacts at the beginning
// Trims first 20ms (silences them) and applies a 10ms cosine fade-in after
// This matches the logic in s3T2W_main.cpp and cli.cpp
static void applyFadeIn(float* audioData, size_t audioSize)
{
    if (!audioData || audioSize == 0) return;

    // Trim 20ms (480 samples at 24kHz) and fade-in 10ms (240 samples)
    const size_t nTrim = kSampleRate / 50;        // 480 samples = 20ms
    const size_t fadeLength = kSampleRate / 100;  // 240 samples = 10ms fade-in
    const size_t totalAffected = nTrim + fadeLength;

    if (audioSize < totalAffected) return;

    for (size_t i = 0; i < totalAffected && i < audioSize; i++)
    {
        float fadeFactor = 0.0f;
        if (i >= nTrim)
        {
            // Smooth cosine fade-in after the trimmed portion
            float t = static_cast<float>(i - nTrim) / static_cast<float>(fadeLength);
            fadeFactor = (std::cos(3.14159265358979f * (1.0f - t)) + 1.0f) / 2.0f;
        }
        audioData[i] *= fadeFactor;
    }
}

// Apply a simple fade-in for chunk stitching (no initial silence, just smooth ramp)
// Used for chunks after the first when concatenating
static void applySimpleFadeIn(float* audioData, size_t audioSize, size_t fadeSamples)
{
    if (!audioData || audioSize == 0 || fadeSamples == 0) return;

    size_t actualFade = (fadeSamples < audioSize) ? fadeSamples : audioSize;

    for (size_t i = 0; i < actualFade; i++)
    {
        // Cosine fade: starts at 0, ends at 1
        float t = static_cast<float>(i) / static_cast<float>(actualFade);
        float fadeFactor = (1.0f - std::cos(t * 3.14159265358979f)) / 2.0f;
        audioData[i] *= fadeFactor;
    }
}

// ============================================================================
// Text Chunking Functions
// ============================================================================

// Normalize text for chunking - handle Unicode punctuation
static std::string normalizeTextForChunking(const std::string& text)
{
    if (text.empty())
    {
        return text;
    }

    std::string result = text;

    struct Replacement
    {
        std::string from;
        std::string to;
    };

    std::vector<Replacement> replacements = {
        // Ellipsis -> comma (natural pause point)
        {"...", ", "},
        {"\xE2\x80\xA6", ", "}, // … (HORIZONTAL ELLIPSIS) U+2026

        // Dashes
        {"\xE2\x80\x94", " - "}, // — (EM DASH) U+2014 -> space-dash-space for splitting
        {"\xE2\x80\x93", " - "}, // – (EN DASH) U+2013 -> space-dash-space for splitting

        // Quotes - normalize to ASCII
        {"\xE2\x80\x9C", "\""}, // " (LEFT DOUBLE QUOTATION MARK) U+201C
        {"\xE2\x80\x9D", "\""}, // " (RIGHT DOUBLE QUOTATION MARK) U+201D
        {"\xE2\x80\x98", "'"},  // ' (LEFT SINGLE QUOTATION MARK) U+2018
        {"\xE2\x80\x99", "'"},  // ' (RIGHT SINGLE QUOTATION MARK) U+2019

        // CJK punctuation -> ASCII equivalents
        {"\xE3\x80\x82", "."},  // 。 (CJK FULL STOP) U+3002
        {"\xEF\xBC\x8C", ","},  // ， (FULLWIDTH COMMA) U+FF0C
        {"\xEF\xBC\x81", "!"},  // ！ (FULLWIDTH EXCLAMATION MARK) U+FF01
        {"\xEF\xBC\x9F", "?"},  // ？ (FULLWIDTH QUESTION MARK) U+FF1F
        {"\xEF\xBC\x9B", ","},  // ； (FULLWIDTH SEMICOLON) U+FF1B
        {"\xEF\xBC\x9A", ","},  // ： (FULLWIDTH COLON) U+FF1A
        {"\xE3\x80\x81", ","},  // 、 (IDEOGRAPHIC COMMA) U+3001

        // Hindi/Devanagari punctuation
        {"\xE0\xA5\xA4", "."},  // । (DEVANAGARI DANDA) U+0964
        {"\xE0\xA5\xA5", "."},  // ॥ (DEVANAGARI DOUBLE DANDA) U+0965

        // Arabic punctuation
        {"\xD8\x9F", "?"},     // ؟ (ARABIC QUESTION MARK) U+061F
        {"\xD8\x9B", ","},     // ؛ (ARABIC SEMICOLON) U+061B
        {"\xD9\xAC", ","},     // ، (ARABIC COMMA) U+060C

        // Fix spacing around punctuation
        {" ,", ","},
        {"  ", " "}, // Double space -> single space
    };

    for (const auto& repl : replacements)
    {
        size_t pos = 0;
        while ((pos = result.find(repl.from, pos)) != std::string::npos)
        {
            result.replace(pos, repl.from.length(), repl.to);
            pos += repl.to.length();
        }
    }

    // Multiple pass for double spaces
    size_t pos;
    while ((pos = result.find("  ")) != std::string::npos)
    {
        result.replace(pos, 2, " ");
    }

    // Trim leading/trailing whitespace
    if (size_t start = result.find_first_not_of(" \t\n\r"); start != std::string::npos)
    {
        size_t end = result.find_last_not_of(" \t\n\r");
        result = result.substr(start, end - start + 1);
    }
    else
    {
        result = "";
    }

    return result;
}

// Count words in a string
static int countWords(const std::string& text)
{
    int count = 0;
    bool in_word = false;
    for (char c : text)
    {
        if (std::isspace(static_cast<unsigned char>(c)))
        {
            in_word = false;
        }
        else if (!in_word)
        {
            in_word = true;
            count++;
        }
    }
    return count;
}

// Split text into sentences using regex pattern
static std::vector<std::string> splitSentences(const std::string& text, int splitIfLongerThan)
{
    std::vector<std::string> sentences;

    // Check if we should skip splitting
    if (splitIfLongerThan > 0)
    {
        int wordCount = countWords(text);
        if (wordCount <= splitIfLongerThan)
        {
            sentences.push_back(text);
            return sentences;
        }
    }

    // Pattern: captures content ending in punctuation + optional spaces
    std::regex sentenceEndPattern(R"(([^.!?]+[.!?])(\s*))");

    auto searchStart = text.cbegin();
    std::smatch match;
    size_t lastEnd = 0;

    while (std::regex_search(searchStart, text.cend(), match, sentenceEndPattern))
    {
        std::string sentence = match[1].str() + match[2].str();
        sentences.push_back(sentence);

        lastEnd = (searchStart - text.cbegin()) + match.position() + match.length();
        searchStart = match.suffix().first;
    }

    // Handle remaining text
    if (lastEnd < text.size())
    {
        std::string remaining = text.substr(lastEnd);
        size_t start = remaining.find_first_not_of(" \t\n\r");
        if (start != std::string::npos)
        {
            sentences.push_back(remaining.substr(start));
        }
    }

    if (sentences.empty())
    {
        sentences.push_back(text);
    }

    return sentences;
}

// Trim leading whitespace from a string
static std::string trimLeadingWhitespace(const std::string& text)
{
    size_t start = text.find_first_not_of(" \t\n\r");
    return (start != std::string::npos) ? text.substr(start) : text;
}

// Extract the first N words from a sentence as text
static std::string getFirstNWordsText(const std::string& sentence, int maxWords)
{
    std::string chunkText;
    int count = 0;
    
    for (size_t i = 0; i < sentence.size() && count < maxWords; i++)
    {
        chunkText += sentence[i];
        
        bool isCurrentSpace = std::isspace(static_cast<unsigned char>(sentence[i]));
        bool isNextSpace = (i + 1 < sentence.size()) && 
                           std::isspace(static_cast<unsigned char>(sentence[i + 1]));
        bool isAtEnd = (i + 1 >= sentence.size());
        
        if (isCurrentSpace)
        {
            // Consume consecutive whitespace
            while (i + 1 < sentence.size() && std::isspace(static_cast<unsigned char>(sentence[i + 1])))
            {
                chunkText += sentence[++i];
            }
        }
        else if (isAtEnd || isNextSpace)
        {
            count++;  // Word boundary reached
        }
    }
    return chunkText;
}

// Find the last punctuation split point (semicolon, colon, comma, or dash)
// Returns {position, length} or {npos, 0} if not found
static std::pair<size_t, size_t> findLastSplitPoint(const std::string& text)
{
    static const std::regex splitPointPattern(R"([:;,]| - )");
    
    size_t lastPos = std::string::npos;
    size_t lastLen = 0;
    
    for (std::sregex_iterator it(text.begin(), text.end(), splitPointPattern), end; it != end; ++it)
    {
        lastPos = it->position();
        lastLen = it->length();
    }
    return {lastPos, lastLen};
}

// Find position to hard-split at word boundary
static size_t findHardSplitPosition(const std::string& sentence, int maxWords)
{
    int wordCount = 0;
    bool inWord = false;
    
    for (size_t i = 0; i < sentence.size(); i++)
    {
        bool isSpace = std::isspace(static_cast<unsigned char>(sentence[i]));
        
        if (!isSpace)
        {
            inWord = true;
            continue;
        }
        
        if (inWord)
        {
            inWord = false;
            if (++wordCount >= maxWords)
                return i;
        }
    }
    return 0;
}

// Forward declaration for mutual recursion
static std::vector<std::string> splitRunOnSentence(const std::string& sentence, int maxWords);

// Split sentence at position and recursively process remainder
static void splitAtPositionAndRecurse(std::vector<std::string>& result, 
                                      const std::string& sentence, 
                                      size_t splitPos, 
                                      int maxWords)
{
    std::string part1 = sentence.substr(0, splitPos);
    std::string part2 = trimLeadingWhitespace(sentence.substr(splitPos));
    
    result.push_back(part1);
    
    if (!part2.empty())
    {
        std::vector<std::string> subParts = splitRunOnSentence(part2, maxWords);
        result.insert(result.end(), subParts.begin(), subParts.end());
    }
}

// Split a single long sentence into smaller chunks based on natural pause points
static std::vector<std::string> splitRunOnSentence(const std::string& sentence, int maxWords)
{
    std::vector<std::string> result;

    // Base case: If sentence is short enough, return it as a single item
    if (countWords(sentence) <= maxWords)
    {
        result.push_back(sentence);
        return result;
    }

    // Get text up to maxWords for finding split points
    std::string chunkText = getFirstNWordsText(sentence, maxWords);
    
    // Try to find a natural split point (punctuation)
    auto [splitPos, splitLen] = findLastSplitPoint(chunkText);
    
    if (splitPos != std::string::npos)
    {
        splitAtPositionAndRecurse(result, sentence, splitPos + splitLen, maxWords);
        return result;
    }

    // Fallback: Hard-split at the word limit
    size_t hardSplitPos = findHardSplitPosition(sentence, maxWords);
    
    if (hardSplitPos > 0)
    {
        splitAtPositionAndRecurse(result, sentence, hardSplitPos, maxWords);
    }
    else
    {
        result.push_back(sentence);
    }

    return result;
}

// Trim leading and trailing whitespace in place.
static void trimChunkInPlace(std::string& s)
{
    auto notSpace = [](unsigned char c) { return !std::isspace(c); };
    auto start = std::find_if(s.begin(), s.end(), notSpace);
    auto end = std::find_if(s.rbegin(), s.rend(), notSpace).base();
    if (start < end)
        s = std::string(start, end);
    else
        s.clear();
}

// Returns true if the chunk has no speakable content (empty, or only whitespace and/or punctuation).
// Such chunks produce gibberish when sent to TTS, so they are filtered out (txtsplit post-filter).
static bool isChunkOnlyPunctuationOrWhitespace(const std::string& chunk)
{
    if (chunk.empty()) return true;
    static const char* punctAndSpace = " \t\n\r.,?!#$\"'();:[]{}*-/\\@^`|~+=<>%&_";
    for (unsigned char c : chunk)
    {
        if (c == '\0') break;
        if (std::isalnum(c)) return false;   // letter or digit
        if (c >= 0x80) return false;         // UTF-8, treat as content
        if (!std::strchr(punctAndSpace, static_cast<char>(c)))
            return false;
    }
    return true;
}

// Process text and split into chunks suitable for TTS
// maxWordsPerChunk: Maximum words per chunk (0 or negative to disable chunking)
static std::vector<std::string> chunkTextForTTS(const std::string& text, int maxWordsPerChunk)
{
    std::vector<std::string> result;

    // If chunking is disabled, return the text as a single chunk
    if (maxWordsPerChunk <= 0)
    {
        result.push_back(text);
        return result;
    }

    // 0. Normalize text first
    std::string normalizedText = normalizeTextForChunking(text);

    // 1. Split into sentences
    std::vector<std::string> sentences = splitSentences(normalizedText, maxWordsPerChunk);

    // 2. Run-on detection and correction
    for (const auto& sent : sentences)
    {
        int wc = countWords(sent);
        if (wc > maxWordsPerChunk)
        {
            std::vector<std::string> subChunks = splitRunOnSentence(sent, maxWordsPerChunk);
            result.insert(result.end(), subChunks.begin(), subChunks.end());
        }
        else
        {
            result.push_back(sent);
        }
    }

    return result;
}

namespace nvigi
{

namespace chatterbox
{

// Thread-safe prompt queue for async streaming mode.
// Allows the host to queue multiple text prompts via evaluateAsync() while
// the background thread processes them sequentially.
class PromptsBuffer
{
public:
    PromptsBuffer() {}

    void clear()
    {
        std::scoped_lock lock(mtx_);
        while (!buffer_.empty())
            buffer_.pop();
    }

    void write(std::string prompt)
    {
        {
            std::scoped_lock lock(mtx_);
            buffer_.push(std::move(prompt));
        }
        cv_.notify_one();
    }

    bool wait_and_pop(std::string& out,
                      const std::atomic<bool>& running,
                      const std::atomic<bool>& cancelled)
    {
        std::unique_lock lock(mtx_);
        cv_.wait(lock, [&]()
        {
            return !buffer_.empty() || !running.load() || cancelled.load();
        });

        if (!running.load() || cancelled.load() || buffer_.empty())
            return false;

        out = std::move(buffer_.front());
        buffer_.pop();
        return true;
    }

    void notify_all()
    {
        cv_.notify_all();
    }

private:
    std::queue<std::string> buffer_;
    std::mutex mtx_;
    std::condition_variable cv_;
};

// Sync context for async job management
struct InferenceContextSync
{
    std::future<nvigi::Result> job;
    std::mutex mtx;
    std::condition_variable stopCv;
    std::atomic<bool> running = false;
    std::thread::id workerThreadId{};
    nvigi::InferenceExecutionContext* execCtx = nullptr;
    bool acceptingPrompts = false;
    bool stopping = false;
};

struct InferenceContext
{
#if GGML_USE_CUDA
    explicit InferenceContext(const nvigi::NVIGIParameter* params) : cudaContext(params) {}
    PushPoppableCudaContext cudaContext;
    std::vector<cudaStream_t> cudaStreams{};  // Fetched from chatterbox pipeline, not owned
#elif defined(GGML_USE_VULKAN)
    explicit InferenceContext(const nvigi::NVIGIParameter* params) {
        // Store Vulkan params for re-applying during inference
        auto vk = findStruct<VulkanParameters>(params);
        if (vk && vk->device) {
            vkParams = std::make_unique<VulkanParameters>(*vk);
        }
    }
    std::unique_ptr<VulkanParameters> vkParams;
#elif defined(GGML_USE_D3D12)
    explicit InferenceContext(const nvigi::NVIGIParameter* params) {
        // Store D3D12 params for re-applying during inference (especially after pipeline reinitialization)
        auto d3d = findStruct<D3D12Parameters>(params);
        if (d3d && d3d->device) {
            device = d3d->device;
            // Store a copy of D3D12 parameters for re-applying context after pipeline reinitialization
            d3d12Params = std::make_unique<D3D12Parameters>(*d3d);
        }
    }
    ID3D12Device* device{};  // Used for setting scheduling priority
    std::unique_ptr<D3D12Parameters> d3d12Params;  // Stored for re-applying D3D12 context
    uint32_t d3d12CoreCount{};
    uint32_t d3d12Architecture{};
    bool d3d12AllowAutoTuning{};
#else
    explicit InferenceContext(const nvigi::NVIGIParameter* params) {}
#endif

    std::unique_ptr<chatterbox_pipeline_params> pipeline_params;
    chatterbox_pipeline_state* pipeline = nullptr;

    // Persistent storage for model paths to prevent use-after-free during pipeline reinitialization
    // The paths were originally stored as pointers to a local vector that went out of scope
    std::string t3ModelPath;
    std::string s3genModelPath;
    std::string llamaModelPath;
    std::string cangjieJsonPath;
    std::string kanjiJsonPath;
    std::string dictaModelPath;
    std::string dictaHeadsPath;

    // Persistent storage for speaker embeddings to prevent use-after-free
    // The chatterbox turbo model may cache pointers to these internally
    std::string lastSpeakerPath;
    ::chatterbox::SpeakerEmbeddings cachedSpeakerEmb;
    

    std::mutex mtx;

    // Async streaming support
    InferenceContextSync sync{};
    PromptsBuffer promptsToProcess;
    std::atomic<bool> cancelled = false;  // Flag to request early cancellation
};

PluginID getFeatureId(InferenceInstanceData* data)
{
#if GGML_USE_CUDA
    return plugin::tts::chatterbox::ggml::cuda::kId;
#elif defined(GGML_USE_VULKAN)
    return plugin::tts::chatterbox::ggml::vulkan::kId;
#elif defined(GGML_USE_D3D12)
    return plugin::tts::chatterbox::ggml::d3d12::kId;
#else
    #error "No backend defined. Define GGML_USE_CUDA, GGML_USE_VULKAN, or GGML_USE_D3D12"
#endif
}

const nvigi::InferenceDataDescriptorArray* getInputSignature(InferenceInstanceData* data)
{
    static std::vector<InferenceDataDescriptor> slots = { {nvigi::kTTSDataSlotPrompt, InferenceDataText::s_type, false } };
    static InferenceDataDescriptorArray s_desc = { slots.size(), slots.data() };
    return &s_desc;
}

const nvigi::InferenceDataDescriptorArray* getOutputSignature(InferenceInstanceData* data)
{
    static std::vector<InferenceDataDescriptor> slots = { 
        {nvigi::kTTSDataSlotGeneratedAudio, InferenceDataAudio::s_type, false },
    };
    static InferenceDataDescriptorArray s_desc = { slots.size(), slots.data() };
    return &s_desc;
}

struct ChatterboxContext
{
    NVIGI_PLUGIN_CONTEXT_CREATE_DESTROY(ChatterboxContext);

    // intentionally empty - just placeholder implementations to satisfy the framework's expected interface.
    void onCreateContext() {};
    void onDestroyContext() {};

    ITextToSpeech api{};
    nvigi::IPerformanceTelemetry perfApi{};
    nvigi::PerfTelemetryHost perfHost{};

    PluginID feature{};

    // Caps and requirements
    json modelInfo;
    ai::CommonCapsData capsData;
    
    // Storage for model languages (read from nvigi.model.config.json)
    std::vector<const char*> languages;
    
    // Storage for model types (read from nvigi.model.config.json "type" field)
    std::vector<TTSChatterboxModelType> modelTypes;

#if GGML_USE_CUDA
    nvigi::system::ISystem* isystem{};
    nvigi::IHWICuda* icig{};
#elif defined(GGML_USE_VULKAN)
    nvigi::system::ISystem* isystem{};
    nvigi::IHWIVulkan* ihwiVulkan{};
    VkDevice schedulingDevice = VK_NULL_HANDLE;
#elif defined(GGML_USE_D3D12)
    nvigi::system::ISystem* isystem{};
    nvigi::IHWID3D12* iscg{};  // D3D12 HWI interface for scheduling mode
#endif

};

nvigi::Result evaluate(nvigi::InferenceExecutionContext* execCtx);
nvigi::Result evaluateAsync(nvigi::InferenceExecutionContext* execCtx);
nvigi::Result cancelAsyncEvaluation(nvigi::InferenceExecutionContext* execCtx);

}

//! Define our plugin, make sure to update version numbers in versions.h
NVIGI_PLUGIN_DEFINE("nvigi.plugin.tts.chatterbox-ggml", Version(VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH), Version(API_MAJOR, API_MINOR, API_PATCH), chatterbox, ChatterboxContext)

//! Per-synthesis telemetry, reported once as TTSChatterboxPerformanceData. Local to one runInference
//! call - the text is complete on entry, so the whole span is compute except the host's own audio
//! callbacks (callbackMs), and nothing needs to persist.
struct SynthPerfInfo
{
    std::chrono::steady_clock::time_point start{ std::chrono::steady_clock::now() };
    uint64_t qpcStartTicks{ nvigi::PerfTelemetryHost::nowTicks() };
    float    contextStallMs{};
    float    timeToFirstAudioMs{};
    float    callbackMs{};        // time inside the host's audio callbacks, subtracted from inferenceTimeMs
    uint64_t outputAudioSamples{};
    uint32_t promptByteSize{};
    uint32_t chunkCount{};

    float elapsedMs() const
    {
        return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
};

//! Dispatched only from the success exit of runInference. All four cancel paths also return
//! kResultOk, so guarding on the result code instead would emit truncated reports.
void emitTtsSynthPerf(nvigi::InferenceExecutionContext* execCtx, const SynthPerfInfo& perf)
{
    auto& ctx = (*chatterbox::getContext());

    nvigi::TTSChatterboxPerformanceData tpd{};
    tpd.contextStallMs = perf.contextStallMs;
    tpd.timeToFirstAudioMs = perf.timeToFirstAudioMs;
    tpd.inferenceTimeMs = perf.elapsedMs() - perf.callbackMs;
    tpd.promptByteSize = perf.promptByteSize;
    tpd.outputAudioMs = (uint32_t)(perf.outputAudioSamples * 1000ull / kSampleRate);
    tpd.chunkCount = perf.chunkCount;
    tpd.qpcStartTicks = perf.qpcStartTicks;

    nvigi::PerformanceEvent ev{};
    nvigi::PerfTelemetryHost::fillTimestamps(ev);
    ev.pluginId = ctx.feature;
    ev.instanceHandle = execCtx->instance;
    ev.eventKind = static_cast<uint32_t>(nvigi::PerformanceEventKind::eIntervalReport);
    ev.eventName = "tts.evaluate";
    ev.chain(tpd);
    ctx.perfHost.emit(ev);
}

nvigi::Result stopAndJoinAsyncJob(nvigi::chatterbox::InferenceContext* instanceData)
{
    if (!instanceData)
        return nvigi::kResultInvalidParameter;

    std::future<nvigi::Result> job;
    {
        std::unique_lock lock(instanceData->sync.mtx);

        // A callback runs on the worker itself. It may request cancellation by
        // returning Cancel, but it cannot synchronously join its own future.
        if (instanceData->sync.workerThreadId == std::this_thread::get_id())
        {
            NVIGI_LOG_ERROR("TTS cancellation cannot synchronously join its own callback thread");
            return nvigi::kResultInvalidState;
        }

        // Serialize cancellation and destruction so the instance cannot be freed
        // while another caller is already joining its worker.
        instanceData->sync.stopCv.wait(lock, [&]()
        {
            return !instanceData->sync.stopping;
        });

        if (!instanceData->sync.job.valid())
        {
            instanceData->sync.running.store(false);
            instanceData->sync.workerThreadId = {};
            instanceData->sync.acceptingPrompts = false;
            instanceData->sync.execCtx = nullptr;
            instanceData->promptsToProcess.clear();
            instanceData->promptsToProcess.notify_all();
            return nvigi::kResultOk;
        }

        instanceData->sync.stopping = true;
        instanceData->sync.acceptingPrompts = false;
        instanceData->sync.running.store(false);
        instanceData->cancelled.store(true);
        job = std::move(instanceData->sync.job);
    }

    instanceData->promptsToProcess.clear();
    instanceData->promptsToProcess.notify_all();

    nvigi::Result result = nvigi::kResultOk;
    try
    {
        const auto workerResult = job.get();
        if (workerResult != nvigi::kResultOk)
            NVIGI_LOG_VERBOSE("Stopped TTS async worker returned 0x%x", workerResult);
    }
    catch (const std::exception& e)
    {
        NVIGI_LOG_ERROR("TTS async worker termination failed: %s", e.what());
        result = nvigi::kResultInvalidState;
    }
    catch (...)
    {
        NVIGI_LOG_ERROR("TTS async worker termination failed with an unknown exception");
        result = nvigi::kResultInvalidState;
    }

    {
        std::lock_guard lock(instanceData->sync.mtx);
        instanceData->sync.running.store(false);
        instanceData->sync.workerThreadId = {};
        instanceData->sync.acceptingPrompts = false;
        instanceData->sync.execCtx = nullptr;
        instanceData->sync.stopping = false;
    }
    instanceData->sync.stopCv.notify_all();
    instanceData->promptsToProcess.clear();
    return result;
}

nvigi::Result chatterboxDestroyInstance(const nvigi::InferenceInstance* instance)
{
    if (!instance)
    {
        NVIGI_LOG_ERROR("destroyInstance: invalid instance (nullptr)");
        return nvigi::kResultInvalidParameter;
    }
    if (!instance->data)
    {
        NVIGI_LOG_WARN("destroyInstance: instance data is empty, cleanup incomplete");
        return nvigi::kResultOk;
    }
    
    auto ctx = chatterbox::getContext();
    auto instanceData = reinterpret_cast<nvigi::chatterbox::InferenceContext*>(instance->data);

    // No worker or callback may outlive the instance data.
    if (const auto stopResult = stopAndJoinAsyncJob(instanceData);
        stopResult != nvigi::kResultOk)
    {
        return stopResult;
    }

    // After the worker is joined, so no tts.evaluate can trail this event.
    ctx->perfHost.emit(nvigi::PerformanceEventKind::eInstanceDestroyed, instance, ctx->feature, "tts.destroyInstance");

#if GGML_USE_CUDA
    {
        // Tear down the pipeline under the CIG context so any CUDA frees /
        // stream destructions happen against the same context the resources
        // were allocated in.
        nvigi::RuntimeContextScope<nvigi::chatterbox::InferenceContext> ctxScope(*instanceData);

        // Clear stored stream pointers (we don't own them - they're owned by chatterbox pipeline)
        instanceData->cudaStreams.clear();

        if (instanceData->pipeline)
        {
            chatterbox_pipeline_free(instanceData->pipeline);
            instanceData->pipeline = nullptr;
        }
    }
#else
    if (instanceData->pipeline)
    {
        chatterbox_pipeline_free(instanceData->pipeline);
        instanceData->pipeline = nullptr;
    }
#endif
    
    // unique_ptr members (pipeline_params, vkParams) are automatically cleaned up
    delete instanceData;
    
    return nvigi::kResultOk;
}

nvigi::Result chatterboxCancelAsyncEvaluation(nvigi::InferenceExecutionContext* execCtx)
{
    if (!execCtx || !execCtx->instance || !execCtx->instance->data)
        return nvigi::kResultInvalidParameter;

    auto* instanceData = static_cast<nvigi::chatterbox::InferenceContext*>(execCtx->instance->data);
    {
        std::lock_guard lock(instanceData->sync.mtx);
        if (instanceData->sync.execCtx && instanceData->sync.execCtx != execCtx)
        {
            NVIGI_LOG_ERROR("cancelAsyncEvaluation received a context other than the active TTS context");
            return nvigi::kResultInvalidParameter;
        }
    }
    return stopAndJoinAsyncJob(instanceData);
}

nvigi::Result chatterboxCreateInstance(const nvigi::NVIGIParameter* _params, nvigi::InferenceInstance** _instance)
{
    if (!_params || !_instance)
    {
        NVIGI_LOG_ERROR("createInstance: invalid parameters (params=%p, instance=%p)", 
                        static_cast<const void*>(_params), static_cast<const void*>(_instance));
        return nvigi::kResultInvalidParameter;
    }

    auto common = findStruct<CommonCreationParameters>(_params);
    auto creationParams = findStruct<TTSChatterboxCreationParameters>(_params);
    if (!creationParams || !common) return nvigi::kResultInvalidParameter;

    auto& params = *creationParams;
    if (!common->utf8PathToModels || !common->modelGUID) return nvigi::kResultInvalidParameter;
    auto& ctx = (*chatterbox::getContext());

    *_instance = nullptr;
    if (ctx.modelInfo.empty())
    {
        if (!ai::findModels(common, { "gguf" }, ctx.modelInfo))
        {
            return kResultInvalidParameter;
        }
    }

    std::vector<std::string> files;
    try
    {
        files = ctx.modelInfo[common->modelGUID]["gguf"];

        size_t neededVRAM = ctx.modelInfo[common->modelGUID]["vram"];
        if (common->vramBudgetMB < neededVRAM)
        {
            NVIGI_LOG_WARN("Provided VRAM %uMB is insufficient, required VRAM is %uMB", common->vramBudgetMB, neededVRAM);
            return kResultInsufficientResources;
        }
    }
    catch (const json::exception& e)
    {
        NVIGI_LOG_ERROR("JSON exception: %s", e.what());
        return kResultJSONException;
    }

    if (files.empty())
    {
        NVIGI_LOG_ERROR("Failed to find GGUF models in the expected directory '%s'", common->utf8PathToModels);
        return kResultInvalidParameter;
    }

    auto instanceData = std::make_unique<nvigi::chatterbox::InferenceContext>(_params);

#if GGML_USE_CUDA
    // Log CIG status for debugging
    if (instanceData->cudaContext.isUsingCiG())
    {
        NVIGI_LOG_INFO("TTS Instance: CIG is ENABLED - using shared CUDA context with graphics");
    }
    else
    {
        NVIGI_LOG_WARN("TTS Instance: CIG is DISABLED - inference will compete with graphics for GPU");
    }
#elif defined(GGML_USE_VULKAN)
    auto vkParams = findStruct<VulkanParameters>(_params);
    if (vkParams)
    {
        // Unlike D3D12 no validation possible with VK, we just assume that devs are passing correct bits
        ggml_set_vk_params(vkParams->physicalDevice, vkParams->device, vkParams->queue, vkParams->queueCompute, vkParams->queueTransfer,
            vkParams->allocateMemoryCallback, vkParams->freeMemoryCallback,
            vkParams->allocateMemoryCallbackUserContext, vkParams->freeMemoryCallbackUserContext);
    }
#elif defined(GGML_USE_D3D12)
    auto d3d12Params = findStruct<D3D12Parameters>(_params);
    if (NVIGI_FAILED(res, d3d12::validateParameters(d3d12Params)))
    {
        return res;
    }
    
    system::Adapter* adapter{};
    if (NVIGI_FAILED(res, d3d12::getDeviceAdapter(d3d12Params, ctx.isystem, &adapter)))
    {
        return res;
    }
    
    if (adapter->vendor == VendorId::eNVDA)
    {
        // Load D3D12 HWI interface for scheduling mode support
        if (!ctx.iscg && !framework::getInterface(plugin::getContext()->framework, plugin::hwi::d3d12::kId, &ctx.iscg))
        {
            NVIGI_LOG_WARN("Missing interface from 'nvigi.plugin.hwi.d3d12' - scheduling mode will not be available");
        }
        else if (NVIGI_FAILED(res, d3d12::applyNVDASpecificSettings(d3d12Params, ctx.iscg)))
        {
            return res;
        }
    }
    
    // Create command list action callback for scheduling mode application
    auto applySchedulingModeCallback = [](ID3D12CommandList* pCommandList, int action)
    {
        IHWID3D12* iscg = chatterbox::getContext()->iscg;
        if (!iscg) return;
        
        ID3D12GraphicsCommandList* pGraphicsCommandList = nullptr;
        if (SUCCEEDED(pCommandList->QueryInterface<ID3D12GraphicsCommandList>(&pGraphicsCommandList)))
        {
            iscg->d3d12ApplyGlobalGpuInferenceSchedulingModeToCommandList(pGraphicsCommandList);
            pGraphicsCommandList->Release();
        }
    };
    
    // Set up command list reset callback for scheduling mode if hwi.d3d12 is available
    PFun_commandListAction* CLresetCallback = nullptr;
    if (ctx.iscg)
    {
        if (ctx.iscg->getVersion() >= 4)
        {
            CLresetCallback = applySchedulingModeCallback;
        }
        else
        {
            NVIGI_LOG_WARN_ONCE("We need version 4 of hwi.d3d12 for D3D12 compute scheduling mode, version available is %d. Performance may be suboptimal.", ctx.iscg->getVersion());
        }
    }
    else
    {
        NVIGI_LOG_WARN_ONCE("hwi.d3d12 was not loaded, D3D12 compute scheduling mode not available. Performance may be suboptimal.");
    }
    
    // Determine ReBAR policy
    bool allowReBAR = d3d12Params->getVersion() < 3 || !(d3d12Params->flags & nvigi::D3D12ParametersFlags::eDisableReBAR);
    bool allowAutoTuning = d3d12Params->getVersion() >= 3 && (d3d12Params->flags & nvigi::D3D12ParametersFlags::eEnableComputeAutoTuning);

    instanceData->d3d12CoreCount = adapter->coreCount;
    instanceData->d3d12Architecture = adapter->architecture;
    instanceData->d3d12AllowAutoTuning = allowAutoTuning;
    
    // Build D3D12 context struct for GGML backend
    ggml_d3d12_ctx d3d12GGMLParams = {
        d3d12Params->device,
        d3d12Params->queue,
        d3d12Params->queueCompute,
        d3d12Params->queueCopy,
        d3d12Params->createCommittedResourceCallback,
        d3d12Params->destroyResourceCallback,
        CLresetCallback,
        d3d12Params->createCommitResourceUserContext,
        d3d12Params->destroyResourceUserContext,
        allowReBAR,
        0,                // bufferPadBytes
        // Restored to the upstream default of 32 K. The previous 8x bump was a
        // workaround for fragmentation in the GGML D3D12 descriptor allocator
        // (array descriptors couldn't stay contiguous after destroyBuffer,
        // exhausting the heap after ~1000-1500 autoregressive inferences and
        // triggering DXGI_ERROR_DEVICE_HUNG). The allocator has since been
        // ported to a range-based design with coalescing free in
        // ggml-vulkan-on-dx.hpp, so 32 K is sufficient again.
        32 * 1024,        // maxDescriptorSets
        // Bumped 64x (256 KB -> 16 MB) to fix an empty-silence glitch caused
        // by the const-buffer ring wrapping before the GPU finished consuming
        // a previous chunk's constants.
        kD3D12ConstantBufferSize,
        adapter->coreCount,
        adapter->architecture,
        allowAutoTuning,
    };
    ggml_d3d12_set_params(d3d12GGMLParams);
    
    NVIGI_LOG_INFO("TTS Instance: D3D12 context initialized with shared queues (coreCount=%u, architecture=%u, autoTuning=%s)",
        adapter->coreCount, adapter->architecture, allowAutoTuning ? "enabled" : "disabled");
#else
    NVIGI_LOG_INFO("TTS Instance: Using CPU backend");
#endif

    instanceData->pipeline_params = std::make_unique<chatterbox_pipeline_params>(chatterbox_pipeline_default_params());

    // Set model type flags in pipeline params
    bool isTurbo = (creationParams->modelType == TTSChatterboxModelType::eTurbo);
    bool isMultilingual = (creationParams->modelType == TTSChatterboxModelType::eMultilingual);
    instanceData->pipeline_params->turbo = isTurbo;
    instanceData->pipeline_params->multilingual = isMultilingual;

    // File mapping patterns based on model type
    const char* t3Pattern = isMultilingual ? "multilingual_t3_text_emb" : "text_emb";
    const char* s3genPattern = isMultilingual ? "S3Gen-Multilingual" : "S3Gen";
    const char* llamaPattern = isMultilingual ? "multilingual_chatterbox_llama_backbone" : "gpt2_backbone";

    // Store model paths persistently in instanceData to prevent dangling pointers
    // The 'files' vector is local and will be destroyed after this function returns
    for (auto& f : files)
    {
        if (f.contains(t3Pattern))
        {
            instanceData->t3ModelPath = f;
            instanceData->pipeline_params->t3_model_path = instanceData->t3ModelPath.c_str();
        }
        else if (f.contains(s3genPattern))
        {
            instanceData->s3genModelPath = f;
            instanceData->pipeline_params->s3gen_model_path = instanceData->s3genModelPath.c_str();
        }
        else if (f.contains(llamaPattern))
        {
            instanceData->llamaModelPath = f;
            instanceData->pipeline_params->llama_model_path = instanceData->llamaModelPath.c_str();
        }
    }

    if (instanceData->t3ModelPath.empty() ||
        instanceData->s3genModelPath.empty() ||
        instanceData->llamaModelPath.empty())
    {
        NVIGI_LOG_ERROR("Missing required Turbo model files.");
        NVIGI_LOG_ERROR("  Expected patterns: text_emb, S3Gen, gpt2_backbone");
        NVIGI_LOG_ERROR("  Found: t3='%s' s3gen='%s' backbone='%s'",
            instanceData->t3ModelPath.c_str(),
            instanceData->s3genModelPath.c_str(),
            instanceData->llamaModelPath.c_str());
        NVIGI_LOG_ERROR("  Available files:");
        for (const auto& f : files)
        {
            NVIGI_LOG_ERROR("    %s", f.c_str());
        }
        return kResultInvalidParameter;
    }

    // Auto-detect language-specific dictionary files in model directory
    if (isMultilingual && !instanceData->t3ModelPath.empty())
    {
        auto sepPos = instanceData->t3ModelPath.find_last_of("/\\");
        if (sepPos != std::string::npos)
        {
            std::string modelDir = instanceData->t3ModelPath.substr(0, sepPos + 1);

            std::string cangjieCandidate = modelDir + "cangjie_mapping.json";
            std::ifstream probeCangjie(cangjieCandidate);
            if (probeCangjie.good())
            {
                instanceData->cangjieJsonPath = cangjieCandidate;
                instanceData->pipeline_params->cangjie_json = instanceData->cangjieJsonPath.c_str();
                NVIGI_LOG_INFO("Found Cangjie mapping for Chinese: %s", cangjieCandidate.c_str());
            }

            std::string kanjiCandidate = modelDir + "kanji_readings.json";
            std::ifstream probeKanji(kanjiCandidate);
            if (probeKanji.good())
            {
                instanceData->kanjiJsonPath = kanjiCandidate;
                instanceData->pipeline_params->kanji_json = instanceData->kanjiJsonPath.c_str();
                NVIGI_LOG_INFO("Found Kanji readings for Japanese: %s", kanjiCandidate.c_str());
            }

            std::string dictaModelCandidate = modelDir + "dicta-bert-q8.gguf";
            std::string dictaHeadsCandidate = modelDir + "dicta-bert-q8-heads.gguf";
            std::ifstream probeDictaModel(dictaModelCandidate);
            std::ifstream probeDictaHeads(dictaHeadsCandidate);
            if (probeDictaModel.good() && probeDictaHeads.good())
            {
                instanceData->dictaModelPath = dictaModelCandidate;
                instanceData->dictaHeadsPath = dictaHeadsCandidate;
                instanceData->pipeline_params->dicta_model_path = instanceData->dictaModelPath.c_str();
                instanceData->pipeline_params->dicta_heads_path = instanceData->dictaHeadsPath.c_str();
                NVIGI_LOG_INFO("Found DictaBERT for Hebrew diacritization: %s", dictaModelCandidate.c_str());
            }
        }
    }

    if (isTurbo)
    {
        NVIGI_LOG_INFO("Turbo model type selected - using turbo model files");
    }

    // Route the focused Chatterbox/D3D12 timing events through NVIGI so they
    // are captured alongside the sample's queue and inference timestamps.
    chatterbox_log_set([](int level, const char* text, void*)
    {
        (void)level;
        if (text && *text)
        {
            NVIGI_LOG_INFO("%s", text);
        }
    }, nullptr);

#if GGML_USE_CUDA
    // Multi GPU / CIG support:
    // ggml_backend_cuda_reg checks whether it has been called before, and if
    // not iterates over all CUDA devices and initializes them. For each
    // iteration, cudart calls cuDevicePrimaryCtxRetain, which makes
    // primaryCtx[id] current and silently displaces whatever context is on
    // top of the driver-API context stack.
    // So we call ggml_backend_cuda_reg here OUTSIDE the RuntimeContextScope.
    // That way it will never be called again, and we have full control of
    // the context inside the scope. Matches the pattern used by every other
    // ggml-backed NVIGI plugin in the SDK (gpt, embed, stt).
    ggml_backend_reg_t cuda_reg = ggml_backend_cuda_reg();
    (void)cuda_reg;

    // Initialize the pipeline and collect CUDA streams under the CIG context
    // so all backends' streams, buffers and cuBLAS scratch end up bound to
    // cigCtx (a prerequisite for CIG scheduling and for safe inference).
    {
        nvigi::RuntimeContextScope<nvigi::chatterbox::InferenceContext> ctxScope(*instanceData);

        instanceData->pipeline = chatterbox_pipeline_init(instanceData->pipeline_params.get());

        if (!instanceData->pipeline) {
            NVIGI_LOG_ERROR("Error: Pipeline initialization failed");
            return kResultInvalidParameter;
        }

        // Collect CUDA streams from all pipeline components and apply CIG
        // scheduling. The non-llama chatterbox stream getters call
        // ggml_backend_synchronize() to force lazy stream creation against
        // the current (CIG) context; the llama stream is already created
        // inside the model load above, also under cigCtx thanks to the
        // pre-warm.
        if (instanceData->cudaContext.isUsingCiG())
        {
            instanceData->cudaStreams.clear();

            auto collectStreams = [&](auto getCountFn, auto getStreamsFn, const char* componentName)
            {
                size_t count = getCountFn(instanceData->pipeline);
                NVIGI_LOG_INFO("%s: stream count = %zu", componentName, count);
                if (count > 0)
                {
                    std::vector<void*> ptrs(count);
                    size_t actual = getStreamsFn(instanceData->pipeline, ptrs.data(), count);
                    for (size_t i = 0; i < actual; i++)
                    {
                        instanceData->cudaStreams.push_back(reinterpret_cast<cudaStream_t>(ptrs[i]));
                    }
                    NVIGI_LOG_INFO("Fetched %zu CUDA streams from %s", actual, componentName);
                }
            };

            collectStreams(chatterbox_t3_llama_get_cuda_stream_count, chatterbox_t3_llama_get_cuda_streams, "T3 llama backend");
            collectStreams(chatterbox_t3_inference_get_cuda_stream_count, chatterbox_t3_inference_get_cuda_streams, "T3 inference backend");
            collectStreams(chatterbox_t3_bias_get_cuda_stream_count, chatterbox_t3_bias_get_cuda_streams, "T3 bias backend");
            collectStreams(chatterbox_s3gen_get_cuda_stream_count, chatterbox_s3gen_get_cuda_streams, "S3Gen backend");

            NVIGI_LOG_INFO("Total CUDA streams collected from all pipeline components: %zu", instanceData->cudaStreams.size());

            if (!instanceData->cudaStreams.empty())
            {
                if (ctx.icig && ctx.icig->getVersion() >= 2)
                {
                    nvigi::Result cuerr = ctx.icig->cudaApplyGlobalGpuInferenceSchedulingMode(
                        instanceData->cudaStreams.data(),
                        instanceData->cudaStreams.size()
                    );
                    if (cuerr != kResultOk)
                    {
                        NVIGI_LOG_WARN_ONCE("Could not set relative priority of compute and graphics. Please use 575 driver or higher");
                    }
                    else
                    {
                        NVIGI_LOG_INFO("Successfully applied CIG scheduling to %zu TTS CUDA streams", instanceData->cudaStreams.size());
                    }
                }
            }
            else
            {
                NVIGI_LOG_WARN("No CUDA streams available from any chatterbox pipeline component");
            }
        }
    }

    NVIGI_LOG_INFO("TTS Pipeline initialized on CIG context successfully");
#else // !GGML_USE_CUDA
    instanceData->pipeline = chatterbox_pipeline_init(instanceData->pipeline_params.get());

    if (!instanceData->pipeline) {
        NVIGI_LOG_ERROR("Error: Pipeline initialization failed");
        return kResultInvalidParameter;
    }

#if defined(GGML_USE_VULKAN)
    if (vkParams)
    {
        vulkan::configureScheduling<chatterbox::getContext>(vkParams, plugin::getContext()->framework);
    }
    NVIGI_LOG_INFO("TTS Pipeline initialized with Vulkan backend successfully");
#elif defined(GGML_USE_D3D12)
    NVIGI_LOG_INFO("TTS Pipeline initialized with D3D12 backend successfully");
#else
    NVIGI_LOG_INFO("TTS Pipeline initialized with CPU backend successfully");
#endif

#endif // GGML_USE_CUDA

    auto instance = new InferenceInstance();
    instance->data = instanceData.release();  // Transfer ownership to instance->data
    instance->getFeatureId = chatterbox::getFeatureId;
    instance->getInputSignature = chatterbox::getInputSignature;
    instance->getOutputSignature = chatterbox::getOutputSignature;
    instance->evaluate = chatterbox::evaluate;
    instance->evaluateAsync = chatterbox::evaluateAsync;
    instance->cancelAsyncEvaluation = chatterbox::cancelAsyncEvaluation;
    
    *_instance = instance;

    ctx.perfHost.emit(nvigi::PerformanceEventKind::eInstanceCreated, instance, ctx.feature, "tts.createInstance");

    return kResultOk;
}

nvigi::Result chatterboxGetCapsAndRequirements(nvigi::NVIGIParameter** _info, const nvigi::NVIGIParameter* _params)
{
    if (!_info || !_params)
    {
        NVIGI_LOG_ERROR("getCapsAndRequirements: invalid parameters (info=%p, params=%p)",
                        static_cast<const void*>(_info), static_cast<const void*>(_params));
        return nvigi::kResultInvalidParameter;
    }

    auto common = findStruct<CommonCreationParameters>(_params);
    auto params = findStruct<TTSChatterboxCreationParameters>(_params);
    if (!common || !params) return nvigi::kResultInvalidParameter;

    static CommonCapabilitiesAndRequirements s_capsCommon{};
    static TTSChatterboxCapabilitiesAndRequirements s_caps{};
    s_caps.common = &s_capsCommon;
    auto info = &s_caps;
    *_info = s_caps;

    auto& ctx = (*chatterbox::getContext());
    if (!ai::findModels(common, { "gguf" }, ctx.modelInfo))
    {
        return kResultInvalidParameter;
    }

    info->common->supportedBackends = nvigi::InferenceBackendLocations::eGPU;

    //! Must be called after we set supported backends to correctly filter models
    ai::populateCommonCapsAndRequirements(ctx.capsData, *common, *info->common, ctx.modelInfo);

    // Read languages and model types from model config files (nvigi.model.config.json)
    // Clear any previously allocated language strings
    for (auto lang : ctx.languages)
    {
        delete[] lang;
    }
    ctx.languages.clear();
    ctx.modelTypes.clear();

    // Extract language and type for each supported model from modelInfo
    // The order must match the order in capsData (same iteration over modelInfo)
    for (auto& model : ctx.modelInfo)
    {
        try
        {
            size_t vram = 0;
            vram = extra::getJSONValue(model, "vram", vram);
            std::string guid = model["guid"];
            
            // Only include models that passed the filter in populateCommonCapsAndRequirements
            if ((!common->modelGUID || common->modelGUID == guid) &&
                (info->common->supportedBackends == nvigi::InferenceBackendLocations::eCloud || vram <= common->vramBudgetMB))
            {
                // Read language from config, default to "en" if not specified
                std::string language = extra::getJSONValue(model, "language", std::string("en"));
                
                // Allocate and store the language string
                char* langStr = new char[language.size() + 1];
                strcpy_s(langStr, language.size() + 1, language.c_str());
                ctx.languages.push_back(langStr);
                
                // Read model type from config, default to "turbo" if not specified.
                // Recognised values:
                //   "turbo" / "default" (legacy)  -> TTSChatterboxModelType::eTurbo
                //   "multilingual"                -> TTSChatterboxModelType::eMultilingual
                // Anything else falls back to eTurbo with a warning so legacy configs
                // still load while a fat-fingered type doesn't silently swap models.
                std::string typeStr = extra::getJSONValue(model, "type", std::string("turbo"));
                TTSChatterboxModelType modelType = TTSChatterboxModelType::eTurbo;
                if (typeStr == "multilingual")
                {
                    modelType = TTSChatterboxModelType::eMultilingual;
                }
                else if (typeStr != "turbo" && typeStr != "default")
                {
                    NVIGI_LOG_WARN(
                        "Unknown chatterbox model type '%s' in nvigi.model.config.json; defaulting to turbo",
                        typeStr.c_str());
                }
                ctx.modelTypes.push_back(modelType);
            }
        }
        catch (std::exception&)
        {
            // If parsing fails, use defaults
            char* defaultLang = new char[3];
            strcpy_s(defaultLang, 3, "en");
            ctx.languages.push_back(defaultLang);
            ctx.modelTypes.push_back(TTSChatterboxModelType::eTurbo);
        }
    }

    info->supportedLanguages = ctx.languages.data();
    info->n_languages = static_cast<uint32_t>(ctx.languages.size());
    info->modelTypes = ctx.modelTypes.data();
    info->n_modelTypes = static_cast<uint32_t>(ctx.modelTypes.size());

    return kResultOk;
}

// SFINAE detection for the optional `model_type` field on
// chatterbox::SpeakerEmbeddings. The field was added in a newer revision of
// external/chatterbox/include/chatterbox_helper.h than the one currently
// pinned in tools/packaging/package.py for some CI builds. To keep this
// source compiling against both struct layouts, we read `model_type` only
// when the type actually exposes it; otherwise we behave as if the JSON
// lacks the tag (the runtime check below already treats an empty string
// as "validation skipped, warn and continue"). When the packman pin is
// bumped to a chatterbox build that always provides `model_type`, this
// helper becomes a thin wrapper and can be removed.
namespace {
template <class T>
auto getSpeakerModelType(const T& spk, int) -> decltype((spk.model_type))
{
    return spk.model_type;
}

template <class T>
const std::string& getSpeakerModelType(const T&, long)
{
    static const std::string kEmpty;
    return kEmpty;
}
} // namespace

nvigi::Result chatterboxEvaluate(nvigi::InferenceExecutionContext* execCtx, bool async)
{
    auto& ctx = (*chatterbox::getContext());

    // Validate all inputs first
    if (!execCtx)
    {
        NVIGI_LOG_ERROR("Unable to find 'InferenceExecutionContext' structure in the inputs");
        return kResultInvalidParameter;
    }

    if (!execCtx->callback && !async)
    {
        NVIGI_LOG_ERROR("Chatterbox TTS synchronous inference callback not provided");
        return kResultInvalidParameter;
    }

    if (!execCtx->instance)
    {
        NVIGI_LOG_ERROR("Chatterbox TTS inference instance not provided");
        return kResultInvalidParameter;
    }

    if (ctx.feature != execCtx->instance->getFeatureId(execCtx->instance->data))
    {
        NVIGI_LOG_ERROR("Invalid inference instance - expecting Chatterbox TTS %u got %u", ctx.feature, execCtx->instance->getFeatureId(execCtx->instance->data));
        return kResultInvalidParameter;
    }

    auto instanceData = (nvigi::chatterbox::InferenceContext*)(execCtx->instance->data);
    auto runtimeParams = nvigi::castTo<TTSChatterboxRuntimeParameters>(execCtx->runtimeParameters);
    
    if (!runtimeParams)
    {
        NVIGI_LOG_ERROR("Chatterbox TTS runtime paramerters not provided");
        return kResultInvalidParameter;
    }

    // Now we are good to go!
    using namespace nvigi::chatterbox;

    const nvigi::InferenceDataText* promptInput{};
    if (!execCtx->inputs->findAndValidateSlot(kTTSDataSlotPrompt,&promptInput))
    {
        NVIGI_LOG_ERROR("Expecting single inference input of type 'nvigi::InferenceDataText'");
        return kResultInvalidParameter;
    }

    auto vectorFloatToInt16 = [](const float* audio, size_t size) -> std::vector<int16_t>
    {
        std::vector<int16_t> audio_pcm(size);
        for (size_t i = 0; i < size; i++) {
            audio_pcm[i] = static_cast<int16_t>(audio[i] * INT16_MAX);
        }

        return audio_pcm;
    };

    auto triggerCallback = [](nvigi::InferenceExecutionContext* execCtx,
                              const std::vector<int16_t>& content,
                              nvigi::InferenceExecutionState state) -> nvigi::InferenceExecutionState
    {
        if (!execCtx)
            return nvigi::kInferenceExecutionStateInvalid;
        if (!execCtx->callback)
            return state;

        auto invokeWithTemporaryOutput =
            [execCtx](const std::vector<int16_t>& temporaryContent,
                      nvigi::InferenceExecutionState temporaryState)
            -> nvigi::InferenceExecutionState
        {
            const size_t temporarySizeInBytes =
                temporaryContent.size() * sizeof(int16_t);
            auto temporaryWav = nvigi::CpuData(
                temporarySizeInBytes, static_cast<const void*>(temporaryContent.data()));
            auto temporaryAudio = nvigi::InferenceDataAudio(temporaryWav);
            temporaryAudio.bitsPerSample = 16;
            temporaryAudio.samplingRate = 24000;
            temporaryAudio.channels = 1;
            temporaryAudio.dataType = nvigi::AudioDataType::ePCM;

            std::vector<nvigi::InferenceDataSlot> slots = {
                {kTTSDataSlotGeneratedAudio, temporaryAudio}
            };
            nvigi::InferenceDataSlotArray temporaryOutputs = { slots.size(), slots.data() };

            auto* originalOutputs = execCtx->outputs;
            execCtx->outputs = &temporaryOutputs;
            try
            {
                const auto result =
                    execCtx->callback(execCtx, temporaryState, execCtx->callbackUserData);
                execCtx->outputs = originalOutputs;
                return result;
            }
            catch (...)
            {
                execCtx->outputs = originalOutputs;
                throw;
            }
        };

        const size_t contentSizeInBytes = content.size() * sizeof(int16_t);
        nvigi::InferenceDataAudio* providedOutput{};
        if (execCtx->outputs &&
            execCtx->outputs->findAndValidateSlot(kTTSDataSlotGeneratedAudio, &providedOutput))
        {
            auto* cpuBuffer = providedOutput ? castTo<CpuData>(providedOutput->audio) : nullptr;
            if (!cpuBuffer || (contentSizeInBytes != 0 && !cpuBuffer->buffer) ||
                cpuBuffer->sizeInBytes < contentSizeInBytes)
            {
                NVIGI_LOG_ERROR(
                    "Generated-audio output buffer is invalid or too small (capacity %zu bytes, required %zu bytes)",
                    cpuBuffer ? cpuBuffer->sizeInBytes : 0, contentSizeInBytes);

                // Do not expose an invalid caller buffer. A valid zero-length slot
                // makes the asynchronous terminal failure observable to the host.
                (void)invokeWithTemporaryOutput(
                    {}, nvigi::kInferenceExecutionStateInvalid);
                return nvigi::kInferenceExecutionStateInvalid;
            }

            providedOutput->bitsPerSample = 16;
            providedOutput->samplingRate = 24000;
            providedOutput->channels = 1;
            providedOutput->dataType = nvigi::AudioDataType::ePCM;

            const size_t capacityInBytes = cpuBuffer->sizeInBytes;
            if (contentSizeInBytes != 0)
                std::memcpy(const_cast<void*>(cpuBuffer->buffer), content.data(), contentSizeInBytes);

            // Expose the payload length during the callback, then restore the caller's capacity
            // so the same preallocated output can be reused for the next streamed chunk.
            cpuBuffer->sizeInBytes = contentSizeInBytes;
            try
            {
                const auto result = execCtx->callback(execCtx, state, execCtx->callbackUserData);
                cpuBuffer->sizeInBytes = capacityInBytes;
                return result;
            }
            catch (...)
            {
                cpuBuffer->sizeInBytes = capacityInBytes;
                throw;
            }
        }

        return invokeWithTemporaryOutput(content, state);
    };

    auto requestWorkerStop = [instanceData]()
    {
        {
            std::lock_guard lock(instanceData->sync.mtx);
            instanceData->sync.acceptingPrompts = false;
            instanceData->sync.running.store(false);
            instanceData->cancelled.store(true);
        }
        instanceData->promptsToProcess.notify_all();
    };



    auto runInference = [execCtx, vectorFloatToInt16, triggerCallback, requestWorkerStop,
                         async, &ctx](const nvigi::InferenceDataText* promptInput) -> nvigi::Result
    {
        const bool isAsyncMode = async;

        auto instanceData = (nvigi::chatterbox::InferenceContext*)(execCtx->instance->data);
        auto runtimeParams = nvigi::castTo<TTSChatterboxRuntimeParameters>(execCtx->runtimeParameters);

        SynthPerfInfo perf{}; // stamps the start; scoped to this one synthesis

        // Copy all values needed for async execution to avoid dangling references
        std::string prompt = std::string(promptInput->getUTF8Text());
        perf.promptByteSize = (uint32_t)prompt.size();
        std::string speaker_json_path = runtimeParams->speaker_json_path ? runtimeParams->speaker_json_path : "";
        int32_t max_new_tokens = runtimeParams->max_new_tokens;
        int32_t gpu_device = runtimeParams->gpu_device;
        int32_t n_gpu_layers = runtimeParams->n_gpu_layers;
        float temperature = runtimeParams->temperature;
        int32_t maxWordsPerChunk = runtimeParams->maxWordsPerChunk;
        TTSChatterboxModelType modelType = runtimeParams->modelType;
        std::string language_id = runtimeParams->language_id ? runtimeParams->language_id : "";
        float cfg_weight = (runtimeParams->getVersion() >= 2) ? runtimeParams->cfg_weight : 0.5f;

#if GGML_USE_CUDA
        // Check if CUDA context was successfully initialized
        if (!instanceData->cudaContext.constructorSucceeded)
        {
            NVIGI_LOG_ERROR("CUDA context initialization failed - cannot run inference");
            triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
            return kResultInvalidState;
        }
        
        // Make the CIG-enabled CUDA context current before any CUDA operations
        // so TTS inference runs on the shared context with graphics.
        NVIGI_LOG_INFO("Setting CUDA context for TTS inference (CIG=%s)",
                       instanceData->cudaContext.isUsingCiG() ? "enabled" : "disabled");
        nvigi::RuntimeContextScope<nvigi::chatterbox::InferenceContext> ctxScope(*instanceData);

        // Reapply CIG scheduling before each inference to reflect any runtime
        // changes to the global scheduling mode.
        auto& ctx = (*chatterbox::getContext());
        if (!instanceData->cudaStreams.empty() && instanceData->cudaContext.isUsingCiG() &&
            ctx.icig && ctx.icig->getVersion() >= 2)
        {
            nvigi::Result err = ctx.icig->cudaApplyGlobalGpuInferenceSchedulingMode(
                instanceData->cudaStreams.data(),
                instanceData->cudaStreams.size()
            );
            if (err != kResultOk)
            {
                NVIGI_LOG_WARN_ONCE("Could not set relative priority of compute and graphics, insufficient driver");
            }
        }
#elif defined(GGML_USE_VULKAN)
        NVIGI_LOG_INFO("Running TTS inference with Vulkan backend");

#elif defined(GGML_USE_D3D12)
        NVIGI_LOG_INFO("Running TTS inference with D3D12 backend");
        
        // Apply global scheduling mode for D3D12 inference
        auto& ctx = (*chatterbox::getContext());
        if (ctx.iscg)
        {
            nvigi::Result d3derr = ctx.iscg->d3d12ApplyGlobalGpuInferenceSchedulingModeToThread(instanceData->device);
            if (d3derr != kResultOk)
            {
                NVIGI_LOG_WARN_ONCE("Could not set relative priority of D3D12 compute and graphics. Please use 575 driver or higher");
            }
        }
#else
        NVIGI_LOG_INFO("Running TTS inference with CPU backend");
#endif
        
        // Load speaker embeddings from JSON file
        // Use cached embeddings if same speaker, otherwise reload
        // IMPORTANT: We store embeddings in instanceData to prevent use-after-free
        // The chatterbox turbo model may cache raw pointers to embedding data internally
        if (speaker_json_path.empty())
        {
            NVIGI_LOG_ERROR("Speaker embeddings JSON path not provided");
            triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
            return kResultInvalidParameter;
        }

        // Check if we need to reload speaker embeddings
        // Track if this is the first time setting speaker vs changing to a different one
        bool isFirstSpeaker = instanceData->lastSpeakerPath.empty();
        bool needToLoadSpeaker = (instanceData->lastSpeakerPath != speaker_json_path);
        // Only reinit when CHANGING speakers (not on first use - the pipeline is already initialized)
        bool needToReinitPipeline = (!isFirstSpeaker && needToLoadSpeaker);
        
        if (needToLoadSpeaker)
        {
            try
            {
                instanceData->cachedSpeakerEmb = ::chatterbox::load_speaker_embeddings(speaker_json_path);
                instanceData->lastSpeakerPath = speaker_json_path;
                if (isFirstSpeaker)
                {
                    NVIGI_LOG_INFO("Loaded initial speaker embeddings from: %s", speaker_json_path.c_str());
                }
                else
                {
                    NVIGI_LOG_INFO("Speaker changed to: %s", speaker_json_path.c_str());
                }
            }
            catch (const std::exception& e)
            {
                NVIGI_LOG_ERROR("Failed to load speaker embeddings from '%s': %s", speaker_json_path.c_str(), e.what());
                triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
                return kResultInvalidParameter;
            }
            
            // Speaker JSON / runtime model-type cross-check.
            // Turbo and multilingual speaker JSONs share the same tensor schema
            // (cond_emb / prompt_token / prompt_feat / embedding) but the
            // embedding *values* are produced by different models and are not
            // interchangeable. Mixing them at runtime produces audio that
            // exits cleanly but is semantically wrong (silent / garbled / wrong
            // duration). We require an explicit "model_type" tag in the JSON
            // (written by get_voice_embeddings.py) and reject mismatches.
            // Read the field via getSpeakerModelType() so this compiles
            // against older chatterbox packages whose SpeakerEmbeddings
            // struct does not yet have model_type — those packages will
            // see an empty string and take the "warn and continue" branch
            // below, matching the behavior for legacy JSONs.
            const std::string& spkType = getSpeakerModelType(instanceData->cachedSpeakerEmb, 0);
            const bool runtimeIsTurbo = instanceData->pipeline_params->turbo;
            const bool runtimeIsMultilingual = instanceData->pipeline_params->multilingual;
            const char* runtimeName = runtimeIsTurbo ? "turbo"
                                    : runtimeIsMultilingual ? "multilingual"
                                    : "unknown";
            if (spkType.empty())
            {
                NVIGI_LOG_WARN("Speaker JSON '%s' has no \"model_type\" field; "
                               "cannot validate against runtime model (%s). "
                               "Re-run get_voice_embeddings.py to add it.",
                               speaker_json_path.c_str(), runtimeName);
            }
            else if ((runtimeIsTurbo && spkType != "turbo") ||
                     (runtimeIsMultilingual && spkType != "multilingual"))
            {
                NVIGI_LOG_ERROR("Speaker / model mismatch: speaker JSON '%s' was "
                                "produced for the %s model but the runtime is %s. "
                                "Output would be silent or garbled. Re-extract "
                                "embeddings with --model-type %s or load the matching "
                                "speaker JSON.",
                                speaker_json_path.c_str(), spkType.c_str(),
                                runtimeName, runtimeName);
                triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
                return kResultInvalidParameter;
            }
        }
        else
        {
            NVIGI_LOG_VERBOSE("Using cached speaker embeddings from: %s", speaker_json_path.c_str());
        }

#ifdef GGML_USE_D3D12
        // CRITICAL: If speaker changed, explicitly reinitialize the pipeline and re-apply D3D12 context
        // The pipeline may cache D3D12 resources tied to the previous speaker's embeddings.
        // Reinitializing ensures a clean state and prevents "device removed" errors.
        if (needToReinitPipeline)
        {
            NVIGI_LOG_INFO("Reinitializing pipeline due to speaker change...");
            chatterbox_pipeline_free(instanceData->pipeline);
            instanceData->pipeline = nullptr;
            
            // Clear all pipeline params before reinitialization
            auto* pipelineParams = instanceData->pipeline_params.get();
            pipelineParams->input_text = nullptr;
            pipelineParams->cond_emb = nullptr;
            pipelineParams->cond_emb_shape = nullptr;
            pipelineParams->cond_emb_n_dims = 0;
            pipelineParams->prompt_tokens = nullptr;
            pipelineParams->prompt_tokens_shape = nullptr;
            pipelineParams->prompt_tokens_n_dims = 0;
            pipelineParams->prompt_feat = nullptr;
            pipelineParams->prompt_feat_shape = nullptr;
            pipelineParams->prompt_feat_n_dims = 0;
            pipelineParams->speaker_emb = nullptr;
            pipelineParams->speaker_emb_shape = nullptr;
            pipelineParams->speaker_emb_n_dims = 0;
            
            // Reinitialize the pipeline
            instanceData->pipeline = chatterbox_pipeline_init(instanceData->pipeline_params.get());
            if (!instanceData->pipeline) {
                NVIGI_LOG_ERROR("Pipeline reinitialization after speaker change failed");
                triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
                return kResultInvalidState;
            }
            
            // Re-apply D3D12 context after pipeline reinitialization
            if (instanceData->d3d12Params)
            {
                auto& ctx = (*chatterbox::getContext());
                auto d3d12Params = instanceData->d3d12Params.get();
                
                // Re-apply D3D12 context to GGML backend
                // Create command list action callback for scheduling mode application
                auto applySchedulingModeCallback = [](ID3D12CommandList* pCommandList, int action)
                {
                    IHWID3D12* iscg = chatterbox::getContext()->iscg;
                    if (!iscg) return;
                    
                    ID3D12GraphicsCommandList* pGraphicsCommandList = nullptr;
                    if (SUCCEEDED(pCommandList->QueryInterface<ID3D12GraphicsCommandList>(&pGraphicsCommandList)))
                    {
                        iscg->d3d12ApplyGlobalGpuInferenceSchedulingModeToCommandList(pGraphicsCommandList);
                        pGraphicsCommandList->Release();
                    }
                };
                
                PFun_commandListAction* CLresetCallback = nullptr;
                if (ctx.iscg && ctx.iscg->getVersion() >= 4)
                {
                    CLresetCallback = applySchedulingModeCallback;
                }
                
                // Determine ReBAR policy
                bool allowReBAR = d3d12Params->getVersion() < 3 || !(d3d12Params->flags & nvigi::D3D12ParametersFlags::eDisableReBAR);
                
                // Build D3D12 context struct for GGML backend
                ggml_d3d12_ctx d3d12GGMLParams = {
                    d3d12Params->device,
                    d3d12Params->queue,
                    d3d12Params->queueCompute,
                    d3d12Params->queueCopy,
                    d3d12Params->createCommittedResourceCallback,
                    d3d12Params->destroyResourceCallback,
                    CLresetCallback,
                    d3d12Params->createCommitResourceUserContext,
                    d3d12Params->destroyResourceUserContext,
                    allowReBAR,
                    0,                // bufferPadBytes
                    32 * 1024,        // maxDescriptorSets       (see initial-create note)
                    kD3D12ConstantBufferSize,
                    instanceData->d3d12CoreCount,
                    instanceData->d3d12Architecture,
                    instanceData->d3d12AllowAutoTuning,
                };
                ggml_d3d12_set_params(d3d12GGMLParams);
                NVIGI_LOG_INFO("Re-applied D3D12 context after pipeline reinitialization");
            }
        }
#endif

#if GGML_USE_CUDA
        // CRITICAL: If speaker changed, reinitialize the pipeline and re-collect CUDA streams.
        // The pipeline may cache CUDA state tied to the previous speaker's embeddings; reinitializing
        // prevents crashes (e.g. device removed, ucrtbase stack overrun) when ASR+GPT+TTS or GPT+TTS share the context.
        if (needToReinitPipeline)
        {
            NVIGI_LOG_INFO("Reinitializing pipeline due to speaker change (CUDA)...");
            chatterbox_pipeline_free(instanceData->pipeline);
            instanceData->pipeline = nullptr;

            auto* pipelineParams = instanceData->pipeline_params.get();
            pipelineParams->input_text = nullptr;
            pipelineParams->cond_emb = nullptr;
            pipelineParams->cond_emb_shape = nullptr;
            pipelineParams->cond_emb_n_dims = 0;
            pipelineParams->prompt_tokens = nullptr;
            pipelineParams->prompt_tokens_shape = nullptr;
            pipelineParams->prompt_tokens_n_dims = 0;
            pipelineParams->prompt_feat = nullptr;
            pipelineParams->prompt_feat_shape = nullptr;
            pipelineParams->prompt_feat_n_dims = 0;
            pipelineParams->speaker_emb = nullptr;
            pipelineParams->speaker_emb_shape = nullptr;
            pipelineParams->speaker_emb_n_dims = 0;

            instanceData->pipeline = chatterbox_pipeline_init(instanceData->pipeline_params.get());
            if (!instanceData->pipeline)
            {
                NVIGI_LOG_ERROR("Pipeline reinitialization after speaker change failed (CUDA)");
                triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
                return kResultInvalidState;
            }

            // Re-collect CUDA streams and re-apply CIG scheduling. The pre-warm
            // done at createInstance time means ggml_cuda_info()'s one-shot
            // displacing cudaSetDevice has already fired against an outer
            // empty stack, so this re-init runs entirely under cigCtx.
            instanceData->cudaStreams.clear();
            if (instanceData->cudaContext.isUsingCiG())
            {
                auto& ctx = (*chatterbox::getContext());
                auto collectStreams = [&](auto getCountFn, auto getStreamsFn, const char* componentName)
                {
                    size_t count = getCountFn(instanceData->pipeline);
                    if (count > 0)
                    {
                        std::vector<void*> ptrs(count);
                        size_t actual = getStreamsFn(instanceData->pipeline, ptrs.data(), count);
                        for (size_t i = 0; i < actual; i++)
                            instanceData->cudaStreams.push_back(reinterpret_cast<cudaStream_t>(ptrs[i]));
                    }
                };
                collectStreams(chatterbox_t3_llama_get_cuda_stream_count, chatterbox_t3_llama_get_cuda_streams, "T3 llama");
                collectStreams(chatterbox_t3_inference_get_cuda_stream_count, chatterbox_t3_inference_get_cuda_streams, "T3 inference");
                collectStreams(chatterbox_t3_bias_get_cuda_stream_count, chatterbox_t3_bias_get_cuda_streams, "T3 bias");
                collectStreams(chatterbox_s3gen_get_cuda_stream_count, chatterbox_s3gen_get_cuda_streams, "S3Gen");
                if (!instanceData->cudaStreams.empty() && ctx.icig && ctx.icig->getVersion() >= 2)
                {
                    nvigi::Result cuerr = ctx.icig->cudaApplyGlobalGpuInferenceSchedulingMode(
                        instanceData->cudaStreams.data(),
                        instanceData->cudaStreams.size()
                    );
                    if (cuerr == kResultOk)
                        NVIGI_LOG_INFO("Re-applied CIG scheduling to %zu TTS CUDA streams after speaker change", instanceData->cudaStreams.size());
                }
            }
            NVIGI_LOG_INFO("CUDA pipeline reinitialized after speaker change");
        }
#endif

#if defined(GGML_USE_VULKAN)
        // If speaker changed, reinitialize the pipeline so internal state matches the new embeddings.
        // Keeps behavior consistent with D3D12/CUDA and avoids potential issues if the backend caches speaker data.
        if (needToReinitPipeline)
        {
            NVIGI_LOG_INFO("Reinitializing pipeline due to speaker change (Vulkan)...");
            chatterbox_pipeline_free(instanceData->pipeline);
            instanceData->pipeline = nullptr;

            auto* pipelineParams = instanceData->pipeline_params.get();
            pipelineParams->input_text = nullptr;
            pipelineParams->cond_emb = nullptr;
            pipelineParams->cond_emb_shape = nullptr;
            pipelineParams->cond_emb_n_dims = 0;
            pipelineParams->prompt_tokens = nullptr;
            pipelineParams->prompt_tokens_shape = nullptr;
            pipelineParams->prompt_tokens_n_dims = 0;
            pipelineParams->prompt_feat = nullptr;
            pipelineParams->prompt_feat_shape = nullptr;
            pipelineParams->prompt_feat_n_dims = 0;
            pipelineParams->speaker_emb = nullptr;
            pipelineParams->speaker_emb_shape = nullptr;
            pipelineParams->speaker_emb_n_dims = 0;

            instanceData->pipeline = chatterbox_pipeline_init(instanceData->pipeline_params.get());
            if (!instanceData->pipeline)
            {
                NVIGI_LOG_ERROR("Pipeline reinitialization after speaker change failed (Vulkan)");
                triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
                return kResultInvalidState;
            }
            NVIGI_LOG_INFO("Vulkan pipeline reinitialized after speaker change");
        }
#endif

        // Guard: pipeline can be null if a previous reinit failed; do not use the instance further
        if (!instanceData->pipeline)
        {
            NVIGI_LOG_ERROR("Pipeline is null (instance invalid after failed reinit or creation)");
            triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
            return kResultInvalidState;
        }

        // Use reference to cached embeddings (persistent storage prevents use-after-free)
        const auto& speakerEmb = instanceData->cachedSpeakerEmb;

        // Populate pipeline params inside runInference to ensure thread-safe access
        auto* pipelineParams = instanceData->pipeline_params.get();


        // Set speaker embeddings buffers and shapes (pointers to persistent cached data)
        // IMPORTANT: These must be set AFTER pipeline reinitialization (if any)
        // because we clear them during reinit to match initial creation state
        pipelineParams->cond_emb = speakerEmb.cond_emb.data();
        pipelineParams->cond_emb_shape = speakerEmb.cond_emb_shape.data();
        pipelineParams->cond_emb_n_dims = speakerEmb.cond_emb_shape.size();
        
        pipelineParams->prompt_tokens = speakerEmb.prompt_tokens.data();
        pipelineParams->prompt_tokens_shape = speakerEmb.prompt_tokens_shape.data();
        pipelineParams->prompt_tokens_n_dims = speakerEmb.prompt_tokens_shape.size();
        
        pipelineParams->prompt_feat = speakerEmb.prompt_feat.data();
        pipelineParams->prompt_feat_shape = speakerEmb.prompt_feat_shape.data();
        pipelineParams->prompt_feat_n_dims = speakerEmb.prompt_feat_shape.size();
        
        pipelineParams->speaker_emb = speakerEmb.speaker_emb.data();
        pipelineParams->speaker_emb_shape = speakerEmb.speaker_emb_shape.data();
        pipelineParams->speaker_emb_n_dims = speakerEmb.speaker_emb_shape.size();
        
        pipelineParams->max_new_tokens = max_new_tokens;
        pipelineParams->gpu_device = gpu_device;
        pipelineParams->n_gpu_layers = n_gpu_layers;
        pipelineParams->temperature = temperature;
        pipelineParams->cfg_weight = cfg_weight;
        // NOTE: Don't overwrite pipelineParams->turbo or pipelineParams->multilingual here!
        // They were correctly set during instance creation from creationParams->modelType.
        
        // Set language_id for multilingual inference
        pipelineParams->language_id = language_id.empty() ? nullptr : language_id.c_str();

        // Chunk the text for better TTS quality on long inputs
        // maxWordsPerChunk <= 0 disables chunking
        std::vector<std::string> chunks;

        // For CJK languages (no whitespace between characters), use character-count-based
        // splitting instead of word-based. Each CJK char produces ~3-5 BPE tokens, so 30
        // chars ≈ 90-150 tokens, well within the 2048 context window.
        bool useCjkSplit = (modelType == TTSChatterboxModelType::eMultilingual && 
                           (language_id == "zh" || language_id == "ja") && maxWordsPerChunk > 0);
        
        if (useCjkSplit)
        {
            static constexpr int CJK_MAX_CHARS = 30;
            std::string normalized = normalizeTextForChunking(prompt);
            std::string current;
            int charCount = 0;
            for (size_t ci = 0; ci < normalized.size(); )
            {
                unsigned char c = static_cast<unsigned char>(normalized[ci]);
                int byteLen = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
                current += normalized.substr(ci, byteLen);
                charCount++;
                ci += byteLen;
                
                bool atPunct = (c == '.' || c == ',' || c == '!' || c == '?');
                if ((atPunct && charCount >= 10) || charCount >= CJK_MAX_CHARS)
                {
                    chunks.push_back(current);
                    current.clear();
                    charCount = 0;
                }
            }
            if (!current.empty()) chunks.push_back(current);
            
            if (chunks.size() > 1)
                NVIGI_LOG_INFO("CJK text split into %zu character-based chunks", chunks.size());
        }
        else
        {
            chunks = chunkTextForTTS(prompt, maxWordsPerChunk);
        }

        // Trim each chunk and remove empty or punctuation-only chunks (avoids gibberish)
        for (auto& s : chunks)
            trimChunkInPlace(s);
        chunks.erase(std::remove_if(chunks.begin(), chunks.end(), isChunkOnlyPunctuationOrWhitespace), chunks.end());

        // Reject when there is no speakable content (e.g. input is only "?!." or chunking left only punctuation chunks)
        if (chunks.empty())
        {
            NVIGI_LOG_ERROR("No speakable content: input is empty or only punctuation/whitespace");
            triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
            return kResultInvalidParameter;
        }

        if (chunks.size() > 1)
        {
            NVIGI_LOG_INFO("Text chunked into %zu parts for TTS processing (punctuation-only chunks removed)", chunks.size());
        }

        // Calculate samples to trim from start of each chunk (except first)
        // This removes potential artifacts at chunk boundaries
        size_t samplesToTrim = static_cast<size_t>(kSampleRate * (kTrimStartMs / 1000.0f));

        bool anyAudioGenerated = false;

        // Everything above is per-call setup: speaker-embedding load, pipeline params, chunking.
        perf.contextStallMs = perf.elapsedMs();

        for (size_t i = 0; i < chunks.size(); i++)
        {
            // Check for cancellation before each chunk
            if (instanceData->cancelled.load())
            {
                NVIGI_LOG_VERBOSE("TTS chunk processing cancelled by user request");
                return kResultOk;
            }

            const std::string& chunk = chunks[i];

            // Empty chunk should not appear after filter; guard for robustness
            if (chunk.empty())
            {
                NVIGI_LOG_VERBOSE("Skipping empty chunk %zu/%zu", i + 1, chunks.size());
                continue;
            }

            NVIGI_LOG_VERBOSE("Processing chunk %zu/%zu: \"%s\"", i + 1, chunks.size(), chunk.c_str());

            // Set the input text for this chunk
            pipelineParams->input_text = chunk.c_str();

            float* chunkAudio = nullptr;
            size_t chunkSize = 0;

            NVIGI_LOG_INFO("Calling chatterbox_pipeline_inference for chunk %zu...", i + 1);
            bool inferenceResult = chatterbox_pipeline_inference(instanceData->pipeline, pipelineParams, &chunkAudio, &chunkSize);
            NVIGI_LOG_INFO("chatterbox_pipeline_inference returned: %s", inferenceResult ? "true" : "false");

            if (instanceData->cancelled.load())
            {
                if (chunkAudio)
                    chatterbox_free_buffer(chunkAudio);
                NVIGI_LOG_VERBOSE("TTS inference cancelled while processing chunk %zu", i + 1);
                return kResultOk;
            }
            
            if (!inferenceResult)
            {
                NVIGI_LOG_ERROR("Pipeline Execution failed for chunk %zu", i + 1);
                triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
                return kResultInvalidState;
            }

            if (!chunkAudio || chunkSize == 0)
            {
                NVIGI_LOG_WARN("No audio data for chunk %zu, skipping", i + 1);
                continue;
            }

            anyAudioGenerated = true;

            NVIGI_LOG_VERBOSE("Chunk %zu generated %zu samples (%.2f seconds)", 
                              i + 1, chunkSize, chunkSize / (float)kSampleRate);

            // Apply fade-in to reduce audio artifacts
            // First chunk (index 0): silence first 20ms + 10ms cosine fade-in
            // Subsequent chunks: trim first 20ms, then apply simple 10ms fade-in
            float* audioStart = chunkAudio;
            size_t audioLen = chunkSize;

            if (i > 0)
            {
                // Subsequent chunks: trim initial 20ms, then apply simple 10ms fade-in
                if (chunkSize > samplesToTrim)
                {
                    audioStart = chunkAudio + samplesToTrim;
                    audioLen = chunkSize - samplesToTrim;
                    NVIGI_LOG_VERBOSE("Trimming first %zu samples (%.1fms) from chunk %zu", 
                                      samplesToTrim, kTrimStartMs, i + 1);
                }

                // Simple fade-in for smooth transition when stitching
                const size_t fadeSamples = static_cast<size_t>(kSampleRate * (kFadeInMs / 1000.0f));
                applySimpleFadeIn(audioStart, audioLen, fadeSamples);
                NVIGI_LOG_VERBOSE("Applied %.1fms fade-in to chunk %zu", kFadeInMs, i + 1);
            }
            else
            {
                // First chunk: silence first 20ms + 10ms fade (same as single audio mode)
                applyFadeIn(audioStart, audioLen);
                NVIGI_LOG_VERBOSE("Applied fade-in (20ms silence + 10ms fade) to first chunk");
            }

            // Deliver this chunk's audio via callback immediately (streaming pattern)
            // In async mode: all chunks use DataPending; Done is sent only on END_PROMPT_ASYNC
            // In sync mode: last chunk is Done (chunks already filtered, so last index is last content)
            auto chunkWav = vectorFloatToInt16(audioStart, audioLen);

            nvigi::InferenceExecutionState chunkState;
            if (isAsyncMode)
            {
                // Async: always DataPending (Done comes from END_PROMPT_ASYNC)
                chunkState = nvigi::kInferenceExecutionStateDataPending;
            }
            else
            {
                // Sync: last chunk is Done
                chunkState = (i + 1 == chunks.size())
                    ? nvigi::kInferenceExecutionStateDone
                    : nvigi::kInferenceExecutionStateDataPending;
            }

            NVIGI_LOG_VERBOSE("Delivering chunk %zu/%zu audio (%zu samples) with state %s",
                              i + 1, chunks.size(), chunkWav.size(),
                              chunkState == nvigi::kInferenceExecutionStateDone ? "Done" : "DataPending");

            // Stamped before the callback: the audio is ready here, what the app does with it is its own cost.
            if (perf.chunkCount == 0) perf.timeToFirstAudioMs = perf.elapsedMs();
            perf.outputAudioSamples += chunkWav.size();
            perf.chunkCount++;

            // The callback is the app's time too: timed here and left out of inferenceTimeMs.
            const auto callbackStart = std::chrono::steady_clock::now();
            const auto callbackState = triggerCallback(execCtx, chunkWav, chunkState);
            perf.callbackMs += std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - callbackStart).count();
            chatterbox_free_buffer(chunkAudio);

            if (callbackState == nvigi::kInferenceExecutionStateCancel)
            {
                NVIGI_LOG_VERBOSE("TTS inference cancelled by callback");
                requestWorkerStop();
                return kResultOk;
            }
            if (callbackState == nvigi::kInferenceExecutionStateInvalid)
            {
                NVIGI_LOG_ERROR("TTS callback returned Invalid");
                requestWorkerStop();
                return kResultInvalidState;
            }
            if (instanceData->cancelled.load())
                return kResultOk;
        }

        if (!anyAudioGenerated)
        {
            NVIGI_LOG_ERROR("No audio generated from any chunk");
            triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateInvalid);
            return kResultInvalidState;
        }

        emitTtsSynthPerf(execCtx, perf);

        return kResultOk;
    };

    if (async)
    {
        std::string inputText(promptInput->getUTF8Text());
        std::unique_lock lock(instanceData->sync.mtx);

        if (instanceData->sync.stopping)
        {
            NVIGI_LOG_ERROR("TTS async session is stopping");
            return kResultInvalidState;
        }

        if (instanceData->sync.job.valid() &&
            instanceData->sync.job.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready)
        {
            auto* previousExecCtx = instanceData->sync.execCtx;
            const bool previousCancelled = instanceData->cancelled.load();
            const auto previousResult = instanceData->sync.job.get();
            instanceData->sync.running.store(false);
            instanceData->sync.workerThreadId = {};
            instanceData->sync.acceptingPrompts = false;
            instanceData->sync.execCtx = nullptr;
            instanceData->promptsToProcess.clear();

            if (previousResult != kResultOk)
            {
                NVIGI_LOG_ERROR("Previous TTS async worker returned 0x%x", previousResult);
                return previousResult;
            }
            if (previousCancelled ||
                (previousExecCtx == execCtx && inputText == END_PROMPT_ASYNC))
            {
                NVIGI_LOG_ERROR("Previous TTS async session already terminated before this request");
                return kResultInvalidState;
            }
        }

        if (instanceData->sync.job.valid())
        {
            if (instanceData->cancelled.load() || !instanceData->sync.running.load())
            {
                NVIGI_LOG_ERROR("TTS async session is terminating");
                return kResultInvalidState;
            }
            if (instanceData->sync.execCtx != execCtx)
            {
                NVIGI_LOG_ERROR("A different execution context cannot join an active TTS async session");
                return kResultInvalidParameter;
            }
            if (!instanceData->sync.acceptingPrompts)
            {
                NVIGI_LOG_ERROR("TTS async session is already closed by END_PROMPT_ASYNC");
                return kResultInvalidState;
            }

            if (inputText == END_PROMPT_ASYNC)
                instanceData->sync.acceptingPrompts = false;
            instanceData->promptsToProcess.write(std::move(inputText));
            return kResultOk;
        }

        instanceData->promptsToProcess.clear();
        instanceData->cancelled.store(false);
        instanceData->sync.running.store(true);
        instanceData->sync.execCtx = execCtx;
        instanceData->sync.acceptingPrompts = (inputText != END_PROMPT_ASYNC);
        instanceData->promptsToProcess.write(std::move(inputText));

        instanceData->sync.job = std::async(
            std::launch::async,
            [execCtx, instanceData, triggerCallback, runInference, requestWorkerStop]() -> nvigi::Result
            {
                struct WorkerState
                {
                    nvigi::chatterbox::InferenceContext* instanceData;

                    explicit WorkerState(nvigi::chatterbox::InferenceContext* data)
                        : instanceData(data)
                    {
                        std::lock_guard lock(instanceData->sync.mtx);
                        instanceData->sync.workerThreadId = std::this_thread::get_id();
                    }

                    ~WorkerState()
                    {
                        std::lock_guard lock(instanceData->sync.mtx);
                        instanceData->sync.running.store(false);
                        instanceData->sync.workerThreadId = {};
                    }
                } workerState{instanceData};

                while (instanceData->sync.running.load() && !instanceData->cancelled.load())
                {
                    std::string currentText;
                    if (!instanceData->promptsToProcess.wait_and_pop(
                            currentText, instanceData->sync.running, instanceData->cancelled))
                    {
                        break;
                    }

                    if (currentText == END_PROMPT_ASYNC)
                    {
                        NVIGI_LOG_INFO("Received END_PROMPT_ASYNC, sending Done callback");
                        const auto callbackState =
                            triggerCallback(execCtx, {}, nvigi::kInferenceExecutionStateDone);
                        if (callbackState == nvigi::kInferenceExecutionStateCancel)
                        {
                            requestWorkerStop();
                            return kResultOk;
                        }
                        if (callbackState == nvigi::kInferenceExecutionStateInvalid)
                        {
                            requestWorkerStop();
                            return kResultInvalidState;
                        }
                        return kResultOk;
                    }

                    if (instanceData->cancelled.load())
                        break;

                    auto textData = nvigi::CpuData(currentText.size(), currentText.c_str());
                    auto textSlot = nvigi::InferenceDataText(textData);
                    const auto inferenceResult = runInference(&textSlot);
                    if (inferenceResult != nvigi::kResultOk)
                    {
                        NVIGI_LOG_ERROR("Async TTS inference failed for prompt: '%s'", currentText.c_str());
                        requestWorkerStop();
                        instanceData->promptsToProcess.clear();
                        return inferenceResult;
                    }
                }

                if (instanceData->cancelled.load())
                    instanceData->promptsToProcess.clear();
                return kResultOk;
            });

        return kResultOk;
    }

    // Synchronous evaluation also owns the instance exclusively. Stop and join any
    // asynchronous session before touching its pipeline or callback context.
    if (const auto stopResult = stopAndJoinAsyncJob(instanceData);
        stopResult != kResultOk)
    {
        return stopResult;
    }
    instanceData->cancelled.store(false);
    return runInference(promptInput);
}

//! Exception handling wrappers
//! 
//! Note that we export these via our interface
//! 
namespace chatterbox
{
nvigi::Result createInstance(const nvigi::NVIGIParameter* params, nvigi::InferenceInstance** instance)
{
    NVIGI_CATCH_EXCEPTION(chatterboxCreateInstance(params, instance));
}
nvigi::Result destroyInstance(const nvigi::InferenceInstance* instance)
{
    NVIGI_CATCH_EXCEPTION(chatterboxDestroyInstance(instance));
}
nvigi::Result getCapsAndRequirements(nvigi::NVIGIParameter** modelInfo, const nvigi::NVIGIParameter* params)
{
    NVIGI_CATCH_EXCEPTION(chatterboxGetCapsAndRequirements(modelInfo, params));
}
nvigi::Result evaluate(nvigi::InferenceExecutionContext* execCtx)
{
    NVIGI_CATCH_EXCEPTION(chatterboxEvaluate(execCtx, false));
}
nvigi::Result evaluateAsync(nvigi::InferenceExecutionContext* execCtx)
{
    NVIGI_CATCH_EXCEPTION(chatterboxEvaluate(execCtx, true));
}
nvigi::Result cancelAsyncEvaluation(nvigi::InferenceExecutionContext* execCtx)
{
    NVIGI_CATCH_EXCEPTION(chatterboxCancelAsyncEvaluation(execCtx));
}
nvigi::Result registerPerfCallback(nvigi::PFun_nvigiPerformanceCallback* cb, void* userData, nvigi::PerformanceCallbackHandle* outHandle)
{
    NVIGI_CATCH_EXCEPTION((*chatterbox::getContext()).perfHost.registerCallback(cb, userData, outHandle));
}
nvigi::Result unregisterPerfCallback(nvigi::PerformanceCallbackHandle handle)
{
    NVIGI_CATCH_EXCEPTION((*chatterbox::getContext()).perfHost.unregisterCallback(handle));
}
} // chatterbox

//! Main entry point - get information about our plugin
//! 
Result nvigiPluginGetInfo(nvigi::framework::IFramework* framework, nvigi::plugin::PluginInfo** _info)
{
    auto& ctx = (*chatterbox::getContext());

    if (!plugin::internalPluginSetup(framework)) return kResultInvalidState;

    // Internal API, we know that incoming pointer is always valid
    auto& info = plugin::getContext()->info;
    *_info = &info;

    info.id = chatterbox::getFeatureId(nullptr);
#if GGML_USE_CUDA
    info.description = "GGML CUDA implementation for chatterbox TTS inference";
#elif defined(GGML_USE_VULKAN)
    info.description = "GGML Vulkan implementation for chatterbox TTS inference";
#elif defined(GGML_USE_D3D12)
    info.description = "GGML D3D12 implementation for chatterbox TTS inference";
#else
    info.description = "GGML CPU implementation for chatterbox TTS inference";
#endif
    info.author = "NVIDIA";
    info.build = GIT_BRANCH_AND_LAST_COMMIT;
    info.interfaces = { plugin::getInterfaceInfo<ITextToSpeech>(),
                        plugin::getInterfaceInfo<nvigi::IPerformanceTelemetry>() };

    // Always the same OS requirements
    info.minOS = { NVIGI_DEF_MIN_OS_MAJOR, NVIGI_DEF_MIN_OS_MINOR, NVIGI_DEF_MIN_OS_BUILD };

    // Default to no GPU requirements for CPU
    info.minGPUArch = {};
    info.minDriver = {};

#if GGML_USE_CUDA
    if (!framework::getInterface(framework, nvigi::core::framework::kId, &ctx.isystem))
    {
        NVIGI_LOG_ERROR("Missing interface from 'nvigi.core.framework'");
        return kResultInvalidState;
    }

    // NVIDIA GPU required for CUDA
    info.requiredVendor = VendorId::eNVDA;

    plugin::applyArm64CudaDriverMinimum(info.minDriver, ctx.isystem->getSystemCaps()->flags);

    // Must release, as we may not have the chance to release it later if we are not registered
    framework::releaseInterface(plugin::getContext()->framework, nvigi::core::framework::kId, ctx.isystem);
    ctx.isystem = nullptr;
#elif defined(GGML_USE_VULKAN)
    if (!framework::getInterface(framework, nvigi::core::framework::kId, &ctx.isystem))
    {
        NVIGI_LOG_ERROR("Missing interface from 'nvigi.core.framework'");
        return kResultInvalidState;
    }

    // Any GPU with Vulkan support
    info.requiredVendor = VendorId::eAny;

    framework::releaseInterface(plugin::getContext()->framework, nvigi::core::framework::kId, ctx.isystem);
    ctx.isystem = nullptr;
#elif defined(GGML_USE_D3D12)
    if (!framework::getInterface(framework, nvigi::core::framework::kId, &ctx.isystem))
    {
        NVIGI_LOG_ERROR("Missing interface from 'nvigi.core.framework'");
        return kResultInvalidState;
    }

    // Any GPU with D3D12 support
    info.requiredVendor = VendorId::eAny;

    framework::releaseInterface(plugin::getContext()->framework, nvigi::core::framework::kId, ctx.isystem);
    ctx.isystem = nullptr;
#else
    // No GPU requirements for CPU backend
    info.requiredVendor = nvigi::VendorId::eNone;
#endif

    // ggml plugin - add system requirements
#ifndef NVIGI_ARM64
    info.minSystemFlags |= SystemFlags::eAVX2;
#endif

    return kResultOk;
}

//! Main entry point - starting our plugin
//! 
//! IMPORTANT: Plugins are started based on their priority.
//!
Result nvigiPluginRegister(framework::IFramework* framework)
{
    if (!plugin::internalPluginSetup(framework)) return kResultInvalidState;

    auto& ctx = (*chatterbox::getContext());

    ctx.feature = chatterbox::getFeatureId(nullptr);

#if GGML_USE_CUDA
    if (!framework::getInterface(framework, nvigi::core::framework::kId, &ctx.isystem))
    {
        NVIGI_LOG_ERROR("Missing core interface 'nvigi::system::ISystem'");
        return kResultMissingInterface;
    }

    // Get IHWICuda interface for CIG support
    if (!framework::getInterface(plugin::getContext()->framework, plugin::hwi::cuda::kId, &ctx.icig))
    {
        NVIGI_LOG_WARN("Missing interface from 'nvigi.plugin.hwi.cuda', CIG support will be disabled");
        ctx.icig = nullptr;
    }
    else
    {
        NVIGI_LOG_INFO("IHWICuda interface obtained successfully, CIG support enabled");
    }
#elif defined(GGML_USE_VULKAN)
    if (!framework::getInterface(framework, nvigi::core::framework::kId, &ctx.isystem))
    {
        NVIGI_LOG_ERROR("Missing core interface 'nvigi::system::ISystem'");
        return kResultMissingInterface;
    }
    NVIGI_LOG_INFO("Vulkan backend registered");
#elif defined(GGML_USE_D3D12)
    if (!framework::getInterface(framework, nvigi::core::framework::kId, &ctx.isystem))
    {
        NVIGI_LOG_ERROR("Missing core interface 'nvigi::system::ISystem'");
        return kResultMissingInterface;
    }
    
    // Get IHWID3D12 interface for scheduling mode support (optional)
    if (!framework::getInterface(plugin::getContext()->framework, plugin::hwi::d3d12::kId, &ctx.iscg))
    {
        NVIGI_LOG_WARN("Missing interface from 'nvigi.plugin.hwi.d3d12', scheduling mode support will be disabled");
        ctx.iscg = nullptr;
    }
    else
    {
        NVIGI_LOG_INFO("IHWID3D12 interface obtained successfully, D3D12 scheduling mode support enabled");
    }
    NVIGI_LOG_INFO("D3D12 backend registered");
#else
    NVIGI_LOG_INFO("CPU backend registered");
#endif

    ctx.api.createInstance = chatterbox::createInstance;
    ctx.api.destroyInstance = chatterbox::destroyInstance;
    ctx.api.getCapsAndRequirements = chatterbox::getCapsAndRequirements;

    framework->addInterface(ctx.feature, &ctx.api, 0);

    // Add performance telemetry interface
    ctx.perfApi.registerCallback = chatterbox::registerPerfCallback;
    ctx.perfApi.unregisterCallback = chatterbox::unregisterPerfCallback;
    framework->addInterface(ctx.feature, &ctx.perfApi, 0);

    return kResultOk;
}

//! Main exit point - shutting down our plugin
//! 
Result nvigiPluginDeregister()
{
    auto& ctx = (*chatterbox::getContext());

    ai::freeCommonCapsAndRequirements(ctx.capsData);

    // Free allocated language strings
    for (auto lang : ctx.languages)
    {
        delete[] lang;
    }
    ctx.languages.clear();

#if GGML_USE_CUDA
    framework::releaseInterface(plugin::getContext()->framework, nvigi::core::framework::kId, ctx.isystem);
    ctx.isystem = nullptr;

    // Release IHWICuda interface
    if (ctx.icig)
    {
        framework::releaseInterface(plugin::getContext()->framework, plugin::hwi::cuda::kId, ctx.icig);
        ctx.icig = nullptr;
    }
#elif defined(GGML_USE_VULKAN)
    ggml_set_vk_dispatch_callback(nullptr);
    ctx.schedulingDevice = VK_NULL_HANDLE;
    if (ctx.ihwiVulkan)
    {
        framework::releaseInterface(plugin::getContext()->framework, plugin::hwi::vulkan::kId, ctx.ihwiVulkan);
        ctx.ihwiVulkan = nullptr;
    }
    framework::releaseInterface(plugin::getContext()->framework, nvigi::core::framework::kId, ctx.isystem);
    ctx.isystem = nullptr;
#elif defined(GGML_USE_D3D12)
    framework::releaseInterface(plugin::getContext()->framework, nvigi::core::framework::kId, ctx.isystem);
    ctx.isystem = nullptr;

    // Release IHWID3D12 interface
    if (ctx.iscg)
    {
        framework::releaseInterface(plugin::getContext()->framework, plugin::hwi::d3d12::kId, ctx.iscg);
        ctx.iscg = nullptr;
    }
#endif

    return kResultOk;
}

//! The only exported function - gateway to all functionality
NVIGI_EXPORT void* nvigiPluginGetFunction(const char* functionName)
{
    //! Core API
    NVIGI_EXPORT_FUNCTION(nvigiPluginGetInfo);
    NVIGI_EXPORT_FUNCTION(nvigiPluginRegister);
    NVIGI_EXPORT_FUNCTION(nvigiPluginDeregister);

    return nullptr;
}

}

