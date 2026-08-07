// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#pragma once

#include <string>
#include <string_view> 
#include <vector>
#include <memory>
#include <functional>
#include <optional>
#include <expected>
#include <source_location>
#include <format>
#include <mutex>
#include <cstdint>
#include <fstream>
#include <atomic>
#include <thread>
#include <deque>
#include <utility>

// NVIGI core headers
#include <nvigi.h>
#include <nvigi_struct.h>
#include <nvigi_types.h>
#include <nvigi_tts_chatterbox.h>
#include <nvigi_d3d12.h>
#include <nvigi_vulkan.h>

// Import shared helpers
#include "../d3d12.hpp"
#include "../vulkan.hpp"

namespace nvigi::tts {

// Forward declarations
class Instance;

// Inference execution states
// 
// Used in callbacks to provide inference status and allow cancellation.
// The callback receives the current state and audio data, and can return:
// - The same state to continue normally
// - ExecutionState::Cancel to stop inference immediately
//
// Example:
//   [](const int16_t* audio, size_t samples, ExecutionState state) -> ExecutionState {
//       if (state == ExecutionState::DataPending) {
//           // Play or save audio chunk
//       }
//       return should_stop ? ExecutionState::Cancel : state;
//   }
enum class ExecutionState : uint32_t {
    Invalid = 0,        // Invalid/error state
    DataPending = 1,    // Data is pending/available (new audio chunk)
    DataPartial = 2,    // Partial data (not used for TTS currently)
    Done = 3,           // Inference completed successfully
    Cancel = 4          // Request to cancel/stop inference (return this to stop)
};

// Modern error handling
class Error {
public:
    Error(std::string msg) : message_(std::move(msg)) {}
    const std::string& what() const { return message_; }
private:
    std::string message_;
};

using Result = std::expected<void, Error>;

// Audio format constants
constexpr int kSampleRate = 24000;      // 24 kHz (Chatterbox output rate)
constexpr int kBitsPerSample = 16;       // 16-bit PCM
constexpr int kNumChannels = 1;          // Mono

// WAV file header structure
struct WAVHeader {
    // RIFF Chunk Descriptor
    char riff[4] = {'R', 'I', 'F', 'F'};
    uint32_t chunkSize = 0;
    char wave[4] = {'W', 'A', 'V', 'E'};
    
    // fmt sub-chunk
    char fmt[4] = {'f', 'm', 't', ' '};
    uint32_t subchunk1Size = 16;
    uint16_t audioFormat = 1;           // PCM
    uint16_t numChannels = kNumChannels;
    uint32_t sampleRate = kSampleRate;
    uint32_t byteRate = 0;
    uint16_t blockAlign = 0;
    uint16_t bitsPerSample = kBitsPerSample;
    
    // data sub-chunk
    char data[4] = {'d', 'a', 't', 'a'};
    uint32_t dataSize = 0;
};

// Helper class to write WAV files
class WAVWriter {
public:
    explicit WAVWriter(const std::string& filename) {
        if (!filename.empty()) {
            file_.open(filename, std::ios::binary);
            if (file_.is_open()) {
                // Write placeholder header (will be updated on close)
                WAVHeader header;
                file_.write(reinterpret_cast<const char*>(&header), sizeof(header));
            }
        }
    }
    
    ~WAVWriter() {
        close();
    }
    
    // Non-copyable
    WAVWriter(const WAVWriter&) = delete;
    WAVWriter& operator=(const WAVWriter&) = delete;
    
    // Movable
    WAVWriter(WAVWriter&&) noexcept = default;
    WAVWriter& operator=(WAVWriter&&) noexcept = default;
    
    void write_samples(const int16_t* samples, size_t count) {
        if (file_.is_open()) {
            file_.write(reinterpret_cast<const char*>(samples), count * sizeof(int16_t));
            total_samples_ += count;
        }
    }
    
    void close() {
        if (file_.is_open() && total_samples_ > 0) {
            // Update header with correct sizes
            WAVHeader header;
            header.numChannels = kNumChannels;
            header.sampleRate = kSampleRate;
            header.bitsPerSample = kBitsPerSample;
            header.byteRate = header.sampleRate * header.numChannels * (header.bitsPerSample / 8);
            header.blockAlign = header.numChannels * (header.bitsPerSample / 8);
            header.dataSize = static_cast<uint32_t>(total_samples_ * sizeof(int16_t));
            header.chunkSize = 36 + header.dataSize;
            
            file_.seekp(0);
            file_.write(reinterpret_cast<const char*>(&header), sizeof(header));
            file_.close();
        }
    }
    
    bool is_open() const { return file_.is_open(); }
    
private:
    std::ofstream file_;
    size_t total_samples_ = 0;
};

struct RuntimeConfig {
    uint32_t max_new_tokens{768};               // Max tokens to generate per chunk
    float temperature{0.8f};                    // Sampling temperature
    int max_words_per_chunk{40};                // Words per text chunk (0 = disable chunking)
    TTSChatterboxModelType model_type{TTSChatterboxModelType::eTurbo}; // Turbo / Multilingual
    std::string_view language{"en"};            // Language code (multilingual model only)
    float cfg_weight{0.5f};                     // Classifier-free guidance weight (multilingual only)
    int gpu_device{0};                          // GPU device id
    int n_gpu_layers{99};                       // LLaMA backbone GPU layers

    // Builder pattern methods
    RuntimeConfig& set_max_new_tokens(uint32_t n) {
        max_new_tokens = n;
        return *this;
    }

    RuntimeConfig& set_temperature(float t) {
        temperature = t;
        return *this;
    }

    RuntimeConfig& set_max_words_per_chunk(int n) {
        max_words_per_chunk = n;
        return *this;
    }

    RuntimeConfig& set_model_type(TTSChatterboxModelType t) {
        model_type = t;
        return *this;
    }

    RuntimeConfig& set_language(std::string_view lang) {
        language = lang;
        return *this;
    }

    RuntimeConfig& set_cfg_weight(float w) {
        cfg_weight = w;
        return *this;
    }
};

struct ModelConfig {
    std::string_view backend;                   // Backend: cuda, d3d12, vulkan
    std::string_view guid;                      // Model GUID
    std::string_view model_path;                // Path to models directory
    int32_t num_threads{1};                     // Number of threads
    size_t vram_budget_mb{0};                   // VRAM budget in MB (0 = auto)
    TTSChatterboxModelType model_type{TTSChatterboxModelType::eTurbo}; // Turbo / Multilingual

    ModelConfig& set_threads(int32_t threads) {
        num_threads = threads;
        return *this;
    }
    
    ModelConfig& set_vram(size_t mb) {
        vram_budget_mb = mb;
        return *this;
    }
    
    ModelConfig& set_model_type(TTSChatterboxModelType t) {
        model_type = t;
        return *this;
    }
};

// Helper function to convert backend string to PluginID
// Returns null PluginID if backend string is unknown
inline nvigi::PluginID backend_to_plugin_id(std::string_view backend) {
    if (backend == "cuda")   return nvigi::plugin::tts::chatterbox::ggml::cuda::kId;
    if (backend == "d3d12")  return nvigi::plugin::tts::chatterbox::ggml::d3d12::kId;
    if (backend == "vulkan") return nvigi::plugin::tts::chatterbox::ggml::vulkan::kId;
    return nvigi::PluginID{};  // Invalid/null
}

// Check if a backend string is valid
inline bool is_valid_backend(std::string_view backend) {
    return backend == "cuda" || backend == "d3d12" || backend == "vulkan";
}

// Main TTS class implementation
class Instance {
public:
    // Singleton-like interface management
    struct InterfaceManager {
        static inline ITextToSpeech* itts{nullptr};
        static inline nvigi::PluginID plugin_id{};
        static inline PFun_nvigiUnloadInterface* unloader{nullptr};
        static inline std::mutex mutex;
        static inline int reference_count{0};
        static inline std::string current_backend;
    };

    struct Impl {
        InferenceInstance* instance{nullptr};
        ITextToSpeech* tts_interface{nullptr};
        ModelConfig config;
        nvigi::PluginID plugin_id;
        bool owns_interface_reference{false};
        std::mutex mutex;
        std::vector<std::string> supported_languages;

        ~Impl() {
            if (instance && tts_interface) {
                tts_interface->destroyInstance(instance);
                instance = nullptr;
            }

            if (!owns_interface_reference)
                return;

            std::lock_guard<std::mutex> lock(InterfaceManager::mutex);
            owns_interface_reference = false;
            --InterfaceManager::reference_count;
            if (InterfaceManager::reference_count == 0) {
                if (InterfaceManager::unloader && InterfaceManager::itts)
                    InterfaceManager::unloader(InterfaceManager::plugin_id, InterfaceManager::itts);
                InterfaceManager::itts = nullptr;
                InterfaceManager::plugin_id = {};
                InterfaceManager::unloader = nullptr;
                InterfaceManager::current_backend.clear();
            }
        }
    };

    static std::expected<std::unique_ptr<Instance>, Error> create(
        const ModelConfig& config,
        const nvigi::d3d12::D3D12Config& d3d12_config = {},
        const nvigi::vulkan::VulkanConfig& vulkan_config = {},
        PFun_nvigiLoadInterface* loader = nullptr,
        PFun_nvigiUnloadInterface* unloader = nullptr,
        const std::string_view& plugin_path = {},
        std::source_location loc = std::source_location::current()
    ) {
        auto instance = std::unique_ptr<Instance>(new Instance());
        instance->impl_ = std::make_shared<Impl>();
        
        // Check for valid backend
        if (!is_valid_backend(config.backend)) {
            return std::unexpected(Error(
                std::format("Unsupported backend '{}', must be 'd3d12', 'cuda', or 'vulkan' at {}:{}",
                    config.backend, loc.file_name(), loc.line())
            ));
        }

        instance->impl_->plugin_id = backend_to_plugin_id(config.backend);

        // Initialize singleton interfaces if not already done or if backend changed
        {
            std::lock_guard<std::mutex> lock(InterfaceManager::mutex);
            
            if (InterfaceManager::reference_count == 0 || 
                InterfaceManager::current_backend != config.backend) {
                
                // Release old interfaces if backend changed
                if (InterfaceManager::reference_count > 0 && 
                    InterfaceManager::current_backend != config.backend) {
                    return std::unexpected(Error(
                        std::format("Cannot switch backend from '{}' to '{}' while instances exist",
                            InterfaceManager::current_backend, config.backend)
                    ));
                }
                
                // Initialize TTS interface
                auto result = nvigiGetInterfaceDynamic(
                    instance->impl_->plugin_id,
                    &InterfaceManager::itts,
                    loader, plugin_path.empty() ? nullptr : plugin_path.data()
                );
                
                if (!InterfaceManager::itts) {
                    return std::unexpected(Error(
                        std::format("Failed to get TTS interface for backend '{}' at {}:{}", 
                            config.backend, loc.file_name(), loc.line())
                    ));
                }

                // Chatterbox delivers results exclusively through the inference callback
                // (see nvigi_ai.h: callback OR IPolledInferenceInterface). It does not
                // register a polled interface, so the wrapper drives async generation via
                // the callback and buffers chunks for non-blocking polling (see AsyncOperation).

                InterfaceManager::plugin_id = instance->impl_->plugin_id;
                InterfaceManager::unloader = unloader;
                InterfaceManager::current_backend = std::string(config.backend);
            }
            
            InterfaceManager::reference_count++;
            instance->impl_->tts_interface = InterfaceManager::itts;
            instance->impl_->owns_interface_reference = true;
        }

        // Chain parameters
        CommonCreationParameters common{};
        TTSChatterboxCreationParameters tts_params{};
        D3D12Parameters d3d12params{};
        VulkanParameters vkparams{};
        
        // Chain parameters (unused are simply ignored)
        tts_params.chain(common);
        common.chain(d3d12params);
        d3d12params.chain(vkparams);

        // Set base parameters
        common.utf8PathToModels = config.model_path.data();
        common.numThreads = config.num_threads;
        common.vramBudgetMB = config.vram_budget_mb;
        common.modelGUID = config.guid.data();

        tts_params.modelType = config.model_type;
        
        // Set D3D12 specific parameters
        d3d12params.device = d3d12_config.device;
        d3d12params.queue = d3d12_config.direct_queue;
        d3d12params.queueCompute = d3d12_config.compute_queue;
        d3d12params.queueCopy = d3d12_config.transfer_queue;

        // Set D3D12 memory allocation callbacks
        d3d12params.createCommittedResourceCallback = d3d12_config.create_committed_resource_callback;
        d3d12params.destroyResourceCallback = d3d12_config.destroy_resource_callback;
        d3d12params.createCommitResourceUserContext = d3d12_config.create_resource_user_context;
        d3d12params.destroyResourceUserContext = d3d12_config.destroy_resource_user_context;
        
        // Set Vulkan specific parameters (ignored if not using Vulkan)
        vkparams.instance = vulkan_config.instance;
        vkparams.physicalDevice = vulkan_config.physical_device;
        vkparams.device = vulkan_config.device;
        vkparams.queueCompute = vulkan_config.compute_queue;
        vkparams.queueTransfer = vulkan_config.transfer_queue;
        
        // Set Vulkan memory allocation callbacks
        vkparams.allocateMemoryCallback = vulkan_config.allocate_memory_callback;
        vkparams.freeMemoryCallback = vulkan_config.free_memory_callback;

        // Get capabilities to retrieve supported languages
        nvigi::TTSChatterboxCapabilitiesAndRequirements* caps{};
        if (NVIGI_FAILED(result, getCapsAndRequirements(instance->impl_->tts_interface, tts_params, &caps))) {
            return std::unexpected(Error("Failed to get TTS capabilities"));
        }

        // Extract supported languages
        if (caps && caps->supportedLanguages && caps->n_languages > 0) {
            for (uint32_t i = 0; i < caps->n_languages; ++i) {
                instance->impl_->supported_languages.push_back(caps->supportedLanguages[i]);
            }
        }

        auto creation_result = instance->impl_->tts_interface->createInstance(
            tts_params,
            &instance->impl_->instance
        );
        
        if (creation_result != kResultOk || !instance->impl_->instance) {
            return std::unexpected(Error("Failed to create TTS inference instance"));
        }
        
        return instance;
    }

    ~Instance() = default;

    // Context for async operations
    struct AsyncContext {
        // Keep the inference instance and loaded plugin interface alive until this
        // context has synchronously stopped its worker.
        std::shared_ptr<Impl> owner;
        InferenceExecutionContext ctx;
        InferenceDataSlotArray inputs;
        std::vector<InferenceDataSlot> slots;
        TTSChatterboxRuntimeParameters runtime_params;
        std::vector<CpuData> cpu_data;  // Store CpuData objects to keep them alive
        std::vector<InferenceDataText> slot_data;
        std::string text_copy;
        std::string end_stream_copy;
        std::string speaker_json_copy;
        std::string language_copy;

        // Callback-driven streaming bridge.
        // Chatterbox runs evaluateAsync() on an NVIGI-managed thread and delivers each
        // audio chunk through the inference callback. The callback (running on that
        // background thread) pushes chunks here; AsyncOperation drains them from the
        // polling thread, preserving the wrapper's non-blocking polled API.
        std::mutex stream_mutex;
        std::deque<std::pair<std::vector<int16_t>, ExecutionState>> stream_queue;
        std::atomic<bool> stream_done{false};
        std::atomic<bool> stream_failed{false};
        std::atomic<bool> cancel_requested{false};

        std::mutex lifecycle_mutex;
        bool evaluation_started{false};
        bool worker_stopped{false};

        ~AsyncContext() {
            (void)cancel_and_wait();
        }

        void mark_started() {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            evaluation_started = true;
            worker_stopped = false;
        }

        nvigi::Result cancel_and_wait() noexcept {
            std::unique_lock<std::mutex> lock(lifecycle_mutex);
            if (!evaluation_started || worker_stopped)
                return kResultOk;

            cancel_requested.store(true, std::memory_order_release);
            if (!ctx.instance || !ctx.instance->cancelAsyncEvaluation)
                return kResultNoImplementation;

            // Chatterbox guarantees that cancellation returns only after its worker
            // and final callback can no longer access this context.
            const auto result = ctx.instance->cancelAsyncEvaluation(&ctx);
            evaluation_started = false;
            worker_stopped = true;
            stream_done.store(true, std::memory_order_release);
            return result;
        }
    };

    // Inference callback installed on the async execution context. Invoked by NVIGI on a
    // background thread; copies the audio chunk and enqueues it for the polling thread.
    static InferenceExecutionState async_stream_callback(
        const InferenceExecutionContext* ctx,
        InferenceExecutionState state,
        void* data
    ) {
        auto* actx = static_cast<AsyncContext*>(data);
        if (!actx) return state;

        ExecutionState wrapper_state = ExecutionState::Invalid;
        if (state == kInferenceExecutionStateDataPending) wrapper_state = ExecutionState::DataPending;
        else if (state == kInferenceExecutionStateDataPartial) wrapper_state = ExecutionState::DataPartial;
        else if (state == kInferenceExecutionStateDone) wrapper_state = ExecutionState::Done;

        std::vector<int16_t> chunk;
        if (ctx && ctx->outputs) {
            const InferenceDataAudio* audio_data{};
            if (ctx->outputs->findAndValidateSlot(kTTSDataSlotGeneratedAudio, &audio_data) && audio_data) {
                CpuData* cpu_buffer = castTo<CpuData>(audio_data->audio);
                if (cpu_buffer && cpu_buffer->buffer && cpu_buffer->sizeInBytes > 0) {
                    const int16_t* samples = reinterpret_cast<const int16_t*>(cpu_buffer->buffer);
                    size_t num_samples = cpu_buffer->sizeInBytes / sizeof(int16_t);
                    chunk.assign(samples, samples + num_samples);
                }
            }
        }

        if (!chunk.empty() || state == kInferenceExecutionStateDone) {
            std::scoped_lock lock(actx->stream_mutex);
            actx->stream_queue.emplace_back(std::move(chunk), wrapper_state);
        }

        if (state == kInferenceExecutionStateDone) {
            actx->stream_done.store(true);
        } else if (state == kInferenceExecutionStateInvalid) {
            actx->stream_failed.store(true);
            actx->stream_done.store(true);
        }

        if (actx->cancel_requested.load()) {
            return kInferenceExecutionStateCancel;
        }
        return state;
    }

    // Generate speech from text (blocking)
    Result generate(
        std::string_view text,
        std::string_view speaker_json_path,
        const RuntimeConfig& config = {},
        std::function<ExecutionState(const int16_t*, size_t, ExecutionState)> callback = nullptr
    ) {
        if (!callback) {
            return std::unexpected(Error(
                "TTS generate() requires a callback to receive generated audio; "
                "pass a no-op callback explicitly if the audio should be discarded"));
        }

        std::lock_guard<std::mutex> lock(impl_->mutex);

        // Callback implementation
        auto cb = [](const InferenceExecutionContext* ctx, 
                    InferenceExecutionState state, void* data) -> InferenceExecutionState {
            auto* callback = static_cast<std::function<ExecutionState(const int16_t*, size_t, ExecutionState)>*>(data);
            if (callback && ctx && ctx->outputs) {
                const InferenceDataAudio* audio_data{};
                if (ctx->outputs->findAndValidateSlot(kTTSDataSlotGeneratedAudio, &audio_data) && audio_data) {
                    CpuData* cpu_buffer = castTo<CpuData>(audio_data->audio);
                    if (!cpu_buffer || !cpu_buffer->buffer || cpu_buffer->sizeInBytes == 0) {
                        return state;
                    }
                    if (cpu_buffer->sizeInBytes % sizeof(int16_t) != 0) {
                        return kInferenceExecutionStateInvalid;
                    }
                    const int16_t* samples = reinterpret_cast<const int16_t*>(cpu_buffer->buffer);
                    size_t num_samples = cpu_buffer->sizeInBytes / sizeof(int16_t);
                    
                    // Convert internal state to wrapper enum
                    ExecutionState wrapper_state = ExecutionState::Invalid;
                    if (state == kInferenceExecutionStateDataPending) {
                        wrapper_state = ExecutionState::DataPending;
                    } else if (state == kInferenceExecutionStateDataPartial) {
                        wrapper_state = ExecutionState::DataPartial;
                    } else if (state == kInferenceExecutionStateDone) {
                        wrapper_state = ExecutionState::Done;
                    }
                    
                    // Call user callback and convert result back
                    ExecutionState result = (*callback)(samples, num_samples, wrapper_state);
                    if (result == ExecutionState::Cancel) {
                        return kInferenceExecutionStateCancel;
                    } else if (result == ExecutionState::Invalid) {
                        return kInferenceExecutionStateInvalid;
                    }
                }
            }
            return state;
        };

        InferenceExecutionContext ctx{};
        std::string speaker_json(speaker_json_path);
        std::string language_str(config.language);
        TTSChatterboxRuntimeParameters runtime{};
        runtime.max_new_tokens = config.max_new_tokens;
        runtime.temperature = config.temperature;
        runtime.maxWordsPerChunk = config.max_words_per_chunk;
        runtime.modelType = config.model_type;
        runtime.cfg_weight = config.cfg_weight;
        runtime.gpu_device = config.gpu_device;
        runtime.n_gpu_layers = config.n_gpu_layers;
        runtime.speaker_json_path = speaker_json.c_str();
        runtime.language_id = (config.model_type == TTSChatterboxModelType::eMultilingual && !language_str.empty())
            ? language_str.c_str() : nullptr;

        ctx.runtimeParameters = runtime;
        ctx.instance = impl_->instance;

        // Setup input data (single text slot; speaker comes from runtime params)
        InferenceDataTextSTLHelper text_data(text.data());

        std::vector<InferenceDataSlot> slots = {
            {kTTSDataSlotPrompt, text_data}
        };
        InferenceDataSlotArray inputs{slots.size(), slots.data()};
        ctx.inputs = &inputs;

        ctx.callback = cb;
        ctx.callbackUserData = &callback;

        auto result = impl_->instance->evaluate(&ctx);
        if (result != kResultOk) {
            return std::unexpected(Error("Speech generation failed"));
        }

        return {};
    }

    // Polling-based async handle for non-blocking operations
    class AsyncOperation {
    public:
        enum class State {
            Pending,      // Not started yet
            Running,      // Currently executing
            HasResults,   // Has new audio/results available
            Completed,    // Successfully finished
            Failed        // Error occurred
        };

        // Check current state (non-blocking)
        State get_state() const {
            if (!context_) return State::Failed;
            if (is_failed_) return State::Failed;
            if (is_complete_) return State::Completed;

            {
                std::scoped_lock lock(context_->stream_mutex);
                if (!context_->stream_queue.empty()) return State::HasResults;
            }
            if (context_->stream_failed.load()) return State::Failed;
            if (context_->stream_done.load()) return State::Completed;
            return first_poll_ ? State::Pending : State::Running;
        }

        // Result returned from try_get_results
        struct Result {
            std::vector<int16_t> audio;     // Audio samples (PCM 16-bit)
            ExecutionState state;           // Current inference state
        };

        // Try to get available results without blocking
        std::optional<Result> try_get_results() {
            if (!context_ || is_complete_) return std::nullopt;

            first_poll_ = false;

            std::vector<int16_t> audio;
            ExecutionState wrapper_state = ExecutionState::Invalid;
            bool have_chunk = false;
            {
                std::scoped_lock lock(context_->stream_mutex);
                if (!context_->stream_queue.empty()) {
                    audio = std::move(context_->stream_queue.front().first);
                    wrapper_state = context_->stream_queue.front().second;
                    context_->stream_queue.pop_front();
                    have_chunk = true;
                }
            }

            if (!have_chunk) {
                // Nothing queued: surface a terminal state once the background job ends.
                if (context_->stream_failed.load()) {
                    is_failed_ = true;
                    is_complete_ = true;
                    return Result{ {}, ExecutionState::Invalid };
                }
                if (context_->stream_done.load()) {
                    is_complete_ = true;
                    return Result{ {}, ExecutionState::Done };
                }
                return std::nullopt; // No results yet
            }

            // Accumulate audio
            if (audio_buffer_ && !audio.empty()) {
                audio_buffer_->insert(audio_buffer_->end(), audio.begin(), audio.end());
            }

            if (wrapper_state == ExecutionState::Done) {
                is_complete_ = true;
            } else if (wrapper_state == ExecutionState::Invalid) {
                is_failed_ = true;
                is_complete_ = true;
            }

            // Handle cancellation requested while results were already queued.
            if (cancel_requested_) {
                wrapper_state = ExecutionState::Cancel;
                is_complete_ = true;
                cancel_requested_ = false;
            }

            return Result{ std::move(audio), wrapper_state };
        }

        ~AsyncOperation() noexcept {
            release();
        }

        // Request cancellation and block until the plugin can no longer use the
        // execution context or callback user data.
        void cancel() {
            auto context = context_;
            if (!context)
                return;

            context->cancel_requested.store(true, std::memory_order_release);
            cancel_requested_.store(true);
            const auto result = context->cancel_and_wait();
            cancel_requested_.store(false);
            is_complete_.store(true);
            is_failed_.store(result != kResultOk);
        }

        // Check if operation is complete
        bool is_complete() const { 
            return is_complete_ || is_failed_; 
        }

        // Check if operation failed
        bool is_failed() const { 
            return is_failed_; 
        }

        // Get full accumulated audio so far
        const std::vector<int16_t>& get_accumulated_audio() const {
            static const std::vector<int16_t> empty;
            return audio_buffer_ ? *audio_buffer_ : empty;
        }

        // Move accumulated audio out
        std::vector<int16_t> take_audio() {
            if (audio_buffer_) {
                return std::move(*audio_buffer_);
            }
            return {};
        }

        // Reset/clear the operation
        void reset() noexcept {
            release();
            is_complete_.store(true);
            is_failed_.store(false);
            first_poll_.store(false);
            cancel_requested_.store(false);
        }

        // Move constructor (public for std::expected compatibility)
        AsyncOperation(AsyncOperation&& other) noexcept
            : context_(std::move(other.context_))
            , audio_buffer_(std::move(other.audio_buffer_))
            , is_complete_(other.is_complete_.load())
            , is_failed_(other.is_failed_.load())
            , first_poll_(other.first_poll_.load())
            , cancel_requested_(other.cancel_requested_.load())
        {
            other.is_complete_.store(true);
            other.is_failed_.store(false);
            other.first_poll_.store(false);
            other.cancel_requested_.store(false);
        }
        
        // Move assignment (public for std::expected compatibility)
        AsyncOperation& operator=(AsyncOperation&& other) noexcept {
            if (this != &other) {
                release();
                context_ = std::move(other.context_);
                audio_buffer_ = std::move(other.audio_buffer_);
                is_complete_.store(other.is_complete_.load());
                is_failed_.store(other.is_failed_.load());
                first_poll_.store(other.first_poll_.load());
                cancel_requested_.store(other.cancel_requested_.load());

                other.is_complete_.store(true);
                other.is_failed_.store(false);
                other.first_poll_.store(false);
                other.cancel_requested_.store(false);
            }
            return *this;
        }

        // Delete copy operations
        AsyncOperation(const AsyncOperation&) = delete;
        AsyncOperation& operator=(const AsyncOperation&) = delete;

    private:
        friend class Instance;

        void release() noexcept {
            auto context = std::move(context_);
            if (context) {
                context->cancel_requested.store(true, std::memory_order_release);
                (void)context->cancel_and_wait();
            }
            audio_buffer_.reset();
        }
        
        AsyncOperation(
            std::shared_ptr<AsyncContext> context,
            std::shared_ptr<std::vector<int16_t>> audio_buffer
        ) : context_(std::move(context))
          , audio_buffer_(std::move(audio_buffer))
          , is_complete_(false)
          , is_failed_(false)
          , first_poll_(true)
          , cancel_requested_(false)
        {}

        std::shared_ptr<AsyncContext> context_;
        std::shared_ptr<std::vector<int16_t>> audio_buffer_;
        std::atomic<bool> is_complete_;
        std::atomic<bool> is_failed_;
        std::atomic<bool> first_poll_;
        std::atomic<bool> cancel_requested_;
    };

    // Generate speech asynchronously (non-blocking)
    std::expected<AsyncOperation, Error> generate_async(
        std::string_view text,
        std::string_view speaker_json_path,
        const RuntimeConfig& config = {}
    ) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (!impl_->instance || !impl_->instance->cancelAsyncEvaluation) {
            return std::unexpected(Error(
                "TTS async generation requires blocking cancelAsyncEvaluation support"));
        }
        
        // Create async context
        auto context = std::make_shared<AsyncContext>();
        context->owner = impl_;
        auto audio_buffer = std::make_shared<std::vector<int16_t>>();
        
        // Store copies of input data
        context->text_copy = std::string(text);
        context->speaker_json_copy = std::string(speaker_json_path);
        context->language_copy = std::string(config.language);
        
        // Setup runtime parameters
        context->runtime_params.max_new_tokens = config.max_new_tokens;
        context->runtime_params.temperature = config.temperature;
        context->runtime_params.maxWordsPerChunk = config.max_words_per_chunk;
        context->runtime_params.modelType = config.model_type;
        context->runtime_params.cfg_weight = config.cfg_weight;
        context->runtime_params.gpu_device = config.gpu_device;
        context->runtime_params.n_gpu_layers = config.n_gpu_layers;
        context->runtime_params.speaker_json_path = context->speaker_json_copy.c_str();
        context->runtime_params.language_id = (config.model_type == TTSChatterboxModelType::eMultilingual && !context->language_copy.empty())
            ? context->language_copy.c_str() : nullptr;
        
        context->ctx.runtimeParameters = context->runtime_params;
        context->ctx.instance = context->owner->instance;

        // Chatterbox delivers audio chunks through the callback (it has no polled interface).
        // Install our bridging callback so chunks are buffered for non-blocking polling.
        context->ctx.callback = &Instance::async_stream_callback;
        context->ctx.callbackUserData = context.get();

        context->end_stream_copy = std::string(END_PROMPT_ASYNC);

        // Setup input data (single text slot; speaker comes from runtime params)
        context->cpu_data.reserve(2);
        context->slot_data.reserve(2);
        context->cpu_data.emplace_back(context->text_copy.size() + 1, context->text_copy.data());
        context->slot_data.emplace_back(context->cpu_data.back());
        context->cpu_data.emplace_back(context->end_stream_copy.size() + 1, context->end_stream_copy.data());
        context->slot_data.emplace_back(context->cpu_data.back());

        context->slots = {
            {kTTSDataSlotPrompt, context->slot_data[0]}
        };
        context->inputs = { context->slots.size(), context->slots.data() };
        context->ctx.inputs = &context->inputs;
        
        // Start async evaluation with the text
        auto result = context->owner->instance->evaluateAsync(&context->ctx);
        if (result != kResultOk) {
            return std::unexpected(Error("Failed to start async speech generation"));
        }
        context->mark_started();
        
        // Send END_PROMPT_ASYNC to signal end of stream
        context->slots[0] = {kTTSDataSlotPrompt, context->slot_data[1] };
        
        result = context->owner->instance->evaluateAsync(&context->ctx);
        if (result != kResultOk) {
            context->cancel_requested.store(true, std::memory_order_release);
            const auto cleanupResult = context->cancel_and_wait();
            if (cleanupResult != kResultOk) {
                return std::unexpected(Error(
                    "Failed to send END_PROMPT_ASYNC marker; async cancellation also reported an error"));
            }
            return std::unexpected(Error("Failed to send END_PROMPT_ASYNC marker"));
        }
        
        return AsyncOperation(context, audio_buffer);
    }

    // Get list of supported languages
    const std::vector<std::string>& get_supported_languages() const {
        return impl_->supported_languages;
    }

private:
    Instance() = default;
    std::shared_ptr<Impl> impl_;
};

} // namespace nvigi::tts

