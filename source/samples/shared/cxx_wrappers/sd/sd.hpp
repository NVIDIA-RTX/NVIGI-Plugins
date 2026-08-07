// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#pragma once

#include <string>
#include <string_view>
#include <vector>
#include <memory>
#include <expected>
#include <source_location>
#include <format>
#include <mutex>
#include <cstdint>
#include <atomic>
#include <optional>
#include <functional>
#include <thread>

// NVIGI core headers
#include <nvigi.h>
#include <nvigi_struct.h>
#include <nvigi_types.h>
#include <nvigi_sd.h>
#include "../d3d12.hpp"
#include "../vulkan.hpp"

namespace nvigi::sd {

class Error {
public:
    Error(std::string msg) : message_(std::move(msg)) {}
    const std::string& what() const { return message_; }
private:
    std::string message_;
};

using Result = std::expected<void, Error>;

struct Image {
    std::vector<uint8_t> data;
    int width = 0;
    int height = 0;
    int channels = 3;

    bool empty() const { return data.empty(); }
    size_t size_bytes() const { return data.size(); }
};

struct GenerationResult {
    Image image;
    Image roughness;
    Image metallic;

    bool has_material_maps() const { return !roughness.empty() && !metallic.empty(); }
};

inline bool copy_image_from_outputs(const InferenceDataSlotArray* outputs, const char* slot_name, Image& output) {
    if (!outputs || !slot_name) {
        return false;
    }

    const InferenceDataImage* img = nullptr;
    if (!outputs->findAndValidateSlot(slot_name, &img) || !img) {
        return false;
    }

    auto cpu = castTo<CpuData>(img->bytes);
    if (!cpu || !cpu->buffer || img->w <= 0 || img->h <= 0 || img->c <= 0) {
        return false;
    }

    size_t sz = static_cast<size_t>(img->w) * img->h * img->c;
    if (cpu->sizeInBytes < sz) {
        return false;
    }
    output.width = img->w;
    output.height = img->h;
    output.channels = img->c;
    output.data.resize(sz);
    memcpy(output.data.data(), cpu->buffer, sz);
    return true;
}

inline Error make_generation_error(std::string_view mode, nvigi::Result result, bool got_result) {
    if (result != kResultOk) {
        return Error(std::format("SD {} generation failed (evaluate returned 0x{:08x})",
                                 mode,
                                 static_cast<uint32_t>(result)));
    }

    if (!got_result) {
        if (mode == "material-map") {
            return Error("SD material-map generation failed (no roughness/metallic maps returned)");
        }
        return Error(std::format("SD {} generation failed (no output image returned)", mode));
    }

    return Error(std::format("SD {} generation failed", mode));
}

struct ModelConfig {
    std::string_view guid;
    std::string_view model_path;
    int32_t width{SDCreationParameters{}.width};
    int32_t height{SDCreationParameters{}.height};
    int32_t num_threads{SDCreationParameters{}.nThreads};
    size_t vram_budget_mb{8500};
    bool flash_attention{SDCreationParameters{}.flashAttention};
    std::string max_vram;
    std::string backend_spec;
    std::string params_backend_spec;
    bool stream_layers{SDCreationParameters{}.streamLayers};
    bool eager_load{SDCreationParameters{}.eagerLoad};
    bool enable_mmap{SDCreationParameters{}.enableMmap};
    SDVaeTilingParameters vae_tiling{SDCreationParameters{}.vaeTiling};
    std::string extra_tiling_args;

    ModelConfig& set_resolution(int32_t w, int32_t h) { width = w; height = h; return *this; }
    ModelConfig& set_threads(int32_t t) { num_threads = t; return *this; }
    ModelConfig& set_vram(size_t mb) { vram_budget_mb = mb; return *this; }
    ModelConfig& set_flash_attention(bool v) { flash_attention = v; return *this; }
    ModelConfig& set_max_vram(std::string spec) { max_vram = std::move(spec); return *this; }
    ModelConfig& set_backend_spec(std::string spec) { backend_spec = std::move(spec); return *this; }
    ModelConfig& set_params_backend_spec(std::string spec) { params_backend_spec = std::move(spec); return *this; }
    ModelConfig& set_stream_layers(bool v) { stream_layers = v; return *this; }
    ModelConfig& set_eager_load(bool v) { eager_load = v; return *this; }
    ModelConfig& set_enable_mmap(bool v) { enable_mmap = v; return *this; }
    ModelConfig& set_vae_tiling(const SDVaeTilingParameters& v) {
        vae_tiling = v;
        extra_tiling_args = v.extraTilingArgs ? v.extraTilingArgs : "";
        vae_tiling.extraTilingArgs = nullptr;
        return *this;
    }
    ModelConfig& set_extra_tiling_args(std::string args) {
        extra_tiling_args = std::move(args);
        vae_tiling.extraTilingArgs = nullptr;
        return *this;
    }
    const char* get_extra_tiling_args() const {
        return extra_tiling_args.empty() ? vae_tiling.extraTilingArgs : extra_tiling_args.c_str();
    }
};

struct RuntimeConfig {
    float strength{SDRuntimeParameters{}.strength};
    int32_t steps{SDRuntimeParameters{}.steps};
    float cfg_scale{SDRuntimeParameters{}.cfgScale};
    int64_t seed{SDRuntimeParameters{}.seed};
    int32_t clip_skip{SDRuntimeParameters{}.clipSkip};
    SDSampleMethod sample_method{SDRuntimeParameters{}.sampleMethod};
    SDScheduler scheduler{SDRuntimeParameters{}.scheduler};
    int32_t batch_count{SDRuntimeParameters{}.batchCount};

    RuntimeConfig& set_strength(float v) { strength = v; return *this; }
    RuntimeConfig& set_steps(int32_t v) { steps = v; return *this; }
    RuntimeConfig& set_cfg_scale(float v) { cfg_scale = v; return *this; }
    RuntimeConfig& set_seed(int64_t v) { seed = v; return *this; }
    RuntimeConfig& set_clip_skip(int32_t v) { clip_skip = v; return *this; }
    RuntimeConfig& set_sample_method(SDSampleMethod v) { sample_method = v; return *this; }
    RuntimeConfig& set_scheduler(SDScheduler v) { scheduler = v; return *this; }
};

enum class Backend { eCUDA, eVulkan, eD3D12 };

inline nvigi::PluginID getPluginId(Backend backend) {
    switch (backend) {
        case Backend::eVulkan: return nvigi::plugin::sd::ggml::vulkan::kId;
        case Backend::eD3D12:  return nvigi::plugin::sd::ggml::d3d12::kId;
        case Backend::eCUDA:
        default:               return nvigi::plugin::sd::ggml::cuda::kId;
    }
}

inline nvigi::PluginID backend_to_plugin_id(std::string_view backend) {
    if (backend == "cuda")   return nvigi::plugin::sd::ggml::cuda::kId;
    if (backend == "d3d12")  return nvigi::plugin::sd::ggml::d3d12::kId;
    if (backend == "vulkan") return nvigi::plugin::sd::ggml::vulkan::kId;
    return nvigi::PluginID{};
}

inline bool is_valid_backend(std::string_view backend) {
    return backend == "cuda" || backend == "d3d12" || backend == "vulkan";
}

inline Backend backend_from_string(std::string_view backend) {
    if (backend == "d3d12")  return Backend::eD3D12;
    if (backend == "vulkan") return Backend::eVulkan;
    return Backend::eCUDA;
}

class Instance {
public:
    struct AsyncContext;

    struct InterfaceManager {
        static inline InferenceInterface* isd{nullptr};
        static inline IPolledInferenceInterface* ipolled{nullptr};
        static inline std::mutex mutex;
        static inline size_t reference_count{0};
        static inline Backend current_backend{Backend::eCUDA};
        static inline nvigi::PluginID current_plugin_id{};
        static inline PFun_nvigiLoadInterface* current_loader{nullptr};
        static inline PFun_nvigiUnloadInterface* current_unloader{nullptr};

        static std::expected<void, Error> acquire(
            Backend backend,
            PFun_nvigiLoadInterface* loader,
            PFun_nvigiUnloadInterface* unloader,
            std::source_location loc
        ) {
            if (!loader || !unloader) {
                return std::unexpected(Error("SD interface loader and unloader must both be provided"));
            }

            const auto plugin_id = getPluginId(backend);
            std::lock_guard<std::mutex> lock(mutex);

            if (reference_count != 0) {
                if (current_backend != backend) {
                    return std::unexpected(Error(
                        "Cannot switch SD backend while instances or async operations still exist"
                    ));
                }
                if (current_loader != loader || current_unloader != unloader) {
                    return std::unexpected(Error(
                        "SD backend is already loaded through a different NVIGI interface provider"
                    ));
                }
                ++reference_count;
                return {};
            }

            InferenceInterface* loaded_isd = nullptr;
            IPolledInferenceInterface* loaded_ipolled = nullptr;
            nvigi::Result result = nvigiGetInterfaceDynamic(plugin_id, &loaded_isd, loader);

            if (result != kResultOk || !loaded_isd) {
                return std::unexpected(Error(
                    std::format("Failed to get SD interface at {}:{}", loc.file_name(), loc.line())
                ));
            }

            result = nvigiGetInterfaceDynamic(plugin_id, &loaded_ipolled, loader);

            if (result != kResultOk || !loaded_ipolled) {
                unloader(plugin_id, loaded_isd);
                return std::unexpected(Error(
                    std::format("Failed to get SD polled interface at {}:{}", loc.file_name(), loc.line())
                ));
            }

            isd = loaded_isd;
            ipolled = loaded_ipolled;
            current_backend = backend;
            current_plugin_id = plugin_id;
            current_loader = loader;
            current_unloader = unloader;
            reference_count = 1;
            return {};
        }

        static void release() noexcept {
            std::lock_guard<std::mutex> lock(mutex);
            if (reference_count == 0 || --reference_count != 0) {
                return;
            }

            if (ipolled) {
                current_unloader(current_plugin_id, ipolled);
            }
            if (isd) {
                current_unloader(current_plugin_id, isd);
            }

            isd = nullptr;
            ipolled = nullptr;
            current_plugin_id = {};
            current_loader = nullptr;
            current_unloader = nullptr;
        }
    };

    struct Impl {
        InferenceInstance* instance{nullptr};
        std::shared_ptr<AsyncContext> active_context;
        std::mutex mutex;
        bool owns_interface_reference{false};

        ~Impl();
    };

    static std::expected<std::unique_ptr<Instance>, Error> create(
        const ModelConfig& config,
        const nvigi::d3d12::D3D12Config& d3d12_config = {},
        const nvigi::vulkan::VulkanConfig& vulkan_config = {},
        PFun_nvigiLoadInterface* loader = nullptr,
        PFun_nvigiUnloadInterface* unloader = nullptr,
        Backend backend = Backend::eCUDA,
        std::source_location loc = std::source_location::current()
    ) {
        auto instance = std::unique_ptr<Instance>(new Instance());
        instance->impl_ = std::make_shared<Impl>();

        auto interface_result = InterfaceManager::acquire(backend, loader, unloader, loc);
        if (!interface_result) {
            return std::unexpected(interface_result.error());
        }
        instance->impl_->owns_interface_reference = true;

        CommonCreationParameters common{};
        common.utf8PathToModels = config.model_path.data();
        common.modelGUID = config.guid.data();
        common.vramBudgetMB = static_cast<uint32_t>(config.vram_budget_mb);
        common.numThreads = config.num_threads;

        SDCreationParameters sd_params{};
        sd_params.width = config.width;
        sd_params.height = config.height;
        sd_params.nThreads = config.num_threads;
        sd_params.flashAttention = config.flash_attention;
        sd_params.maxVRAM = config.max_vram.empty() ? nullptr : config.max_vram.c_str();
        sd_params.backend = config.backend_spec.empty() ? nullptr : config.backend_spec.c_str();
        sd_params.paramsBackend = config.params_backend_spec.empty() ? nullptr : config.params_backend_spec.c_str();
        sd_params.streamLayers = config.stream_layers;
        sd_params.eagerLoad = config.eager_load;
        sd_params.enableMmap = config.enable_mmap;
        sd_params.vaeTiling = config.vae_tiling;
        sd_params.vaeTiling.extraTilingArgs = config.get_extra_tiling_args();

        D3D12Parameters d3d12params{};
        VulkanParameters vkparams{};

        sd_params.chain(common);
        common.chain(d3d12params);
        d3d12params.chain(vkparams);

        d3d12params.device = d3d12_config.device;
        d3d12params.queue = d3d12_config.direct_queue;
        d3d12params.queueCompute = d3d12_config.compute_queue;
        d3d12params.queueCopy = d3d12_config.transfer_queue;
        d3d12params.createCommittedResourceCallback = d3d12_config.create_committed_resource_callback;
        d3d12params.destroyResourceCallback = d3d12_config.destroy_resource_callback;
        d3d12params.createCommitResourceUserContext = d3d12_config.create_resource_user_context;
        d3d12params.destroyResourceUserContext = d3d12_config.destroy_resource_user_context;

        vkparams.instance = vulkan_config.instance;
        vkparams.physicalDevice = vulkan_config.physical_device;
        vkparams.device = vulkan_config.device;
        vkparams.queueCompute = vulkan_config.compute_queue;
        vkparams.queueTransfer = vulkan_config.transfer_queue;
        vkparams.allocateMemoryCallback = vulkan_config.allocate_memory_callback;
        vkparams.freeMemoryCallback = vulkan_config.free_memory_callback;

        auto creation_result = InterfaceManager::isd->createInstance(
            sd_params, &instance->impl_->instance
        );

        if (creation_result != kResultOk || !instance->impl_->instance) {
            instance->impl_.reset();
            return std::unexpected(Error(
                std::format("Failed to create SD instance at {}:{}", loc.file_name(), loc.line())
            ));
        }

        return instance;
    }

    ~Instance() = default;

    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;

    // Synchronous image generation (img2img)
    std::expected<Image, Error> generate(
        const Image& input_image,
        std::string_view prompt,
        const RuntimeConfig& config = {},
        std::string_view negative_prompt = {}
    ) {
        auto result = generate_images(input_image, prompt, config, negative_prompt);
        if (!result.has_value()) {
            return std::unexpected(result.error());
        }
        return std::move(result->image);
    }

    std::expected<GenerationResult, Error> generate_images(
        const Image& input_image,
        std::string_view prompt,
        const RuntimeConfig& config = {},
        std::string_view negative_prompt = {}
    ) {
        std::lock_guard<std::mutex> lock(impl_->mutex);

        CpuData input_cpu(input_image.size_bytes(), static_cast<const void*>(input_image.data.data()));
        InferenceDataImage input_img{};
        input_img.bytes = input_cpu;
        input_img.w = input_image.width;
        input_img.h = input_image.height;
        input_img.c = input_image.channels;

        std::string prompt_copy(prompt);
        CpuData prompt_cpu(prompt_copy.size() + 1, prompt_copy.c_str());
        InferenceDataText prompt_data(prompt_cpu);

        std::vector<InferenceDataSlot> slots = {
            {kSDDataSlotInputImage, input_img},
            {kSDDataSlotPrompt, prompt_data}
        };

        std::string neg_copy;
        if (!negative_prompt.empty()) {
            neg_copy = std::string(negative_prompt);
            CpuData neg_cpu(neg_copy.size() + 1, neg_copy.c_str());
            InferenceDataText neg_data(neg_cpu);
            slots.push_back({kSDDataSlotNegativePrompt, neg_data});
        }

        InferenceDataSlotArray inputs(slots.size(), slots.data());

        SDRuntimeParameters runtime{};
        runtime.strength = config.strength;
        runtime.steps = config.steps;
        runtime.cfgScale = config.cfg_scale;
        runtime.seed = config.seed;
        runtime.clipSkip = config.clip_skip;
        runtime.sampleMethod = config.sample_method;
        runtime.scheduler = config.scheduler;
        runtime.batchCount = config.batch_count;

        GenerationResult output;
        bool got_result = false;

        struct CbCtx { GenerationResult* out; bool* ok; };
        CbCtx cb_ctx{&output, &got_result};

        auto callback = [](const InferenceExecutionContext* ctx,
                           InferenceExecutionState state, void* ud) -> InferenceExecutionState {
            auto* c = static_cast<CbCtx*>(ud);
            if (state == kInferenceExecutionStateDone && ctx->outputs) {
                *c->ok = copy_image_from_outputs(ctx->outputs, kSDDataSlotOutputImage, c->out->image);
                copy_image_from_outputs(ctx->outputs, kSDDataSlotOutputRoughnessImage, c->out->roughness);
                copy_image_from_outputs(ctx->outputs, kSDDataSlotOutputMetallicImage, c->out->metallic);
            }
            return state;
        };

        InferenceExecutionContext exec{};
        exec.instance = impl_->instance;
        exec.inputs = &inputs;
        exec.runtimeParameters = runtime;
        exec.callback = callback;
        exec.callbackUserData = &cb_ctx;

        auto result = impl_->instance->evaluate(&exec);
        if (result != kResultOk || !got_result) {
            return std::unexpected(make_generation_error("img2img", result, got_result));
        }

        return output;
    }

    // Synchronous text-to-image generation (txt2img - no input image)
    std::expected<Image, Error> generate(
        std::string_view prompt,
        const RuntimeConfig& config = {},
        std::string_view negative_prompt = {}
    ) {
        auto result = generate_images(prompt, config, negative_prompt);
        if (!result.has_value()) {
            return std::unexpected(result.error());
        }
        return std::move(result->image);
    }

    std::expected<GenerationResult, Error> generate_images(
        std::string_view prompt,
        const RuntimeConfig& config = {},
        std::string_view negative_prompt = {}
    ) {
        std::lock_guard<std::mutex> lock(impl_->mutex);

        std::string prompt_copy(prompt);
        CpuData prompt_cpu(prompt_copy.size() + 1, prompt_copy.c_str());
        InferenceDataText prompt_data(prompt_cpu);

        std::vector<InferenceDataSlot> slots = {
            {kSDDataSlotPrompt, prompt_data}
        };

        std::string neg_copy;
        if (!negative_prompt.empty()) {
            neg_copy = std::string(negative_prompt);
            CpuData neg_cpu(neg_copy.size() + 1, neg_copy.c_str());
            InferenceDataText neg_data(neg_cpu);
            slots.push_back({kSDDataSlotNegativePrompt, neg_data});
        }

        InferenceDataSlotArray inputs(slots.size(), slots.data());

        SDRuntimeParameters runtime{};
        runtime.steps = config.steps;
        runtime.cfgScale = config.cfg_scale;
        runtime.seed = config.seed;
        runtime.clipSkip = config.clip_skip;
        runtime.sampleMethod = config.sample_method;
        runtime.scheduler = config.scheduler;
        runtime.batchCount = config.batch_count;

        GenerationResult output;
        bool got_result = false;

        struct CbCtx { GenerationResult* out; bool* ok; };
        CbCtx cb_ctx{&output, &got_result};

        auto callback = [](const InferenceExecutionContext* ctx,
                           InferenceExecutionState state, void* ud) -> InferenceExecutionState {
            auto* c = static_cast<CbCtx*>(ud);
            if (state == kInferenceExecutionStateDone && ctx->outputs) {
                *c->ok = copy_image_from_outputs(ctx->outputs, kSDDataSlotOutputImage, c->out->image);
                copy_image_from_outputs(ctx->outputs, kSDDataSlotOutputRoughnessImage, c->out->roughness);
                copy_image_from_outputs(ctx->outputs, kSDDataSlotOutputMetallicImage, c->out->metallic);
            }
            return state;
        };

        InferenceExecutionContext exec{};
        exec.instance = impl_->instance;
        exec.inputs = &inputs;
        exec.runtimeParameters = runtime;
        exec.callback = callback;
        exec.callbackUserData = &cb_ctx;

        auto result = impl_->instance->evaluate(&exec);
        if (result != kResultOk || !got_result) {
            return std::unexpected(make_generation_error("txt2img", result, got_result));
        }

        return output;
    }

    std::expected<GenerationResult, Error> generate_material_maps(const Image& input_image) {
        RuntimeConfig config{};
        return generate_material_maps(input_image, config);
    }

    std::expected<GenerationResult, Error> generate_material_maps(
        const Image& input_image,
        const RuntimeConfig& config
    ) {
        std::lock_guard<std::mutex> lock(impl_->mutex);

        CpuData input_cpu(input_image.size_bytes(), static_cast<const void*>(input_image.data.data()));
        InferenceDataImage input_img{};
        input_img.bytes = input_cpu;
        input_img.w = input_image.width;
        input_img.h = input_image.height;
        input_img.c = input_image.channels;

        std::vector<InferenceDataSlot> slots = {
            {kSDDataSlotInputImage, input_img}
        };
        InferenceDataSlotArray inputs(slots.size(), slots.data());

        SDRuntimeParameters runtime{};
        runtime.steps = config.steps;
        runtime.seed = config.seed;
        // Pass these through so the plugin can diagnose unsupported Marigold overrides.
        runtime.sampleMethod = config.sample_method;
        runtime.scheduler = config.scheduler;

        GenerationResult output;
        bool got_maps = false;

        struct CbCtx { GenerationResult* out; bool* ok; };
        CbCtx cb_ctx{&output, &got_maps};

        auto callback = [](const InferenceExecutionContext* ctx,
                           InferenceExecutionState state, void* ud) -> InferenceExecutionState {
            auto* c = static_cast<CbCtx*>(ud);
            if (state == kInferenceExecutionStateDone && ctx->outputs) {
                copy_image_from_outputs(ctx->outputs, kSDDataSlotOutputImage, c->out->image);
                const bool got_roughness = copy_image_from_outputs(ctx->outputs, kSDDataSlotOutputRoughnessImage, c->out->roughness);
                const bool got_metallic = copy_image_from_outputs(ctx->outputs, kSDDataSlotOutputMetallicImage, c->out->metallic);
                *c->ok = got_roughness && got_metallic;
            }
            return state;
        };

        InferenceExecutionContext exec{};
        exec.instance = impl_->instance;
        exec.inputs = &inputs;
        exec.runtimeParameters = runtime;
        exec.callback = callback;
        exec.callbackUserData = &cb_ctx;

        auto result = impl_->instance->evaluate(&exec);
        if (result != kResultOk || !got_maps) {
            return std::unexpected(make_generation_error("material-map", result, got_maps));
        }

        return output;
    }

    // Async context holds all data alive for the duration of an async operation
    struct AsyncContext {
        InferenceExecutionContext exec_ctx;
        InferenceDataSlotArray inputs;
        std::vector<InferenceDataSlot> slots;
        std::vector<uint8_t> owned_image_data;
        CpuData input_cpu;
        InferenceDataImage input_img;
        std::string prompt_copy;
        CpuData prompt_cpu;
        InferenceDataText prompt_data;
        std::string neg_copy;
        CpuData neg_cpu;
        InferenceDataText neg_data;
        SDRuntimeParameters runtime;
    };

    // Polling-based async handle for non-blocking generation
    class AsyncOperation {
    public:
        ~AsyncOperation() { cleanup(); }

        bool is_complete() const { return is_complete_.load() || is_failed_.load(); }
        bool is_failed() const { return is_failed_.load(); }

        // Poll for result. Returns the output image once done.
        std::optional<Image> try_get_result() {
            if (!context_ || !owner_ || is_complete()) return std::nullopt;

            std::lock_guard<std::mutex> lock(owner_->mutex);
            if (owner_->active_context != context_) {
                is_failed_.store(true);
                return std::nullopt;
            }

            auto* ipolled = InterfaceManager::ipolled;
            InferenceExecutionState exec_state = kInferenceExecutionStateInvalid;
            auto result = ipolled->getResults(&context_->exec_ctx, false, &exec_state);

            if (result == kResultNotReady) {
                return std::nullopt;
            }

            if (result != kResultOk) {
                is_failed_.store(true);
                return std::nullopt;
            }

            Image output;
            const bool got_image = context_->exec_ctx.outputs &&
                copy_image_from_outputs(context_->exec_ctx.outputs, kSDDataSlotOutputImage, output);

            ipolled->releaseResults(&context_->exec_ctx, exec_state);

            if (exec_state == kInferenceExecutionStateDone) {
                is_complete_.store(true);
                owner_->active_context.reset();
                if (got_image) return output;
            } else if (exec_state == kInferenceExecutionStateCancel) {
                is_complete_.store(true);
                owner_->active_context.reset();
            } else if (exec_state == kInferenceExecutionStateInvalid) {
                is_failed_.store(true);
                owner_->active_context.reset();
            }

            return std::nullopt;
        }

        AsyncOperation(AsyncOperation&& other) noexcept
            : context_(std::move(other.context_))
            , owner_(std::move(other.owner_))
            , is_complete_(other.is_complete_.load())
            , is_failed_(other.is_failed_.load())
        {}

        AsyncOperation& operator=(AsyncOperation&& other) noexcept {
            if (this != &other) {
                cleanup();
                context_ = std::move(other.context_);
                owner_ = std::move(other.owner_);
                is_complete_.store(other.is_complete_.load());
                is_failed_.store(other.is_failed_.load());
            }
            return *this;
        }

        AsyncOperation(const AsyncOperation&) = delete;
        AsyncOperation& operator=(const AsyncOperation&) = delete;

    private:
        friend class Instance;

        AsyncOperation(
            std::shared_ptr<Impl> owner,
            std::shared_ptr<AsyncContext> context
        ) : context_(std::move(context))
          , owner_(std::move(owner))
          , is_complete_(false)
          , is_failed_(false)
        {}

        void cleanup() noexcept {
            if (!context_ || !owner_) return;

            std::lock_guard<std::mutex> lock(owner_->mutex);
            if (owner_->active_context != context_) return;

            nvigi::Result result = kResultNoImplementation;
            if (owner_->instance && owner_->instance->cancelAsyncEvaluation) {
                result = owner_->instance->cancelAsyncEvaluation(&context_->exec_ctx);
            }

            if (result != kResultTimedOut) {
                owner_->active_context.reset();
            }
        }

        // Keep context declared before owner so Impl is destroyed first and can
        // finish/cancel inference while execution-context memory is still alive.
        std::shared_ptr<AsyncContext> context_;
        std::shared_ptr<Impl> owner_;
        std::atomic<bool> is_complete_;
        std::atomic<bool> is_failed_;
    };

    // Asynchronous image generation (img2img) - returns immediately with an AsyncOperation to poll
    std::expected<AsyncOperation, Error> generate_async(
        const Image& input_image,
        std::string_view prompt,
        const RuntimeConfig& config = {},
        std::string_view negative_prompt = {}
    ) {
        std::lock_guard<std::mutex> lock(impl_->mutex);

        if (impl_->active_context) {
            return std::unexpected(Error("An async SD generation is already running"));
        }

        auto context = std::make_shared<AsyncContext>();

        context->owned_image_data = input_image.data;
        context->input_cpu = CpuData(context->owned_image_data.size(),
                                     static_cast<const void*>(context->owned_image_data.data()));
        context->input_img.bytes = context->input_cpu;
        context->input_img.w = input_image.width;
        context->input_img.h = input_image.height;
        context->input_img.c = input_image.channels;

        context->prompt_copy = std::string(prompt);
        context->prompt_cpu = CpuData(context->prompt_copy.size() + 1, context->prompt_copy.c_str());
        context->prompt_data = InferenceDataText(context->prompt_cpu);

        context->slots = {
            {kSDDataSlotInputImage, context->input_img},
            {kSDDataSlotPrompt, context->prompt_data}
        };

        if (!negative_prompt.empty()) {
            context->neg_copy = std::string(negative_prompt);
            context->neg_cpu = CpuData(context->neg_copy.size() + 1, context->neg_copy.c_str());
            context->neg_data = InferenceDataText(context->neg_cpu);
            context->slots.push_back({kSDDataSlotNegativePrompt, context->neg_data});
        }

        context->inputs = InferenceDataSlotArray(context->slots.size(), context->slots.data());

        context->runtime.strength = config.strength;
        context->runtime.steps = config.steps;
        context->runtime.cfgScale = config.cfg_scale;
        context->runtime.seed = config.seed;
        context->runtime.clipSkip = config.clip_skip;
        context->runtime.sampleMethod = config.sample_method;
        context->runtime.scheduler = config.scheduler;
        context->runtime.batchCount = config.batch_count;

        context->exec_ctx.instance = impl_->instance;
        context->exec_ctx.inputs = &context->inputs;
        context->exec_ctx.runtimeParameters = context->runtime;

        auto result = impl_->instance->evaluateAsync(&context->exec_ctx);
        if (result != kResultOk) {
            return std::unexpected(Error("Failed to start async SD generation"));
        }

        impl_->active_context = context;
        return AsyncOperation(impl_, std::move(context));
    }

    // Asynchronous text-to-image generation (txt2img - no input image)
    std::expected<AsyncOperation, Error> generate_async(
        std::string_view prompt,
        const RuntimeConfig& config = {},
        std::string_view negative_prompt = {}
    ) {
        std::lock_guard<std::mutex> lock(impl_->mutex);

        if (impl_->active_context) {
            return std::unexpected(Error("An async SD generation is already running"));
        }

        auto context = std::make_shared<AsyncContext>();

        context->prompt_copy = std::string(prompt);
        context->prompt_cpu = CpuData(context->prompt_copy.size() + 1, context->prompt_copy.c_str());
        context->prompt_data = InferenceDataText(context->prompt_cpu);

        context->slots = {
            {kSDDataSlotPrompt, context->prompt_data}
        };

        if (!negative_prompt.empty()) {
            context->neg_copy = std::string(negative_prompt);
            context->neg_cpu = CpuData(context->neg_copy.size() + 1, context->neg_copy.c_str());
            context->neg_data = InferenceDataText(context->neg_cpu);
            context->slots.push_back({kSDDataSlotNegativePrompt, context->neg_data});
        }

        context->inputs = InferenceDataSlotArray(context->slots.size(), context->slots.data());

        context->runtime.steps = config.steps;
        context->runtime.cfgScale = config.cfg_scale;
        context->runtime.seed = config.seed;
        context->runtime.clipSkip = config.clip_skip;
        context->runtime.sampleMethod = config.sample_method;
        context->runtime.scheduler = config.scheduler;
        context->runtime.batchCount = config.batch_count;

        context->exec_ctx.instance = impl_->instance;
        context->exec_ctx.inputs = &context->inputs;
        context->exec_ctx.runtimeParameters = context->runtime;

        auto result = impl_->instance->evaluateAsync(&context->exec_ctx);
        if (result != kResultOk) {
            return std::unexpected(Error("Failed to start async SD txt2img generation"));
        }

        impl_->active_context = context;
        return AsyncOperation(impl_, std::move(context));
    }

private:
    Instance() = default;
    std::shared_ptr<Impl> impl_;
};

inline Instance::Impl::~Impl() {
    if (instance) {
        if (active_context && instance->cancelAsyncEvaluation) {
            instance->cancelAsyncEvaluation(&active_context->exec_ctx);
        }

        if (InterfaceManager::isd) {
            InterfaceManager::isd->destroyInstance(instance);
        }
        instance = nullptr;
    }

    active_context.reset();

    if (owns_interface_reference) {
        InterfaceManager::release();
        owns_interface_reference = false;
    }
}

} // namespace nvigi::sd
