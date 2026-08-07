// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Stable Diffusion plugin implementation using stable-diffusion.cpp library
// Supports txt2img and img2img generation with text prompts on CUDA, Vulkan and D3D12 backends

#include <future>
#include <atomic>
#include <mutex>
#include <chrono>
#include <thread>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

#include "source/core/nvigi.api/nvigi.h"
#include "source/core/nvigi.api/nvigi_io.h"
#include "source/core/nvigi.api/internal.h"
#include "source/core/nvigi.log/log.h"
#include "source/core/nvigi.exception/exception.h"
#include "source/core/nvigi.plugin/plugin.h"
#include "source/core/nvigi.file/file.h"
#include "source/core/nvigi.extra/extra.h"
#include "source/plugins/nvigi.sd/ggml/versions.h"
#include "source/utils/nvigi.ai/ai.h"
#include "source/utils/nvigi.ai/nvigi_stl_helpers.h"
#include "source/utils/nvigi.poll/poll.h"
#include "source/plugins/nvigi.sd/nvigi_sd.h"
#include "source/utils/nvigi.hwi/cuda/runtime_context_scope.h"
#include "_artifacts/gitVersion.h"

#include "external/json/source/nlohmann/json.hpp"
#include "ggml-backend.h"
using json = nlohmann::json;

// Backend-specific includes
#if GGML_USE_CUBLAS
#include "source/core/nvigi.api/nvigi_cuda.h"
#include "source/utils/nvigi.hwi/cuda/push_poppable_cuda_context.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include "ggml-cuda.h"
#elif defined(GGML_USE_D3D12)
#include "external/agility-sdk/build/native/include/d3d12.h"
#include "source/core/nvigi.api/nvigi_d3d12.h"
#include "source/plugins/nvigi.hwi/d3d12/nvigi_hwi_d3d12.h"
#include "source/utils/nvigi.d3d12/d3d12_helpers.h"
namespace nvigi {
    using PFun_commandListAction = void(ID3D12CommandList* pCommandList, int action);
}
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
    uint32_t constantBufferSize = 1024 * 256;
    uint32_t coreCount = 0;
    uint32_t architecture = 0;
    bool allowAutoTuning = false;
};
extern void ggml_d3d12_set_params(const ggml_d3d12_ctx& ctx);
#elif defined(GGML_USE_VULKAN)
#include "external/vulkanSDK/include/vulkan/vulkan.h"
#include "source/core/nvigi.api/nvigi_vulkan.h"
extern void ggml_set_vk_params(VkPhysicalDevice physicalDevice, VkDevice device, VkQueue cmd_queue_direct, VkQueue cmd_queue_compute, VkQueue cmd_queue_copy,
    nvigi::PFun_allocateMemoryCallback* allocateMemory, nvigi::PFun_freeMemoryCallback* freeMemory,
    void* userContextAlloc, void* userContextFree);
#endif

#if defined(GGML_USE_VULKAN) || defined(GGML_USE_D3D12)
extern void ggml_vk_backend_free();
#endif

// Stable Diffusion C API (statically linked)
#include "stable-diffusion.h"

static_assert(static_cast<int32_t>(nvigi::SDSampleMethod::eCount) == SAMPLE_METHOD_COUNT,
              "NVIGI sampler enum must match stable-diffusion.cpp");
static_assert(static_cast<int32_t>(nvigi::SDScheduler::eCount) == SCHEDULER_COUNT,
              "NVIGI scheduler enum must match stable-diffusion.cpp");

namespace nvigi
{
namespace sd
{

//=============================================================================
// Logging Callback
//=============================================================================

static void sdLogCallback(sd_log_level_t level, const char* text, void* data)
{
    if (!text || strlen(text) == 0) return;
    
    std::string msg(text);
    if (!msg.empty() && msg.back() == '\n') msg.pop_back();
    if (msg.empty()) return;
    
    switch (level)
    {
        case SD_LOG_DEBUG:
            NVIGI_LOG_VERBOSE("%s", msg.c_str());
            break;
        case SD_LOG_INFO:
            NVIGI_LOG_INFO("%s", msg.c_str());
            break;
        case SD_LOG_WARN:
            NVIGI_LOG_WARN("%s", msg.c_str());
            break;
        case SD_LOG_ERROR:
            NVIGI_LOG_ERROR("%s", msg.c_str());
            break;
    }
}

//=============================================================================
// Progress Callback Context
//=============================================================================

struct ProgressContext
{
    nvigi::InferenceExecutionContext* execCtx;
    std::atomic<bool>* cancelled;
    poll::PollContext<nvigi::InferenceExecutionState>* pollCtx;
    int lastReportedStep;
};

static void sdProgressCallback(int step, int steps, float time, void* data)
{
    auto* ctx = static_cast<ProgressContext*>(data);
    if (!ctx) return;
    
    if (ctx->cancelled && ctx->cancelled->load())
    {
        NVIGI_LOG_VERBOSE("SD generation cancelled at step %d/%d", step, steps);
        return;
    }
    
    if (step != ctx->lastReportedStep)
    {
        ctx->lastReportedStep = step;
        NVIGI_LOG_VERBOSE("SD generation progress: step %d/%d (%.2fs)", step, steps, time);
    }
}

static bool sdAbortCallback(void* data)
{
    auto* ctx = static_cast<ProgressContext*>(data);
    return ctx && ctx->cancelled && ctx->cancelled->load();
}


//=============================================================================
// Inference Context
//=============================================================================

enum class SDModelMode
{
    ImageGeneration,
    MarigoldIntrinsics,
};

const char* getSDModelModeName(SDModelMode mode)
{
    switch (mode)
    {
    case SDModelMode::MarigoldIntrinsics:
        return "marigold_intrinsics";
    case SDModelMode::ImageGeneration:
    default:
        return "image_generation";
    }
}

bool parseSDModelModeName(const std::string& modeName, SDModelMode& mode)
{
    if (modeName == "image_generation" || modeName == "image" || modeName == "txt2img" || modeName == "img2img")
    {
        mode = SDModelMode::ImageGeneration;
        return true;
    }

    if (modeName == "marigold_intrinsics")
    {
        mode = SDModelMode::MarigoldIntrinsics;
        return true;
    }

    return false;
}

bool getSDModelMode(const json& modelInfo, SDModelMode& mode)
{
    if (!modelInfo.contains("mode") || !modelInfo["mode"].is_string())
        return false;

    return parseSDModelModeName(modelInfo["mode"].get<std::string>(), mode);
}

struct InferenceContext
{
    poll::PollContext<nvigi::InferenceExecutionState> pollCtx;
    
    sd_ctx_t* sdCtx = nullptr;
    json modelInfo;
    std::string modelName;
    SDModelMode modelMode = SDModelMode::ImageGeneration;
    bool supportsImageToImage = true;
    bool usesReferenceImageEditing = false;
    
    std::atomic<nvigi::Result> state{kResultOk};
    std::future<nvigi::Result> asyncJob;
    std::thread asyncJobReaper;
    std::atomic<bool> cancelled{false};
    std::mutex mtx;
    
    int32_t width{};
    int32_t height{};
    sd_tiling_params_t vaeTilingParams{};
    std::string vaeTilingExtraArgs;
    
    ProgressContext progressCtx;

#if GGML_USE_CUBLAS
    std::vector<cudaStream_t> cuda_streams;
    PushPoppableCudaContext cudaContext;
#else
    struct PushPoppableCudaContext
    {
        bool constructorSucceeded = true;
        PushPoppableCudaContext(const nvigi::NVIGIParameter* params) {}
        void pushRuntimeContext() {}
        void popRuntimeContext() {}
    };
    PushPoppableCudaContext cudaContext;
#endif

    InferenceContext(const nvigi::NVIGIParameter* params) : cudaContext(params) {}

    void reapTimedOutAsyncJob()
    {
        if (!asyncJob.valid())
            return;

        if (asyncJobReaper.joinable())
            asyncJobReaper.join();

        auto timedOutJob = std::move(asyncJob);
        asyncJobReaper = std::thread([job = std::move(timedOutJob)]() mutable
        {
            try
            {
                (void)job.get();
            }
            catch (...)
            {
                // The instance is already in a terminal timeout state.
            }
        });
    }

    void waitForAsyncJobCompletion(const char* reason)
    {
        if (asyncJob.valid())
        {
            cancelled.store(true);
            if (sdCtx)
                sd_cancel_generation(sdCtx, SD_CANCEL_ALL);
            NVIGI_LOG_VERBOSE("Waiting for async SD job to complete before %s...", reason);

            const int warnIterations = 600;
            int iterations = 0;
            bool warned = false;
            while (asyncJob.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
            {
                if (pollCtx.checkResultPending())
                    pollCtx.releaseResults(nvigi::kInferenceExecutionStateCancel);
                iterations++;
                if (!warned && iterations >= warnIterations)
                {
                    NVIGI_LOG_WARN("Async SD job did not stop after %.1f seconds; waiting before freeing the SD context", warnIterations / 10.0f);
                    warned = true;
                }
            }

            try
            {
                asyncJob.get();
            }
            catch (const std::exception& e)
            {
                NVIGI_LOG_ERROR("Async SD job failed while waiting for %s: %s", reason, e.what());
                state.store(kResultInvalidState);
            }
            catch (...)
            {
                NVIGI_LOG_ERROR("Async SD job failed with an unknown exception while waiting for %s", reason);
                state.store(kResultInvalidState);
            }
        }

        if (asyncJobReaper.joinable())
        {
            NVIGI_LOG_VERBOSE("Waiting for timed-out async SD job before %s...", reason);
            asyncJobReaper.join();
        }

        cancelled.store(false);
    }

    ~InferenceContext()
    {
        waitForAsyncJobCompletion("context destruction");

        if (sdCtx)
        {
#if GGML_USE_CUBLAS
            cudaContext.pushRuntimeContext();
#endif
            free_sd_ctx(sdCtx);
            sdCtx = nullptr;
#if GGML_USE_CUBLAS
            cudaContext.popRuntimeContext();
#endif
        }

    }
};

sd_tiling_params_t convertVaeTilingParams(const SDVaeTilingParameters* tiling)
{
    const SDVaeTilingParameters defaultTiling{};
    const SDVaeTilingParameters& source = tiling ? *tiling : defaultTiling;

    sd_tiling_params_t params{};
    params.enabled = source.enabled;
    params.tile_size_x = source.tileSizeX;
    params.tile_size_y = source.tileSizeY;
    params.target_overlap = source.targetOverlap;
    params.rel_size_x = source.relativeSizeX;
    params.rel_size_y = source.relativeSizeY;
    params.temporal_tiling = source.temporalTiling;
    params.extra_tiling_args = source.extraTilingArgs;
    return params;
}

void warnVaeTilingRecommendation(const sd_tiling_params_t& params, int width, int height)
{
    constexpr int kVaeTilingRecommendationThreshold = 1024;
    if (!params.enabled &&
        (width >= kVaeTilingRecommendationThreshold || height >= kVaeTilingRecommendationThreshold))
    {
        NVIGI_LOG_WARN("SD: VAE tiling is disabled for %dx%d; enable it for large VAE dispatches",
                       width,
                       height);
    }
}


//=============================================================================
// Plugin Context
//=============================================================================

PluginID getFeatureId(InferenceInstanceData* data)
{
#if GGML_USE_CUBLAS
    return plugin::sd::ggml::cuda::kId;
#elif GGML_USE_VULKAN
    return plugin::sd::ggml::vulkan::kId;
#elif defined(GGML_USE_D3D12)
    return plugin::sd::ggml::d3d12::kId;
#else
    return plugin::sd::ggml::cuda::kId;
#endif
}

const nvigi::InferenceDataDescriptorArray* getInputSignature(InferenceInstanceData* data)
{
    auto instance = data ? static_cast<InferenceContext*>(data) : nullptr;
    if (instance && instance->modelMode == SDModelMode::MarigoldIntrinsics)
    {
        static std::vector<InferenceDataDescriptor> marigoldSlots = {
            {nvigi::kSDDataSlotInputImage, InferenceDataImage::s_type, false},
        };
        static InferenceDataDescriptorArray s_marigoldDesc = { marigoldSlots.size(), marigoldSlots.data() };
        return &s_marigoldDesc;
    }

    static std::vector<InferenceDataDescriptor> slots = {
        {nvigi::kSDDataSlotInputImage, InferenceDataImage::s_type, true},  // Optional: if provided, img2img; if absent, txt2img
        {nvigi::kSDDataSlotPrompt, InferenceDataText::s_type, false},
        {nvigi::kSDDataSlotNegativePrompt, InferenceDataText::s_type, true},
    };
    static InferenceDataDescriptorArray s_desc = { slots.size(), slots.data() };
    return &s_desc;
}

const nvigi::InferenceDataDescriptorArray* getOutputSignature(InferenceInstanceData* data)
{
    static std::vector<InferenceDataDescriptor> slots = {
        {nvigi::kSDDataSlotOutputImage, InferenceDataImage::s_type, false},
        {nvigi::kSDDataSlotOutputRoughnessImage, InferenceDataImage::s_type, true},
        {nvigi::kSDDataSlotOutputMetallicImage, InferenceDataImage::s_type, true},
    };
    static InferenceDataDescriptorArray s_desc = { slots.size(), slots.data() };
    return &s_desc;
}

struct SDContext
{
    NVIGI_PLUGIN_CONTEXT_CREATE_DESTROY(SDContext);
    
    void onCreateContext() {};
    void onDestroyContext() {};
    
    nvigi::PluginID feature{};
    IStableDiffusion api{};
    IPolledInferenceInterface polledApi{};
    
    ai::CommonCapsData capsData;

#if GGML_USE_CUBLAS
    nvigi::IHWICuda* icig{};
#elif defined(GGML_USE_D3D12)
    nvigi::IHWID3D12* iscg{};
#endif
    nvigi::system::ISystem* isystem{};
};

nvigi::Result evaluate(nvigi::InferenceExecutionContext* execCtx);
nvigi::Result evaluateAsync(nvigi::InferenceExecutionContext* execCtx);
nvigi::Result cancelAsyncEvaluation(nvigi::InferenceExecutionContext* execCtx);

}

NVIGI_PLUGIN_DEFINE("nvigi.plugin.sd", Version(VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH), Version(API_MAJOR, API_MINOR, API_PATCH), sd, SDContext)

namespace sd
{

//=============================================================================
// Instance Management
//=============================================================================

bool getSDModelCapability(const json& modelInfo, const char* name, bool defaultValue)
{
    if (!modelInfo.contains("capabilities") || !modelInfo["capabilities"].is_object())
        return defaultValue;

    const auto& capabilities = modelInfo["capabilities"];
    if (!capabilities.contains(name) || !capabilities[name].is_boolean())
        return defaultValue;

    return capabilities[name].get<bool>();
}

ModelFlags getSDModelCapabilityFlags(const json& modelInfo)
{
    SDModelMode mode{};
    if (!getSDModelMode(modelInfo, mode))
        return 0;

    ModelFlags flags = 0;
    const bool isMarigold = mode == SDModelMode::MarigoldIntrinsics;

    if (getSDModelCapability(modelInfo, "text_to_image", !isMarigold))
        flags |= kSDModelFlagSupportsTextToImage;
    if (getSDModelCapability(modelInfo, "image_to_image", !isMarigold))
        flags |= kSDModelFlagSupportsImageToImage;
    if (getSDModelCapability(modelInfo, "material_maps", isMarigold))
        flags |= kSDModelFlagSupportsMaterialMaps;
    if (getSDModelCapability(modelInfo, "reference_image_editing", false))
        flags |= kSDModelFlagUsesReferenceImageEditing;
    return flags;
}

nvigi::Result sdDestroyInstance(const nvigi::InferenceInstance* instance)
{
    if (instance)
    {
        auto sdInstance = static_cast<nvigi::sd::InferenceContext*>(instance->data);
        sdInstance->waitForAsyncJobCompletion("instance destruction");
        
        delete sdInstance;
        delete instance;
    }
    return nvigi::kResultOk;
}

bool warmupInstance(InferenceContext* instance);
bool isMarigoldCompatibleSize(int32_t width, int32_t height);

nvigi::Result sdCreateInstance(const nvigi::NVIGIParameter* _params, nvigi::InferenceInstance** _instance)
{
    auto common = findStruct<CommonCreationParameters>(_params);
    auto suppliedCreationParams = findStruct<SDCreationParameters>(_params);
    const SDCreationParameters defaultCreationParams{};
    const SDCreationParameters& creationParams =
        suppliedCreationParams ? *suppliedCreationParams : defaultCreationParams;
    
    if (!common) return nvigi::kResultInvalidParameter;
    if (!_instance) return nvigi::kResultInvalidParameter;

    if (!common->utf8PathToModels || !common->modelGUID)
    {
        NVIGI_LOG_ERROR("Model path and GUID are required");
        return nvigi::kResultInvalidParameter;
    }
    
    if (!ai::isGuid(common->modelGUID))
    {
        NVIGI_LOG_ERROR("Provided model GUID '%s' is invalid", common->modelGUID);
        return kResultInvalidParameter;
    }
    
    *_instance = nullptr;
    
    auto instanceData = new nvigi::sd::InferenceContext(_params);
    if (!instanceData->cudaContext.constructorSucceeded)
    {
        delete instanceData;
        return kResultInvalidState;
    }
    
    instanceData->modelInfo.clear();
    if (!ai::findModels(common, { "safetensors", "gguf", "ckpt" }, instanceData->modelInfo))
    {
        delete instanceData;
        return kResultInvalidParameter;
    }
    
    std::string diffusionModelPath;
    std::string vaePath;
    std::string llmPath;
    std::string marigoldModelPath;

    try
    {
        instanceData->modelInfo = instanceData->modelInfo[common->modelGUID];
        
        if (!instanceData->modelInfo.contains("model"))
        {
            NVIGI_LOG_ERROR("No 'model' section found in config for GUID '%s'", common->modelGUID);
            delete instanceData;
            return kResultInvalidParameter;
        }
        
        auto& modelSection = instanceData->modelInfo["model"];

        if (instanceData->modelInfo.contains("name") && instanceData->modelInfo["name"].is_string())
        {
            instanceData->modelName = instanceData->modelInfo["name"].get<std::string>();
        }
        else
        {
            instanceData->modelName = common->modelGUID;
        }

        if (!getSDModelMode(instanceData->modelInfo, instanceData->modelMode))
        {
            NVIGI_LOG_ERROR("SD model config for GUID '%s' must specify a supported top-level 'mode'", common->modelGUID);
            delete instanceData;
            return kResultInvalidParameter;
        }
        const bool isMarigoldModel = instanceData->modelMode == SDModelMode::MarigoldIntrinsics;
        instanceData->supportsImageToImage = getSDModelCapability(instanceData->modelInfo, "image_to_image", !isMarigoldModel);
        instanceData->usesReferenceImageEditing = getSDModelCapability(instanceData->modelInfo, "reference_image_editing", false);

        if (isMarigoldModel)
        {
            if (!modelSection.contains("marigold_intrinsics") || !modelSection["marigold_intrinsics"].is_string())
            {
                NVIGI_LOG_ERROR("Marigold intrinsics model config has no 'marigold_intrinsics' entry for GUID '%s'", common->modelGUID);
                delete instanceData;
                return kResultInvalidParameter;
            }

            std::string marigoldFileName = modelSection["marigold_intrinsics"].get<std::string>();
            if (!ai::findFilePath(instanceData->modelInfo, marigoldFileName.c_str(), marigoldModelPath))
            {
                NVIGI_LOG_ERROR("Marigold intrinsics model file '%s' not found for GUID '%s'", marigoldFileName.c_str(), common->modelGUID);
                delete instanceData;
                return kResultInvalidParameter;
            }
        }
        else
        {
            if (modelSection.contains("diffusion") && modelSection["diffusion"].is_string())
            {
                std::string diffusionFileName = modelSection["diffusion"].get<std::string>();
                if (!ai::findFilePath(instanceData->modelInfo, diffusionFileName.c_str(), diffusionModelPath))
                {
                    NVIGI_LOG_ERROR("Diffusion model file '%s' not found for GUID '%s'", diffusionFileName.c_str(), common->modelGUID);
                    delete instanceData;
                    return kResultInvalidParameter;
                }
            }
            else
            {
                NVIGI_LOG_ERROR("No diffusion model specified in config for GUID '%s'", common->modelGUID);
                delete instanceData;
                return kResultInvalidParameter;
            }

            if (modelSection.contains("vae") && modelSection["vae"].is_string())
            {
                std::string vaeFileName = modelSection["vae"].get<std::string>();
                if (!ai::findFilePath(instanceData->modelInfo, vaeFileName.c_str(), vaePath))
                {
                    NVIGI_LOG_WARN("VAE model file '%s' not found for GUID '%s'", vaeFileName.c_str(), common->modelGUID);
                }
            }

            if (modelSection.contains("llm") && modelSection["llm"].is_string())
            {
                std::string llmFileName = modelSection["llm"].get<std::string>();
                if (!ai::findFilePath(instanceData->modelInfo, llmFileName.c_str(), llmPath))
                {
                    NVIGI_LOG_WARN("LLM model file '%s' not found for GUID '%s'", llmFileName.c_str(), common->modelGUID);
                }
            }
        }

    }
    catch (std::exception& e)
    {
        NVIGI_LOG_ERROR("Failed to parse model config: %s", e.what());
        delete instanceData;
        return kResultInvalidState;
    }
    
    instanceData->width = creationParams.width;
    instanceData->height = creationParams.height;

    if (instanceData->width <= 0 || instanceData->height <= 0)
    {
        NVIGI_LOG_ERROR("SD creation dimensions must be positive; got %dx%d", instanceData->width, instanceData->height);
        delete instanceData;
        return kResultInvalidParameter;
    }
    if (instanceData->modelMode == SDModelMode::MarigoldIntrinsics &&
        !isMarigoldCompatibleSize(instanceData->width, instanceData->height))
    {
        NVIGI_LOG_ERROR("SD Marigold creation dimensions must be at least 64 and divisible by 64; got %dx%d",
                        instanceData->width, instanceData->height);
        delete instanceData;
        return kResultInvalidParameter;
    }

    instanceData->vaeTilingParams = convertVaeTilingParams(&creationParams.vaeTiling);
    if (instanceData->vaeTilingParams.extra_tiling_args &&
        instanceData->vaeTilingParams.extra_tiling_args[0] != '\0')
    {
        instanceData->vaeTilingExtraArgs = instanceData->vaeTilingParams.extra_tiling_args;
        instanceData->vaeTilingParams.extra_tiling_args = instanceData->vaeTilingExtraArgs.c_str();
    }
    else
    {
        instanceData->vaeTilingParams.extra_tiling_args = nullptr;
    }

    sd_ctx_params_t ctxParams;
    sd_ctx_params_init(&ctxParams);
    ctxParams.enable_mmap = creationParams.enableMmap;
    
    if (instanceData->modelMode == SDModelMode::MarigoldIntrinsics)
    {
        ctxParams.model_path = marigoldModelPath.c_str();
    }
    else
    {
        ctxParams.diffusion_model_path = diffusionModelPath.c_str();
    }
    
    if (!vaePath.empty())
    {
        ctxParams.vae_path = vaePath.c_str();
    }
    
    if (!llmPath.empty())
    {
        ctxParams.llm_path = llmPath.c_str();
    }
    
    ctxParams.n_threads = creationParams.nThreads > 0 ? creationParams.nThreads : sd_get_num_physical_cores();
    ctxParams.flash_attn = creationParams.flashAttention;
    ctxParams.diffusion_flash_attn = creationParams.flashAttention;

    // Z-Image Turbo produces corrupted output when VAE flash attention runs on AMD Vulkan/D3D12.
    // The separate diffusion flag remains enabled below, preserving transformer performance.
    std::string normalizedDiffusionModelPath = diffusionModelPath;
    std::transform(normalizedDiffusionModelPath.begin(), normalizedDiffusionModelPath.end(), normalizedDiffusionModelPath.begin(),
        [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    const bool isZImageTurbo = normalizedDiffusionModelPath.find("z_image_turbo") != std::string::npos;
    bool isAMDAdapter = false;

#if GGML_USE_CUBLAS
    ctxParams.rng_type = CUDA_RNG;
#else
    ctxParams.rng_type = STD_DEFAULT_RNG;
#endif
    
    std::string derivedMaxVRAM;
    ctxParams.max_vram = creationParams.maxVRAM;
    ctxParams.backend = creationParams.backend;
    ctxParams.params_backend = creationParams.paramsBackend;
    ctxParams.stream_layers = creationParams.streamLayers;
    ctxParams.eager_load = creationParams.eagerLoad;
    if ((!ctxParams.max_vram || ctxParams.max_vram[0] == '\0') && common->vramBudgetMB > 0)
    {
        derivedMaxVRAM = std::to_string(static_cast<double>(common->vramBudgetMB) / 1024.0);
        ctxParams.max_vram = derivedMaxVRAM.c_str();
    }

    NVIGI_LOG_INFO("Loading Stable Diffusion model:");
    NVIGI_LOG_INFO("  Mode: %s", getSDModelModeName(instanceData->modelMode));
    NVIGI_LOG_INFO("  Memory-mapped loading: %s", ctxParams.enable_mmap ? "enabled" : "disabled");
    if (instanceData->modelMode == SDModelMode::MarigoldIntrinsics)
        NVIGI_LOG_INFO("  Marigold intrinsics: %s", marigoldModelPath.c_str());
    else
        NVIGI_LOG_INFO("  Diffusion: %s", diffusionModelPath.c_str());
    if (!vaePath.empty()) NVIGI_LOG_INFO("  VAE: %s", vaePath.c_str());
    if (!llmPath.empty()) NVIGI_LOG_INFO("  LLM: %s", llmPath.c_str());
    NVIGI_LOG_VERBOSE("# threads: %d", ctxParams.n_threads);
    NVIGI_LOG_VERBOSE("# flash attention: %s", ctxParams.flash_attn ? "enabled" : "disabled");
    
    instanceData->progressCtx.execCtx = nullptr;
    instanceData->progressCtx.cancelled = &instanceData->cancelled;
    instanceData->progressCtx.pollCtx = &instanceData->pollCtx;
    instanceData->progressCtx.lastReportedStep = -1;
    
    // Backend-specific initialization
    {
#if GGML_USE_CUBLAS
        // ggml_backend_cuda_reg() must be called BEFORE RuntimeContextScope pushes CIG.
        // Reason: ggml_backend_cuda_reg() is a singleton that on first call triggers
        // ggml_cuda_init() which calls cudaSetDevice(id) for each GPU to query memory info.
        // cudaSetDevice() activates the PRIMARY context (non-CIG) on the current thread.
        // If this ran inside the RuntimeContextScope (after CIG is pushed), it would replace
        // CIG with the primary context, causing all subsequent allocations (model loading,
        // stream creation inside new_sd_ctx) to happen under the wrong context.
        // By calling it here first, the singleton executes its destructive cudaSetDevice loop
        // while we don't care about context state. On all subsequent calls (including from
        // new_sd_ctx -> init_backend -> ggml_backend_cuda_init -> ggml_backend_cuda_reg)
        // it's a no-op, so CIG stays undisturbed.
        ggml_backend_reg_t cuda_reg = ggml_backend_cuda_reg();
        nvigi::RuntimeContextScope<nvigi::sd::InferenceContext> scope(*instanceData);
#endif

#ifdef GGML_USE_VULKAN
        auto vkParams = findStruct<VulkanParameters>(_params);
        if (vkParams)
        {
            ggml_set_vk_params(vkParams->physicalDevice, vkParams->device, vkParams->queue, vkParams->queueCompute, vkParams->queueTransfer,
                vkParams->allocateMemoryCallback, vkParams->freeMemoryCallback,
                vkParams->allocateMemoryCallbackUserContext, vkParams->freeMemoryCallbackUserContext);

            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(vkParams->physicalDevice, &properties);
            isAMDAdapter = properties.vendorID == static_cast<uint32_t>(VendorId::eAMD);
        }
#elif defined(GGML_USE_D3D12)
        auto& ctx = (*sd::getContext());
        auto d3d12Params = findStruct<D3D12Parameters>(_params);
        if (NVIGI_FAILED(res, d3d12::validateParameters(d3d12Params)))
        {
            delete instanceData;
            return res;
        }

        system::Adapter* adapter{};
        if (NVIGI_FAILED(res, d3d12::getDeviceAdapter(d3d12Params, ctx.isystem, &adapter)))
        {
            delete instanceData;
            return res;
        }
        isAMDAdapter = adapter->vendor == VendorId::eAMD;
        PFun_commandListAction* CLresetCallback = nullptr;
        if (adapter->vendor == VendorId::eNVDA)
        {
            if (!ctx.iscg && !framework::getInterface(plugin::getContext()->framework, plugin::hwi::d3d12::kId, &ctx.iscg))
            {
                NVIGI_LOG_WARN("Missing interface from 'nvigi.plugin.hwi.d3d12', scheduling mode will not be applied");
            }

            if (ctx.iscg)
            {
                if (NVIGI_FAILED(res, d3d12::applyNVDASpecificSettings(d3d12Params, ctx.iscg)))
                {
                    delete instanceData;
                    return res;
                }

                // Lambda to apply scheduling mode to command lists
                // GGML: kCommandListActionReset=0, Create=1, DispatchBegin=2, DispatchEnd=3 (ggml-vulkan-on-dx.hpp).
                static auto applySchedulingModeCallback = [](ID3D12CommandList* pCommandList, int action)
                {
                    constexpr int kGgmlCommandListActionDispatchBegin = 2;
                    if (action != kGgmlCommandListActionDispatchBegin)
                        return;

                    IHWID3D12* iscg = sd::getContext()->iscg;
                    if (iscg)
                    {
                        ID3D12GraphicsCommandList* pGraphicsCommandList = nullptr;
                        if (SUCCEEDED(pCommandList->QueryInterface<ID3D12GraphicsCommandList>(&pGraphicsCommandList)))
                        {
                            iscg->d3d12ApplyGlobalGpuInferenceSchedulingModeToCommandList(pGraphicsCommandList);
                            pGraphicsCommandList->Release();
                        }
                    }
                };


                // Do iscg and version checks now to avoid doing them inside every callback.
                if (ctx.iscg->getVersion() >= 4)
                {
                    CLresetCallback = applySchedulingModeCallback;
                }
                else
                {
                    NVIGI_LOG_WARN_ONCE("We need version 4 of hwi.d3d12 in order to set D3D12 compute scheduling mode, and version available is %d. Performance may be suboptimal.\n", ctx.iscg->getVersion());
                }
            }
            else
            {
                NVIGI_LOG_WARN_ONCE("hwi.d3d12 was not loaded, so couldn't set D3D12 compute scheduling mode. Performance may be suboptimal.\n");
            }
        }

        bool allowReBAR = d3d12Params->getVersion() < 3 || !(d3d12Params->flags & nvigi::D3D12ParametersFlags::eDisableReBAR);
        bool allowAutoTuning = d3d12Params->getVersion() >= 3 && (d3d12Params->flags & nvigi::D3D12ParametersFlags::eEnableComputeAutoTuning);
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
            0,
            32 * 1024,
            256 * 1024,
            adapter->coreCount,
            adapter->architecture,
            allowAutoTuning
        };
        ggml_d3d12_set_params(d3d12GGMLParams);
#endif

#if GGML_USE_CUBLAS

    auto cudaParams = findStruct<CudaParameters>(_params);
    {
        // Query the CIG-active CUDA device (if CIG is enabled) or use the device from CudaParameters
        int targetDevice = 0;

        auto d3dParams = findStruct<D3D12Parameters>(_params);

        CudaParameters _dummy{};

        // If using CIG/D3D12, the CIG context is already current (pushed by RuntimeContextScope)
        // Query which device it's on so embed uses the correct device
        if (d3dParams && d3dParams->queue && instanceData->cudaContext.cudaCtx)
        {
            // CIG context is already current, just query which device
            CUdevice cuDevice;
            CUresult cuerr = cuCtxGetDevice(&cuDevice);
            if (cuerr == CUDA_SUCCESS)
            {
                targetDevice = (int)cuDevice;
            }
            else
            {
                targetDevice = 0;
                NVIGI_LOG_WARN("Failed to query current device, defaulting to device 0");
            }
            cudaParams = &_dummy;
        }
        else if (cudaParams)
        {
            targetDevice = cudaParams->device;
            NVIGI_LOG_INFO("User specified CUDA device %d in CudaParameters struct", targetDevice);
        }
        else
        {
            cudaParams = &_dummy;
            targetDevice = 0;
            NVIGI_LOG_INFO("No device specified, using default CUDA device 0");
        }

    }

#endif
        if (isZImageTurbo && isAMDAdapter && creationParams.flashAttention)
        {
            ctxParams.flash_attn = false;
            NVIGI_LOG_INFO("Z-Image Turbo AMD workaround: disabled global Flash Attention; diffusion Flash Attention remains enabled");
        }

        sd_set_log_callback(sdLogCallback, nullptr);
        sd_set_progress_callback(sdProgressCallback, &instanceData->progressCtx);
        sd_set_abort_callback(sdAbortCallback, &instanceData->progressCtx);
        instanceData->sdCtx = new_sd_ctx(&ctxParams);

        if (!instanceData->sdCtx)
        {
            NVIGI_LOG_ERROR("Failed to create Stable Diffusion context");
            delete instanceData;
            return kResultInvalidState;
        }

#if GGML_USE_CUBLAS
        {
            auto& ctx = (*sd::getContext());
            size_t stream_count = sd_get_cuda_stream_count(instanceData->sdCtx);
            instanceData->cuda_streams.resize(stream_count);
            sd_get_cuda_streams(instanceData->sdCtx, (void**)instanceData->cuda_streams.data(), stream_count);

            if (instanceData->cudaContext.usingCiG && ctx.icig->getVersion() >= 2)
            {
                nvigi::Result cuerr = ctx.icig->cudaApplyGlobalGpuInferenceSchedulingMode(instanceData->cuda_streams.data(), instanceData->cuda_streams.size());
                if (cuerr != kResultOk)
                {
                    if (cuerr == kResultDriverOutOfDate)
                    {
                        NVIGI_LOG_WARN_ONCE("Could not set relative priority of CUDA compute and graphics because the driver is out of date\n");
                    }
                    else
                    {
                        NVIGI_LOG_ERROR("Could not set relative priority of CUDA compute and graphics because a CUDA error occurred.\n");
                    }
                }
                else
                {
                    NVIGI_LOG_INFO("SD CUDA stream debug [create]: CIG scheduling mode applied successfully");
                }
            }
        }
#endif

        if (!warmupInstance(instanceData))
        {
            NVIGI_LOG_WARN("Stable Diffusion warmup failed during instance creation; continuing with the created instance");
        }
    }
    
#if GGML_USE_CUBLAS
    auto platform = "ggml.cuda";
#elif GGML_USE_VULKAN
    auto platform = "ggml.vulkan";
#elif defined(GGML_USE_D3D12)
    auto platform = "ggml.d3d12";
#else
    auto platform = "ggml.cpu";
#endif
    NVIGI_LOG_INFO("Stable Diffusion model loaded successfully on backend '%s'", platform);
    
    instanceData->state.store(nvigi::kResultOk);
    
    auto instance = new InferenceInstance();
    instance->data = instanceData;
    instance->getFeatureId = sd::getFeatureId;
    instance->getInputSignature = sd::getInputSignature;
    instance->getOutputSignature = sd::getOutputSignature;
    instance->evaluate = sd::evaluate;
    instance->evaluateAsync = sd::evaluateAsync;
    instance->cancelAsyncEvaluation = sd::cancelAsyncEvaluation;
    
    *_instance = instance;
    
    return kResultOk;
}

nvigi::Result sdGetCapsAndRequirements(nvigi::NVIGIParameter** _info, const nvigi::NVIGIParameter* _params)
{
    auto common = findStruct<CommonCreationParameters>(_params);
    if (!common) return nvigi::kResultInvalidParameter;
    
    static CommonCapabilitiesAndRequirements s_caps{};
    static SDRuntimeParameters s_runtime{};
    auto info = &s_caps;
    *_info = s_caps;
    
    if (!findStruct<SDRuntimeParameters>(s_caps))
    {
        s_caps.chain(s_runtime);
    }
    
    auto& ctx = (*sd::getContext());
    json modelInfo;
    
    if (common->utf8PathToModels)
    {
        if (!ai::findModels(common, { "safetensors", "gguf", "ckpt" }, modelInfo))
        {
            return kResultInvalidParameter;
        }
    }
    else
    {
        NVIGI_LOG_VERBOSE("Path to models not provided");
    }
    
#if defined(GGML_USE_CUBLAS) || defined(GGML_USE_VULKAN) || defined(GGML_USE_D3D12)
    info->supportedBackends = nvigi::InferenceBackendLocations::eGPU;
#else
    info->supportedBackends = nvigi::InferenceBackendLocations::eCPU;
#endif
    
    if (!ai::populateCommonCapsAndRequirements(ctx.capsData, *common, *info, modelInfo))
        return kResultInvalidState;

    for (size_t i = 0; i < info->numSupportedModels; ++i)
    {
        const char* guid = info->supportedModelGUIDs ? info->supportedModelGUIDs[i] : nullptr;
        if (!guid || !modelInfo.contains(guid))
            continue;

        ctx.capsData.flags[i] |= getSDModelCapabilityFlags(modelInfo[guid]);
    }
    info->modelFlags = ctx.capsData.flags.data();
    
    return kResultOk;
}

//=============================================================================
// Evaluation
//=============================================================================

void freeSdImages(sd_image_t* images, int count)
{
    free_sd_images(images, count);
}

bool copyImageToRequestedOutput(
    nvigi::InferenceExecutionContext* execCtx,
    const char* slotName,
    const sd_image_t* image)
{
    if (!execCtx || !execCtx->outputs || !slotName || !image || !image->data)
        return false;

    const nvigi::InferenceDataImage* imageOutput{};
    if (!execCtx->outputs->findAndValidateSlot(slotName, &imageOutput) || !imageOutput)
        return false;

    auto cpuBuffer = castTo<CpuData>(imageOutput->bytes);
    if (cpuBuffer && cpuBuffer->buffer)
    {
        size_t imageSize = static_cast<size_t>(image->width) * image->height * image->channel;
        size_t copySize = std::min(imageSize, cpuBuffer->sizeInBytes);
        memcpy(const_cast<void*>(cpuBuffer->buffer), image->data, copySize);
    }

    auto* mutableOutput = const_cast<nvigi::InferenceDataImage*>(imageOutput);
    mutableOutput->w = image->width;
    mutableOutput->h = image->height;
    mutableOutput->c = image->channel;
    return true;
}

bool isMarigoldCompatibleSize(int32_t width, int32_t height)
{
    constexpr int32_t kMarigoldMinDim = 64;
    constexpr int32_t kMarigoldDimMultiple = 64;
    return width >= kMarigoldMinDim &&
        height >= kMarigoldMinDim &&
        width % kMarigoldDimMultiple == 0 &&
        height % kMarigoldDimMultiple == 0;
}


void addTemporaryImageSlot(
    std::vector<nvigi::InferenceDataSlot>& slots,
    std::vector<nvigi::CpuData>& cpuData,
    std::vector<nvigi::InferenceDataImage>& images,
    const char* slotName,
    const sd_image_t* image)
{
    if (!slotName || !image || !image->data)
        return;

    size_t imageSize = static_cast<size_t>(image->width) * image->height * image->channel;
    cpuData.emplace_back(imageSize, static_cast<const void*>(image->data));

    images.emplace_back(cpuData.back(),
                        static_cast<int>(image->height),
                        static_cast<int>(image->width),
                        static_cast<int>(image->channel));

    slots.push_back({slotName, images.back()});
}

nvigi::Result generateMarigoldMaterialMaps(
    nvigi::sd::InferenceContext* instance,
    const sd_image_t& inputImage,
    const sd_tiling_params_t& vaeTilingParams,
    int64_t seed,
    int32_t steps,
    sd_image_t** outputImages,
    int* outputImageCount)
{
    if (!instance || !instance->sdCtx || !outputImages || !outputImageCount)
        return kResultInvalidParameter;

    *outputImages = nullptr;
    *outputImageCount = 0;

    if (!isMarigoldCompatibleSize(instance->width, instance->height))
    {
        NVIGI_LOG_ERROR("SD Marigold material-map inference requires processing dimensions >= 64 and divisible by 64; got %dx%d",
                        instance->width, instance->height);
        return kResultInvalidParameter;
    }

    sd_intrinsics_gen_params_t intrinsicsParams;
    sd_intrinsics_gen_params_init(&intrinsicsParams);
    intrinsicsParams.input_image = inputImage;
    intrinsicsParams.width = instance->width;
    intrinsicsParams.height = instance->height;
    intrinsicsParams.seed = seed;
    // Marigold v1-1 is trained for DDIM; keep this fixed independently of image-generation sampler settings.
    intrinsicsParams.sample_params.sample_method = DDIM_TRAILING_SAMPLE_METHOD;
    intrinsicsParams.sample_params.scheduler = DISCRETE_SCHEDULER;
    intrinsicsParams.sample_params.sample_steps = std::max(1, steps);
    if (vaeTilingParams.enabled)
    {
        intrinsicsParams.vae_tiling_params = vaeTilingParams;
    }

    NVIGI_LOG_INFO("SD Marigold material-map inference: input=%dx%dx%d, processing=%dx%d, steps=%d, vae_tiling=%s",
                   intrinsicsParams.input_image.width,
                   intrinsicsParams.input_image.height,
                   intrinsicsParams.input_image.channel,
                   intrinsicsParams.width,
                   intrinsicsParams.height,
                   intrinsicsParams.sample_params.sample_steps,
                   intrinsicsParams.vae_tiling_params.enabled ? "enabled" : "disabled");

    sd_cancel_generation(instance->sdCtx, SD_CANCEL_RESET);

    *outputImages = generate_marigold_intrinsics(instance->sdCtx, &intrinsicsParams, outputImageCount);

#if GGML_USE_CUBLAS
    cudaError_t marigoldCudaSyncErr = cudaDeviceSynchronize();
    if (marigoldCudaSyncErr != cudaSuccess)
    {
        NVIGI_LOG_ERROR("SD CUDA error after generate_marigold_intrinsics: %s", cudaGetErrorString(marigoldCudaSyncErr));
        freeSdImages(*outputImages, *outputImageCount);
        *outputImages = nullptr;
        *outputImageCount = 0;
        return kResultInvalidState;
    }
#endif

    if (instance->cancelled.load())
    {
        NVIGI_LOG_VERBOSE("SD Marigold material-map inference was cancelled");
        freeSdImages(*outputImages, *outputImageCount);
        *outputImages = nullptr;
        *outputImageCount = 0;
        return kResultCanceled;
    }

    if (!*outputImages || *outputImageCount < 3)
    {
        NVIGI_LOG_ERROR("SD Marigold material-map inference failed");
        freeSdImages(*outputImages, *outputImageCount);
        *outputImages = nullptr;
        *outputImageCount = 0;
        return kResultInvalidState;
    }

    return kResultOk;
}

bool warmupInstance(InferenceContext* instance)
{
    if (!instance || !instance->sdCtx)
        return false;

    NVIGI_LOG_INFO("SD warmup during instance creation: mode=%s, size=%dx%d, vae_tiling=%s",
                   getSDModelModeName(instance->modelMode),
                   instance->width,
                   instance->height,
                   instance->vaeTilingParams.enabled ? "enabled" : "disabled");
    warnVaeTilingRecommendation(instance->vaeTilingParams, instance->width, instance->height);

    instance->cancelled.store(false);
    instance->progressCtx.lastReportedStep = -1;
    sd_cancel_generation(instance->sdCtx, SD_CANCEL_RESET);

    try
    {
        if (instance->modelMode == SDModelMode::ImageGeneration)
        {
            const bool succeeded = sd_warmup_gpu(instance->sdCtx,
                                                 instance->width,
                                                 instance->height,
                                                 1,
                                                 &instance->vaeTilingParams);
            sd_cancel_generation(instance->sdCtx, SD_CANCEL_RESET);
            return succeeded;
        }

        if (!isMarigoldCompatibleSize(instance->width, instance->height))
            return false;

        const size_t pixelCount = static_cast<size_t>(instance->width) * instance->height;
        std::vector<uint8_t> dummyPixels(pixelCount * 3, 127);
        sd_image_t dummyImage{};
        dummyImage.width = instance->width;
        dummyImage.height = instance->height;
        dummyImage.channel = 3;
        dummyImage.data = dummyPixels.data();

        sd_image_t* warmupImages = nullptr;
        int warmupImageCount = 0;
        const nvigi::Result result = generateMarigoldMaterialMaps(instance,
                                                                  dummyImage,
                                                                  instance->vaeTilingParams,
                                                                  0,
                                                                  1,
                                                                  &warmupImages,
                                                                  &warmupImageCount);
        freeSdImages(warmupImages, warmupImageCount);
        sd_cancel_generation(instance->sdCtx, SD_CANCEL_RESET);
        return result == kResultOk;
    }
    catch (const std::exception& e)
    {
        NVIGI_LOG_ERROR("SD warmup failed: %s", e.what());
        sd_cancel_generation(instance->sdCtx, SD_CANCEL_RESET);
        return false;
    }
}

nvigi::Result deliverImageResult(
    sd_image_t* outputImage,
    sd_image_t* roughnessImage,
    sd_image_t* metallicImage,
    nvigi::InferenceExecutionContext* execCtx,
    nvigi::sd::InferenceContext* instance,
    nvigi::InferenceExecutionState state)
{
    nvigi::InferenceExecutionState res{};

    if (execCtx->outputs)
    {
        copyImageToRequestedOutput(execCtx, kSDDataSlotOutputImage, outputImage);
        copyImageToRequestedOutput(execCtx, kSDDataSlotOutputRoughnessImage, roughnessImage);
        copyImageToRequestedOutput(execCtx, kSDDataSlotOutputMetallicImage, metallicImage);

        if (execCtx->callback)
        {
            res = execCtx->callback(execCtx, state, execCtx->callbackUserData);
        }
        else
        {
            res = instance->pollCtx.triggerCallback(state);
        }
    }
    else if (outputImage)
    {
        std::vector<nvigi::CpuData> cpuData;
        std::vector<nvigi::InferenceDataImage> images;
        std::vector<nvigi::InferenceDataSlot> slots;
        cpuData.reserve(3);
        images.reserve(3);
        slots.reserve(3);
        addTemporaryImageSlot(slots, cpuData, images, kSDDataSlotOutputImage, outputImage);
        addTemporaryImageSlot(slots, cpuData, images, kSDDataSlotOutputRoughnessImage, roughnessImage);
        addTemporaryImageSlot(slots, cpuData, images, kSDDataSlotOutputMetallicImage, metallicImage);

        nvigi::InferenceDataSlotArray outputs = { slots.size(), slots.data() };
        execCtx->outputs = &outputs;
        
        if (execCtx->callback)
        {
            res = execCtx->callback(execCtx, state, execCtx->callbackUserData);
        }
        else
        {
            res = instance->pollCtx.triggerCallback(state);
        }
        
        execCtx->outputs = {};
    }
    
    if (res == nvigi::kInferenceExecutionStateCancel)
    {
        return kResultCanceled;
    }
    if (res == nvigi::kInferenceExecutionStateInvalid)
    {
        return kResultInvalidState;
    }
    
    return kResultOk;
}

nvigi::Result deliverCancellation(
    nvigi::InferenceExecutionContext* execCtx,
    nvigi::sd::InferenceContext* instance)
{
    if (execCtx->callback)
    {
        execCtx->callback(execCtx, nvigi::kInferenceExecutionStateCancel, execCtx->callbackUserData);
    }
    else
    {
        instance->pollCtx.triggerCallback(nvigi::kInferenceExecutionStateCancel);
    }
    return kResultCanceled;
}

nvigi::Result sdEvaluate(nvigi::InferenceExecutionContext* execCtx, bool async)
{
    auto& ctx = (*sd::getContext());
    
    if (!execCtx)
    {
        NVIGI_LOG_ERROR("InferenceExecutionContext is null");
        return kResultInvalidParameter;
    }
    
    if (!execCtx->callback && !async)
    {
        NVIGI_LOG_ERROR("Callback not provided for synchronous evaluation");
        return kResultInvalidParameter;
    }
    
    if (!execCtx->instance)
    {
        NVIGI_LOG_ERROR("Inference instance not provided");
        return kResultInvalidParameter;
    }
    
    if (ctx.feature != execCtx->instance->getFeatureId(execCtx->instance->data))
    {
        NVIGI_LOG_ERROR("Invalid inference instance");
        return kResultInvalidParameter;
    }

    if (!execCtx->inputs)
    {
        NVIGI_LOG_ERROR("Inference inputs not provided");
        return kResultInvalidParameter;
    }
    
    auto instance = static_cast<nvigi::sd::InferenceContext*>(execCtx->instance->data);
    
    if (NVIGI_FAILED(result, instance->state.load()))
    {
        NVIGI_LOG_ERROR("Instance is in invalid state");
        return result;
    }

    if (instance->asyncJob.valid())
    {
        NVIGI_LOG_VERBOSE("Waiting for previous async job...");
        instance->cancelled.store(true);
        
        const int maxIterations = 600;
        int iterations = 0;
        while (iterations < maxIterations &&
               instance->asyncJob.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
        {
            if (instance->pollCtx.checkResultPending())
                instance->pollCtx.releaseResults(nvigi::kInferenceExecutionStateCancel);
            iterations++;
        }
        
        if (iterations >= maxIterations)
        {
            NVIGI_LOG_ERROR("Previous async job did not complete");
            instance->state.store(kResultTimedOut);
            instance->reapTimedOutAsyncJob();
            return kResultTimedOut;
        }
        
        instance->asyncJob.get();
        instance->cancelled.store(false);
    }
    
    // Input image is optional: if provided, img2img mode; if absent, txt2img mode
    const nvigi::InferenceDataImage* inputImage{};
    const CpuData* inputCpuData{};
    bool isImg2Img = false;
    
    if (execCtx->inputs->findAndValidateSlot(kSDDataSlotInputImage, &inputImage))
    {
        inputCpuData = castTo<CpuData>(inputImage->bytes);
        if (inputCpuData && inputCpuData->buffer && inputCpuData->sizeInBytes > 0)
        {
            isImg2Img = true;
        }
    }

    auto runtime = findStruct<SDRuntimeParameters>(execCtx->runtimeParameters);
    const SDRuntimeParameters defaultRuntime{};
    const SDRuntimeParameters& runtimeParams = runtime ? *runtime : defaultRuntime;

    float strength = runtimeParams.strength;
    int steps = runtimeParams.steps;
    float cfgScale = runtimeParams.cfgScale;
    int64_t seed = runtimeParams.seed;
    int clipSkip = runtimeParams.clipSkip;
    SDSampleMethod sampleMethod = runtimeParams.sampleMethod;
    SDScheduler scheduler = runtimeParams.scheduler;
    int batchCount = runtimeParams.batchCount;

    if (seed < 0)
    {
        seed = static_cast<int64_t>(time(nullptr));
    }

    if (instance->modelMode == SDModelMode::MarigoldIntrinsics)
    {
        const int sampleSteps = std::max(1, steps);
        const bool sampleMethodConflicts = sampleMethod != SDSampleMethod::eDefault &&
                                           sampleMethod != SDSampleMethod::eDDIM_Trailing;
        const bool schedulerConflicts = scheduler != SDScheduler::eDefault &&
                                        scheduler != SDScheduler::eDiscrete;
        if (sampleMethodConflicts || schedulerConflicts)
        {
            NVIGI_LOG_WARN_ONCE("SD Marigold ignores sampleMethod and scheduler overrides; it always uses DDIM trailing with the discrete scheduler");
        }
        if (!isImg2Img)
        {
            NVIGI_LOG_ERROR("SD model '%s' is a Marigold intrinsics model and requires an input image; text-only generation is not supported",
                            instance->modelName.c_str());
            return kResultInvalidParameter;
        }

        instance->cancelled.store(false);
        instance->progressCtx.execCtx = execCtx;
        instance->progressCtx.lastReportedStep = -1;

        NVIGI_LOG_INFO("SD Marigold intrinsics: input=%dx%dx%d, steps=%d, seed=%lld",
                       inputImage->w,
                       inputImage->h,
                       inputImage->c,
                       sampleSteps,
                       seed);

        auto generateFunc = [instance, execCtx, inputImage, inputCpuData, seed, sampleSteps]() -> nvigi::Result
        {
            sd_set_progress_callback(sdProgressCallback, &instance->progressCtx);
            sd_set_abort_callback(sdAbortCallback, &instance->progressCtx);

            if (instance->cancelled.load())
                return deliverCancellation(execCtx, instance);

            if (inputImage->w <= 0 || inputImage->h <= 0 || inputImage->c <= 0)
            {
                NVIGI_LOG_ERROR("SD Marigold input image dimensions are invalid: %dx%dx%d",
                                inputImage->w,
                                inputImage->h,
                                inputImage->c);
                return kResultInvalidParameter;
            }

            const size_t pixelCount = static_cast<size_t>(inputImage->w) * inputImage->h;
            const size_t expectedSize = pixelCount * inputImage->c;
            if (inputCpuData->sizeInBytes < expectedSize)
            {
                NVIGI_LOG_ERROR("SD Marigold input image buffer is too small: expected %zu bytes, got %zu",
                                expectedSize,
                                inputCpuData->sizeInBytes);
                return kResultInvalidParameter;
            }

            const uint8_t* inputData = static_cast<const uint8_t*>(inputCpuData->buffer);
            std::vector<uint8_t> rgbInput;
            sd_image_t initImage{};
            initImage.width = inputImage->w;
            initImage.height = inputImage->h;
            initImage.channel = 3;

            if (inputImage->c == 3)
            {
                initImage.data = const_cast<uint8_t*>(inputData);
            }
            else
            {
                rgbInput.resize(pixelCount * 3);
                for (size_t i = 0; i < pixelCount; ++i)
                {
                    const uint8_t r = inputData[i * inputImage->c + 0];
                    const uint8_t g = inputImage->c > 1 ? inputData[i * inputImage->c + 1] : r;
                    const uint8_t b = inputImage->c > 2 ? inputData[i * inputImage->c + 2] : r;
                    rgbInput[i * 3 + 0] = r;
                    rgbInput[i * 3 + 1] = g;
                    rgbInput[i * 3 + 2] = b;
                }
                initImage.data = rgbInput.data();
            }

            const sd_tiling_params_t& vaeTilingParams = instance->vaeTilingParams;
            warnVaeTilingRecommendation(vaeTilingParams, instance->width, instance->height);

            sd_image_t* marigoldResults = nullptr;
            int marigoldOutputCount = 0;
            nvigi::Result materialRes = generateMarigoldMaterialMaps(instance,
                                                                     initImage,
                                                                     vaeTilingParams,
                                                                     seed,
                                                                     sampleSteps,
                                                                     &marigoldResults,
                                                                     &marigoldOutputCount);
            if (materialRes == kResultCanceled)
                return deliverCancellation(execCtx, instance);
            if (materialRes != kResultOk)
                return materialRes;

            if (instance->cancelled.load())
            {
                freeSdImages(marigoldResults, marigoldOutputCount);
                return deliverCancellation(execCtx, instance);
            }

            nvigi::Result res = deliverImageResult(&marigoldResults[0],
                                                   &marigoldResults[1],
                                                   &marigoldResults[2],
                                                   execCtx,
                                                   instance,
                                                   nvigi::kInferenceExecutionStateDone);

            freeSdImages(marigoldResults, marigoldOutputCount);
            return res;
        };

#if GGML_USE_CUBLAS
        auto generateWithScope = [instance, &ctx, generateFunc]() -> nvigi::Result {
            instance->cudaContext.pushRuntimeContext();
            if (instance->cudaContext.usingCiG && ctx.icig->getVersion() >= 2)
            {
                nvigi::Result err = ctx.icig->cudaApplyGlobalGpuInferenceSchedulingMode(instance->cuda_streams.data(), instance->cuda_streams.size());
                if (err != kResultOk)
                {
                    if (err == kResultDriverOutOfDate)
                    {
                        NVIGI_LOG_WARN_ONCE("Could not set relative priority of CUDA compute and graphics because the driver is out of date\n");
                    }
                    else
                    {
                        NVIGI_LOG_ERROR("Could not set relative priority of CUDA compute and graphics because a CUDA error occurred.\n");
                    }
                }
                else
                {
                    NVIGI_LOG_INFO("SD CUDA stream debug [evaluate]: CIG scheduling mode applied successfully");
                }
            }
            nvigi::Result res = generateFunc();
            instance->cudaContext.popRuntimeContext();
            return res;
        };
#else
        auto generateWithScope = generateFunc;
#endif

        if (async)
        {
            instance->asyncJob = std::async(std::launch::async, generateWithScope);
            return kResultOk;
        }

        return generateWithScope();
    }

    if (isImg2Img && !instance->supportsImageToImage)
    {
        NVIGI_LOG_ERROR("SD model '%s' does not support image-to-image generation", instance->modelName.c_str());
        return kResultInvalidParameter;
    }
    
    const nvigi::InferenceDataText* promptSlot{};
    const nvigi::InferenceDataText* negPromptSlot{};
    
    if (!execCtx->inputs->findAndValidateSlot(kSDDataSlotPrompt, &promptSlot))
    {
        NVIGI_LOG_ERROR("Prompt slot not found");
        return kResultInvalidParameter;
    }
    
    execCtx->inputs->findAndValidateSlot(kSDDataSlotNegativePrompt, &negPromptSlot);
    
    std::string prompt = promptSlot->getUTF8Text();
    std::string negPrompt = negPromptSlot ? negPromptSlot->getUTF8Text() : "";
    
    if (isImg2Img)
    {
        if (instance->usesReferenceImageEditing)
            NVIGI_LOG_INFO("SD reference-image edit: prompt='%s', steps=%d, cfg=%.1f, seed=%lld",
                           prompt.c_str(), steps, cfgScale, seed);
        else
            NVIGI_LOG_INFO("SD img2img: prompt='%s', strength=%.2f, steps=%d, cfg=%.1f, seed=%lld",
                           prompt.c_str(), strength, steps, cfgScale, seed);
        NVIGI_LOG_INFO("SD input image: %dx%d, %d channels, %zu bytes", 
                       inputImage->w, inputImage->h, inputImage->c, inputCpuData->sizeInBytes);
    }
    else
    {
        NVIGI_LOG_INFO("SD txt2img: prompt='%s', size=%dx%d, steps=%d, cfg=%.1f, seed=%lld",
                          prompt.c_str(), instance->width, instance->height, steps, cfgScale, seed);
    }
    
    instance->cancelled.store(false);
    instance->progressCtx.execCtx = execCtx;
    instance->progressCtx.lastReportedStep = -1;
    
    auto generateFunc = [instance, execCtx, inputImage, inputCpuData, isImg2Img, prompt, negPrompt,
                         strength, steps, cfgScale, seed, clipSkip, sampleMethod, scheduler, batchCount]() -> nvigi::Result
    {
        sd_set_progress_callback(sdProgressCallback, &instance->progressCtx);
        sd_set_abort_callback(sdAbortCallback, &instance->progressCtx);

        if (instance->cancelled.load())
            return deliverCancellation(execCtx, instance);

        bool hasAlpha = false;
        size_t pixelCount = 0;
        std::vector<uint8_t> alphaChannel;
        std::vector<uint8_t> rgbInput;
        sd_image_t inputImageView{};
        
        sd_img_gen_params_t genParams;
        sd_img_gen_params_init(&genParams);

        genParams.prompt = prompt.c_str();
        genParams.negative_prompt = negPrompt.empty() ? nullptr : negPrompt.c_str();
        genParams.seed = seed;
        genParams.batch_count = batchCount;
        genParams.clip_skip = clipSkip;
        
        sample_method_t effectiveSampleMethod = sampleMethod == SDSampleMethod::eDefault
            ? sd_get_default_sample_method(instance->sdCtx)
            : static_cast<sample_method_t>(sampleMethod);
        genParams.sample_params.sample_method = effectiveSampleMethod;
        genParams.sample_params.scheduler = scheduler == SDScheduler::eDefault
            ? sd_get_default_scheduler(instance->sdCtx, effectiveSampleMethod)
            : static_cast<scheduler_t>(scheduler);
        genParams.sample_params.sample_steps = steps;
        genParams.sample_params.guidance.txt_cfg = cfgScale;
        
        if (isImg2Img)
        {
            // img2img mode: use input image
            hasAlpha = (inputImage->c == 4);
            pixelCount = static_cast<size_t>(inputImage->w) * inputImage->h;
            const uint8_t* inputData = static_cast<const uint8_t*>(inputCpuData->buffer);
            
            if (hasAlpha)
            {
                NVIGI_LOG_VERBOSE("Input image has alpha channel - preserving for output");
                alphaChannel.resize(pixelCount);
                rgbInput.resize(pixelCount * 3);
                
                for (size_t i = 0; i < pixelCount; i++)
                {
                    rgbInput[i * 3 + 0] = inputData[i * 4 + 0];
                    rgbInput[i * 3 + 1] = inputData[i * 4 + 1];
                    rgbInput[i * 3 + 2] = inputData[i * 4 + 2];
                    alphaChannel[i] = inputData[i * 4 + 3];
                }
            }
            
            inputImageView.width = inputImage->w;
            inputImageView.height = inputImage->h;
            inputImageView.channel = hasAlpha ? 3 : inputImage->c;
            inputImageView.data = hasAlpha ? rgbInput.data() : const_cast<uint8_t*>(inputData);

            genParams.width = inputImageView.width;
            genParams.height = inputImageView.height;
            if (instance->usesReferenceImageEditing)
            {
                genParams.ref_images = &inputImageView;
                genParams.ref_images_count = 1;
                NVIGI_LOG_INFO("SD generate_image params (reference edit): ref_image=%dx%dx%d, data=%p, steps=%d",
                               inputImageView.width, inputImageView.height, inputImageView.channel,
                               (void*)inputImageView.data, genParams.sample_params.sample_steps);
            }
            else
            {
                genParams.init_image = inputImageView;
                genParams.strength = strength;
                NVIGI_LOG_INFO("SD generate_image params (img2img): init_image=%dx%dx%d, data=%p, strength=%.2f, steps=%d",
                               genParams.init_image.width, genParams.init_image.height, genParams.init_image.channel,
                               (void*)genParams.init_image.data, genParams.strength, genParams.sample_params.sample_steps);
            }
        }
        else
        {
            // txt2img mode: no input image, use configured dimensions
            genParams.width = instance->width;
            genParams.height = instance->height;
            genParams.strength = 0.0f;

            NVIGI_LOG_INFO("SD generate_image params (txt2img): size=%dx%d, steps=%d",
                           genParams.width, genParams.height, genParams.sample_params.sample_steps);
        }

        genParams.vae_tiling_params = instance->vaeTilingParams;
        NVIGI_LOG_INFO("SD VAE tiling params: enabled=%s, tile=%dx%d, relative=%.3fx%.3f, overlap=%.3f",
                       genParams.vae_tiling_params.enabled ? "true" : "false",
                       genParams.vae_tiling_params.tile_size_x,
                       genParams.vae_tiling_params.tile_size_y,
                       genParams.vae_tiling_params.rel_size_x,
                       genParams.vae_tiling_params.rel_size_y,
                       genParams.vae_tiling_params.target_overlap);
        warnVaeTilingRecommendation(genParams.vae_tiling_params, genParams.width, genParams.height);

        sd_cancel_generation(instance->sdCtx, SD_CANCEL_RESET);
        sd_image_t* results = nullptr;
        int resultCount = 0;
        const bool generationSucceeded = generate_image(instance->sdCtx, &genParams, &results, &resultCount);

#if GGML_USE_CUBLAS
        cudaError_t cudaSyncErr = cudaDeviceSynchronize();
        if (cudaSyncErr != cudaSuccess)
        {
            NVIGI_LOG_ERROR("SD CUDA error after generate_image: %s", cudaGetErrorString(cudaSyncErr));
            freeSdImages(results, resultCount);
            return kResultInvalidState;
        }
#endif
        
        if (instance->cancelled.load())
        {
            NVIGI_LOG_VERBOSE("SD generation was cancelled");
            freeSdImages(results, resultCount);
            return deliverCancellation(execCtx, instance);
        }

        if (!generationSucceeded || !results || resultCount <= 0)
        {
            NVIGI_LOG_ERROR("SD image generation failed");
            freeSdImages(results, resultCount);
            return kResultInvalidState;
        }
        
        sd_image_t finalResult = results[0];
        std::vector<uint8_t> rgbaOutput;
        
        const bool alphaDimensionsMatch = isImg2Img &&
                                          results[0].width == static_cast<uint32_t>(inputImage->w) &&
                                          results[0].height == static_cast<uint32_t>(inputImage->h);
        if (isImg2Img && hasAlpha && alphaDimensionsMatch && results[0].data && results[0].channel == 3)
        {
            NVIGI_LOG_VERBOSE("Combining SD output with original alpha channel");
            rgbaOutput.resize(pixelCount * 4);
            
            const uint8_t* rgbData = results[0].data;
            for (size_t i = 0; i < pixelCount; i++)
            {
                rgbaOutput[i * 4 + 0] = rgbData[i * 3 + 0];
                rgbaOutput[i * 4 + 1] = rgbData[i * 3 + 1];
                rgbaOutput[i * 4 + 2] = rgbData[i * 3 + 2];
                rgbaOutput[i * 4 + 3] = alphaChannel[i];
            }
            
            finalResult.data = rgbaOutput.data();
            finalResult.channel = 4;
        }
        else if (isImg2Img && hasAlpha && !alphaDimensionsMatch)
        {
            NVIGI_LOG_WARN("SD output size changed from %dx%d to %ux%u; alpha channel was not reattached",
                           inputImage->w, inputImage->h, results[0].width, results[0].height);
        }

        nvigi::Result res = deliverImageResult(&finalResult, nullptr, nullptr, execCtx, instance, nvigi::kInferenceExecutionStateDone);

        freeSdImages(results, resultCount);
        
        return res;
    };
    
#if GGML_USE_CUBLAS
    auto generateWithScope = [instance, &ctx, generateFunc]() -> nvigi::Result {
        instance->cudaContext.pushRuntimeContext();
        if (instance->cudaContext.usingCiG && ctx.icig->getVersion() >= 2)
        {
            nvigi::Result err = ctx.icig->cudaApplyGlobalGpuInferenceSchedulingMode(instance->cuda_streams.data(), instance->cuda_streams.size());
            if (err != kResultOk)
            {
                if (err == kResultDriverOutOfDate)
                {
                    NVIGI_LOG_WARN_ONCE("Could not set relative priority of CUDA compute and graphics because the driver is out of date\n");
                }
                else
                {
                    NVIGI_LOG_ERROR("Could not set relative priority of CUDA compute and graphics because a CUDA error occurred.\n");
                }
            }
            else
            {
                NVIGI_LOG_INFO("SD CUDA stream debug [evaluate]: CIG scheduling mode applied successfully");
            }
        }
        nvigi::Result res = generateFunc();
        instance->cudaContext.popRuntimeContext();
        return res;
    };
#else
    auto generateWithScope = generateFunc;
#endif

    if (async)
    {
        instance->asyncJob = std::async(std::launch::async, generateWithScope);
        return kResultOk;
    }
    else
    {
        return generateWithScope();
    }
}

nvigi::Result sdGetResults(nvigi::InferenceExecutionContext* execCtx, bool wait, nvigi::InferenceExecutionState* state)
{
    if (!execCtx || !execCtx->instance)
        return kResultInvalidParameter;
    
    auto instance = static_cast<sd::InferenceContext*>(execCtx->instance->data);
    return instance->pollCtx.getResults(wait, state);
}

nvigi::Result sdReleaseResults(nvigi::InferenceExecutionContext* execCtx, nvigi::InferenceExecutionState state)
{
    if (!execCtx || !execCtx->instance)
        return kResultInvalidParameter;
    
    auto instance = static_cast<sd::InferenceContext*>(execCtx->instance->data);
    return instance->pollCtx.releaseResults(state);
}

nvigi::Result sdCancelAsyncEvaluation(nvigi::InferenceExecutionContext* execCtx)
{
    if (!execCtx || !execCtx->instance)
        return kResultInvalidParameter;
    
    auto instance = static_cast<sd::InferenceContext*>(execCtx->instance->data);
    
    if (!instance->asyncJob.valid())
    {
        NVIGI_LOG_WARN("cancelAsyncEvaluation called but no async job is running");
        return kResultNoImplementation;
    }
    
    instance->cancelled.store(true);
    sd_cancel_generation(instance->sdCtx, SD_CANCEL_ALL);
    
    const int maxIterations = 600;
    int iterations = 0;
    while (iterations < maxIterations &&
           instance->asyncJob.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
    {
        if (instance->pollCtx.checkResultPending())
            instance->pollCtx.releaseResults(nvigi::kInferenceExecutionStateCancel);
        iterations++;
    }
    
    if (iterations < maxIterations)
    {
        return instance->asyncJob.get();
    }
    else
    {
        NVIGI_LOG_WARN("Async job timed out during cancellation");
        instance->state.store(kResultTimedOut);
        instance->reapTimedOutAsyncJob();
        return kResultTimedOut;
    }
}

//=============================================================================
// Exception Handling Wrappers
//=============================================================================

nvigi::Result createInstance(const nvigi::NVIGIParameter* params, nvigi::InferenceInstance** instance)
{
    NVIGI_CATCH_EXCEPTION(sdCreateInstance(params, instance));
}

nvigi::Result destroyInstance(const nvigi::InferenceInstance* instance)
{
    NVIGI_CATCH_EXCEPTION(sdDestroyInstance(instance));
}

nvigi::Result getCapsAndRequirements(nvigi::NVIGIParameter** modelInfo, const nvigi::NVIGIParameter* params)
{
    NVIGI_CATCH_EXCEPTION(sdGetCapsAndRequirements(modelInfo, params));
}

nvigi::Result evaluate(nvigi::InferenceExecutionContext* execCtx)
{
    NVIGI_CATCH_EXCEPTION(sdEvaluate(execCtx, false));
}

nvigi::Result evaluateAsync(nvigi::InferenceExecutionContext* execCtx)
{
    NVIGI_CATCH_EXCEPTION(sdEvaluate(execCtx, true));
}

nvigi::Result getResults(nvigi::InferenceExecutionContext* execCtx, bool wait, nvigi::InferenceExecutionState* state)
{
    NVIGI_CATCH_EXCEPTION(sdGetResults(execCtx, wait, state));
}

nvigi::Result releaseResults(nvigi::InferenceExecutionContext* execCtx, nvigi::InferenceExecutionState state)
{
    NVIGI_CATCH_EXCEPTION(sdReleaseResults(execCtx, state));
}

nvigi::Result cancelAsyncEvaluation(nvigi::InferenceExecutionContext* execCtx)
{
    NVIGI_CATCH_EXCEPTION(sdCancelAsyncEvaluation(execCtx));
}

//=============================================================================
// Plugin Entry Points
//=============================================================================

Result nvigiPluginGetInfo(framework::IFramework* framework, nvigi::plugin::PluginInfo** _info)
{
    auto& ctx = (*sd::getContext());
    
    if (!plugin::internalPluginSetup(framework)) return kResultInvalidState;
    
    auto& info = plugin::getContext()->info;
    *_info = &info;
    
    info.id = sd::getFeatureId(nullptr);
    info.description = "ggml backend implementation for the 'sd' inference";
    info.author = "NVIDIA";
    info.build = GIT_BRANCH_AND_LAST_COMMIT;
    info.interfaces = { plugin::getInterfaceInfo<IStableDiffusion>() };
    
    info.minOS = { NVIGI_DEF_MIN_OS_MAJOR, NVIGI_DEF_MIN_OS_MINOR, NVIGI_DEF_MIN_OS_BUILD };

    info.minGPUArch = {};
    info.minDriver = {};

    if (!framework::getInterface(framework, nvigi::core::framework::kId, &ctx.isystem))
    {
        NVIGI_LOG_ERROR("Missing core interface 'nvigi::system::ISystem'");
        return kResultInvalidState;
    }

    bool hasNVAdapter = false;
    const nvigi::system::SystemCaps* caps = ctx.isystem->getSystemCaps();
    for (uint32_t i = 0; i < caps->adapterCount; i++)
    {
        const nvigi::system::Adapter* adapter = caps->adapters[i];
        if (adapter->vendor == VendorId::eNVDA)
        {
            hasNVAdapter = true;
            break;
        }
    }

#ifdef GGML_USE_CUBLAS
    info.minDriver = { NVIGI_CUDA_MIN_DRIVER_MAJOR, NVIGI_CUDA_MIN_DRIVER_MINOR, NVIGI_CUDA_MIN_DRIVER_BUILD };
    info.minGPUArch = { NVIGI_CUDA_MIN_GPU_ARCH };
    info.requiredVendor = VendorId::eNVDA;
#elif defined(GGML_USE_D3D12)
    info.requiredVendor = VendorId::eAny;
    if (hasNVAdapter)
    {
        info.minGPUArch = { NVIGI_CUDA_MIN_GPU_ARCH };
        info.minDriver = { NVIGI_D3D12_MIN_DRIVER_MAJOR, NVIGI_D3D12_MIN_DRIVER_MINOR, NVIGI_D3D12_MIN_DRIVER_BUILD };
        info.requiredVendor = VendorId::eNVDA;
    }
#elif defined(GGML_USE_VULKAN)
    info.requiredVendor = VendorId::eAny;
#else
    info.requiredVendor = nvigi::VendorId::eNone;
#endif

    framework::releaseInterface(plugin::getContext()->framework, nvigi::core::framework::kId, ctx.isystem);
    ctx.isystem = nullptr;

    // ggml plugin - add system requirements
#ifndef NVIGI_ARM64
    info.minSystemFlags |= SystemFlags::eAVX2;
#endif

    return kResultOk;
}

Result nvigiPluginRegister(framework::IFramework* framework)
{
    if (!plugin::internalPluginSetup(framework)) return kResultInvalidState;
    
    auto& ctx = (*sd::getContext());
    
    ctx.feature = sd::getFeatureId(nullptr);

#if GGML_USE_CUBLAS
    if (!framework::getInterface(plugin::getContext()->framework, plugin::hwi::cuda::kId, &ctx.icig))
    {
        NVIGI_LOG_ERROR("Missing interface from 'nvigi.plugin.hwi.cuda'");
        return kResultMissingInterface;
    }
#elif defined(GGML_USE_D3D12)
    if (!framework::getInterface(framework, nvigi::core::framework::kId, &ctx.isystem))
    {
        NVIGI_LOG_ERROR("Missing core interface 'nvigi::system::ISystem'");
        return kResultMissingInterface;
    }
#endif
    
    ctx.api.createInstance = sd::createInstance;
    ctx.api.destroyInstance = sd::destroyInstance;
    ctx.api.getCapsAndRequirements = sd::getCapsAndRequirements;
    
    framework->addInterface(ctx.feature, &ctx.api, 0);
    
    ctx.polledApi.getResults = sd::getResults;
    ctx.polledApi.releaseResults = sd::releaseResults;
    framework->addInterface(ctx.feature, &ctx.polledApi, 0);
    
    return kResultOk;
}

Result nvigiPluginDeregister()
{
    auto& ctx = (*sd::getContext());
    
    ai::freeCommonCapsAndRequirements(ctx.capsData);

#if GGML_USE_CUBLAS
    if (ctx.icig && plugin::getContext() && plugin::getContext()->framework)
    {
        framework::releaseInterface(plugin::getContext()->framework, plugin::hwi::cuda::kId, ctx.icig);
        ctx.icig = nullptr;
    }
#elif defined(GGML_USE_D3D12)
    if (ctx.iscg && plugin::getContext() && plugin::getContext()->framework)
    {
        framework::releaseInterface(plugin::getContext()->framework, plugin::hwi::d3d12::kId, ctx.iscg);
        ctx.iscg = nullptr;
    }
    if (ctx.isystem && plugin::getContext() && plugin::getContext()->framework)
    {
        framework::releaseInterface(plugin::getContext()->framework, nvigi::core::framework::kId, ctx.isystem);
        ctx.isystem = nullptr;
    }
#endif

#if defined(GGML_USE_VULKAN) || defined(GGML_USE_D3D12)
    ggml_vk_backend_free();
#endif

    return kResultOk;
}

NVIGI_EXPORT void* nvigiPluginGetFunction(const char* functionName)
{
    NVIGI_EXPORT_FUNCTION(nvigiPluginGetInfo);
    NVIGI_EXPORT_FUNCTION(nvigiPluginRegister);
    NVIGI_EXPORT_FUNCTION(nvigiPluginDeregister);
    
    return nullptr;
}

} // namespace sd
} // namespace nvigi
