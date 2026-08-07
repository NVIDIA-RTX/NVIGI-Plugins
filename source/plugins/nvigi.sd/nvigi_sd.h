// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once

#include "nvigi_ai.h"

namespace nvigi
{
namespace plugin::sd::ggml::cuda
{
constexpr PluginID kId = { {0x7a3b8c1d, 0x4e5f, 0x6a7b, {0x8c, 0x9d, 0x0e, 0x1f, 0x2a, 0x3b, 0x4c, 0x5d}}, 0x1a2b3c }; // {7A3B8C1D-4E5F-6A7B-8C9D-0E1F2A3B4C5D} [nvigi.plugin.sd.ggml.cuda]
}
namespace plugin::sd::ggml::vulkan
{
constexpr PluginID kId = { {0x8b4c9d2e, 0x5f60, 0x7b8c, {0x9d, 0xae, 0x1f, 0x20, 0x3b, 0x4c, 0x5d, 0x6e}}, 0x2b3c4d }; // {8B4C9D2E-5F60-7B8C-9DAE-1F203B4C5D6E} [nvigi.plugin.sd.ggml.vulkan]
}
namespace plugin::sd::ggml::d3d12
{
constexpr PluginID kId = { {0x9c5dae3f, 0x6071, 0x8c9d, {0xae, 0xbf, 0x20, 0x31, 0x4c, 0x5d, 0x6e, 0x7f}}, 0x3c4d5e }; // {9C5DAE3F-6071-8C9D-AEBF-20314C5D6E7F} [nvigi.plugin.sd.ggml.d3d12]
}

// Data slot names for Stable Diffusion plugin
constexpr const char* kSDDataSlotInputImage = "input_image";      // Optional: if provided, img2img; if absent, txt2img
constexpr const char* kSDDataSlotPrompt = "prompt";
constexpr const char* kSDDataSlotNegativePrompt = "negative_prompt";
constexpr const char* kSDDataSlotOutputImage = "output_image";
constexpr const char* kSDDataSlotOutputRoughnessImage = "output_roughness_image";
constexpr const char* kSDDataSlotOutputMetallicImage = "output_metallic_image";

// SD-specific model capability flags returned via CommonCapabilitiesAndRequirements::modelFlags.
constexpr ModelFlags kSDModelFlagSupportsTextToImage = 1u << 16;
constexpr ModelFlags kSDModelFlagSupportsImageToImage = 1u << 17;
constexpr ModelFlags kSDModelFlagSupportsMaterialMaps = 1u << 18;
constexpr ModelFlags kSDModelFlagUsesReferenceImageEditing = 1u << 19;

// Sampling methods (matches stable-diffusion.cpp sample_method_t)
enum class SDSampleMethod : int32_t
{
    eDefault = -1, // Let stable-diffusion.cpp choose the sampler
    eEuler = 0,
    eEulerA = 1,
    eHeun = 2,
    eDPM2 = 3,
    eDPMPP2S_A = 4,
    eDPMPP2M = 5,
    eDPMPP2Mv2 = 6,
    eIPNDM = 7,
    eIPNDM_V = 8,
    eLCM = 9,
    eDDIM_Trailing = 10,
    eTCD = 11,
    eRESMultistep = 12,
    eRES2S = 13,
    eERSDE = 14,
    eEulerCFGPP = 15,
    eEulerACFGPP = 16,
    eEulerGE = 17,
    eCount
};

// Schedulers (matches stable-diffusion.cpp scheduler_t)
enum class SDScheduler : int32_t
{
    eDefault = -1, // Let stable-diffusion.cpp choose the scheduler
    eDiscrete = 0,
    eKarras = 1,
    eExponential = 2,
    eAYS = 3,
    eGITS = 4,
    eSGMUniform = 5,
    eSimple = 6,
    eSmoothstep = 7,
    eKLOptimal = 8,
    eLCM = 9,
    eBongTangent = 10,
    eLTX2 = 11,
    eLogitNormal = 12,
    eFlux2 = 13,
    eFlux = 14,
    eBeta = 15,
    eCount
};

//! Explicit VAE tiling parameters. Tiling is disabled by default.
//! Relative sizes take precedence over absolute tile sizes when greater than zero.
struct alignas(8) SDVaeTilingParameters {
    bool enabled = false;
    bool temporalTiling = false;
    int32_t tileSizeX = 16;
    int32_t tileSizeY = 16;
    float targetOverlap = 0.5f;
    float relativeSizeX = 0.0f;
    float relativeSizeY = 0.0f;
    const char* extraTilingArgs = nullptr;
};

//! Stable Diffusion Creation Parameters
//!
//! {A1B2C3D4-E5F6-7890-ABCD-EF1234567890}
struct alignas(8) SDCreationParameters {
    SDCreationParameters() {};
    NVIGI_UID(UID({ 0xa1b2c3d4, 0xe5f6, 0x7890, {0xab, 0xcd, 0xef, 0x12, 0x34, 0x56, 0x78, 0x90} }), kStructVersion1);

    int32_t width = 512;                    // Default output width
    int32_t height = 512;                   // Default output height
    int32_t nThreads = 1;                   // CPU threads (-1 = auto)
    bool flashAttention = true;             // Enable flash attention for diffusion

    const char* maxVRAM = nullptr;           // GiB budget or backend assignment spec; null derives it from CommonCreationParameters::vramBudgetMB
    const char* backend = nullptr;           // Runtime backend assignment, e.g. "vae=cpu,diffusion=cuda0"
    const char* paramsBackend = nullptr;     // Parameter backend assignment, e.g. "*=cpu" or "diffusion=disk"
    bool streamLayers = false;               // Stream layers while using maxVRAM graph segmentation
    bool eagerLoad = false;                  // Load all parameters into their parameter backends at context creation
    bool enableMmap = true;                  // Use memory-mapped model files when supported

    SDVaeTilingParameters vaeTiling{};       // Fixed VAE tiling configuration used for warmup and inference
};

NVIGI_VALIDATE_STRUCT(SDCreationParameters)

//! Stable Diffusion Runtime Parameters
//!
//! {B2C3D4E5-F6A7-8901-BCDE-F12345678901}
struct alignas(8) SDRuntimeParameters {
    SDRuntimeParameters() {};
    NVIGI_UID(UID({ 0xb2c3d4e5, 0xf6a7, 0x8901, {0xbc, 0xde, 0xf1, 0x23, 0x45, 0x67, 0x89, 0x01} }), kStructVersion1);
    
    float strength = 0.6f;                 // img2img strength (0.0-1.0), lower = more similar to input (ignored for txt2img)
    int32_t steps = 4;                     // Number of sampling steps
    float cfgScale = 1.0f;                  // CFG scale (classifier-free guidance)
    int64_t seed = -1;                      // Random seed (-1 = random)
    int32_t clipSkip = 1;                   // CLIP skip layers (1 = no skip)
    SDSampleMethod sampleMethod = SDSampleMethod::eDefault;  // Sampling method (ignored by marigold_intrinsics models)
    SDScheduler scheduler = SDScheduler::eDefault;           // Noise scheduler (ignored by marigold_intrinsics models)
    int32_t batchCount = 1;                 // Number of images to generate
};

NVIGI_VALIDATE_STRUCT(SDRuntimeParameters)

//! Stable Diffusion Interface
//!
//! Supports both txt2img (prompt only) and img2img (prompt + input image) modes.
//! Uses the standard InferenceInterface for create/destroy/evaluate operations.
//!
using IStableDiffusion = InferenceInterface;

}
