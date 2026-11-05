// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <d3d12.h>
#include <dxgi.h>
#include <dxgi1_5.h>

#include <donut/app/DeviceManager.h>
#include <nvrhi/nvrhi.h>

#include <nvigi.h>
#include <nvigi_hwi_common.h>
#include <nvigi_types.h>
#include <nvigi_vulkan.h>

#include "cxx_wrappers/core.hpp"
#include "cxx_wrappers/d3d12.hpp"
#include "cxx_wrappers/vulkan.hpp"
#include "cxx_wrappers/sd/sd.hpp"
#include "Vram.hpp"

namespace donut::engine
{
class Scene;
struct LoadedTexture;
struct Material;
}

namespace donut::vfs
{
class IFileSystem;
}

namespace nvigi
{
struct IHWICommon;
struct IHWICuda;
}

class SDContext
{
public:
    enum class ModelStatus
    {
        AvailableLocally,
        AvailableManualDownload,
        Unavailable
    };

    struct PluginModelInfo
    {
        std::string modelName;
        std::string pluginName;
        std::string caption;
        std::string guid;
        std::string modelRoot;
        size_t vram = 0;
        std::string backend;
        ModelStatus modelStatus = ModelStatus::Unavailable;
        bool supportsTextToImage = true;
        bool supportsImageToImage = true;
        bool supportsMaterialMaps = false;
        bool usesReferenceImageEditing = false;
    };

    using PluginModelInfoPtr = std::shared_ptr<PluginModelInfo>;

    struct PluginBackendChoices
    {
        std::string nvidia;
        std::string gpu;
    };

    struct StageInfo
    {
        PluginModelInfoPtr info;
        std::map<std::string, std::vector<PluginModelInfoPtr>> pluginModels;
        PluginBackendChoices choices;
        size_t vramBudget = 0;
        bool automaticBackendSelection = false;
    };

    struct AssetInfo
    {
        std::string materialName;
        std::string texturePath;
        std::shared_ptr<donut::engine::Material> material;
        nvrhi::TextureHandle originalTextureHandle;
        nvrhi::TextureHandle generatedTextureHandle;
        std::shared_ptr<donut::engine::LoadedTexture> originalMetalRoughOrSpecularTexture;
        std::shared_ptr<donut::engine::LoadedTexture> generatedMaterialTexture;
        nvrhi::TextureHandle generatedMaterialTextureHandle;
        bool originalUseSpecularGlossModel = false;
        bool originalEnableMetalRoughOrSpecularTexture = true;
        bool originalMetalnessInRedChannel = false;
        float originalMetalness = 0.f;
        float originalRoughness = 0.f;
        bool materialMapsModified = false;
        bool useGeneratedMaterialMaps = false;
        bool modified = false;
    };

    static SDContext& Get();

    SDContext(const SDContext&) = delete;
    SDContext(SDContext&&) = delete;
    SDContext& operator=(const SDContext&) = delete;
    SDContext& operator=(SDContext&&) = delete;

    bool InitializePreDeviceManager(nvrhi::GraphicsAPI api, int argc, const char* const* argv);
    bool InitializePreDeviceCreate(
        donut::app::DeviceManager* deviceManager,
        donut::app::DeviceCreationParameters& params);
    void SetDevice(nvrhi::IDevice* device);
    bool InitializePostDevice();
    void Shutdown();

    bool IsCIGEnabled() const { return m_useCiG; }

    void BuildControlUI();
    void BuildAssetEditorUI(
        donut::engine::Scene* scene,
        nvrhi::IDevice* device,
        std::shared_ptr<donut::vfs::IFileSystem> rootFs,
        std::function<void()> invalidateMaterialCaches = nullptr,
        std::function<void(const AssetInfo&)> assetSelected = nullptr);

    bool GetVRAMStats(size_t& current, size_t& budget) const;
    static void PresentEnd(donut::app::DeviceManager& manager, uint32_t frameIndex);

private:
    SDContext() = default;
    ~SDContext() = default;

    bool CheckPluginCompat(nvigi::PluginID id, const std::string& name) const;
    bool AddSDPlugin(const std::string& backend);
    bool SelectAutoPlugin(
        const StageInfo& stage,
        const std::vector<PluginModelInfoPtr>& options,
        PluginModelInfoPtr& model) const;
    PluginModelInfoPtr SelectDefaultModel(StageInfo& stage, bool preferFlux);
    bool ModelsComboBox(
        const std::string& label,
        bool automatic,
        StageInfo& stage,
        PluginModelInfoPtr& value);
    void BuildOptionsUI();

    void InitializeSDInstance();
    void InitializeMaterialInstance();
    void ShutdownSD();
    void RestartSDInstances();
    void LoadSelectedModels();
    void ReloadImageModel(PluginModelInfoPtr model);
    void ReloadMaterialModel(PluginModelInfoPtr model);

    void RefreshAssetList(donut::engine::Scene* scene);
    void RunGenerate(int assetIndex, const std::string& prompt);
    void SetAssetMaterialMaps(int assetIndex, bool useGeneratedMaps);
    void ApplyGenerateResult();
    void RevertAsset(int assetIndex);

    void FramerateLimit();

    struct Timer
    {
        void Start();
        void Stop();
        double GetElapsedMilliseconds() const;

        bool running = false;
        std::chrono::high_resolution_clock::time_point baseTime;
        std::chrono::high_resolution_clock::duration totalTime{};
    };

    struct GenerateResult
    {
        nvigi::sd::Image image;
        nvigi::sd::Image roughness;
        nvigi::sd::Image metallic;
        int assetIndex = -1;
        bool succeeded = false;
        bool ready = false;
    };

    StageInfo m_sd;
    StageInfo m_material;
    bool m_sdPluginAvailable = false;
    std::unique_ptr<nvigi::sd::Instance> m_sdInstance;
    std::unique_ptr<nvigi::sd::Instance> m_materialInstance;

    std::vector<AssetInfo> m_assets;
    int m_selectedAsset = -1;
    char m_prompt[512] = "make it cartoonish";
    nvigi::sd::RuntimeConfig m_runtimeConfig;
    bool m_paramsOnCpu = false;
    bool m_txt2ImgMode = false;
    bool m_generateMaterialMaps = false;
    int m_materialSteps = 2;
    bool m_applyToAll = false;
    int m_batchNextIndex = -1;
    int m_batchTotal = 0;
    bool m_batchPendingStart = false;
    std::atomic<bool> m_sdReady = false;
    std::atomic<bool> m_materialReady = false;
    std::atomic<bool> m_loading = false;
    std::atomic<bool> m_generating = false;
    bool m_assetsPopulated = false;

    GenerateResult m_generateResult;
    std::mutex m_resultMutex;
    std::shared_ptr<donut::vfs::IFileSystem> m_rootFs;
    std::function<void()> m_invalidateMaterialCaches;
    std::unique_ptr<std::thread> m_workerThread;

    nvrhi::IDevice* m_device = nullptr;
    nvrhi::RefCountPtr<ID3D12CommandQueue> m_d3d12Queue;
    nvrhi::RefCountPtr<ID3D12CommandQueue> m_d3d12ComputeQueue;
    nvrhi::RefCountPtr<ID3D12CommandQueue> m_d3d12CopyQueue;
    nvigi::samples::VideoMemoryInfo m_videoMemory;
    nvigi::d3d12::D3D12Config m_d3d12Config{};
    nvigi::vulkan::VulkanConfig m_vulkanConfig{};

    std::string m_appPath;
    std::string m_modelsPath;
    std::string m_logPath;
    nvrhi::GraphicsAPI m_api = nvrhi::GraphicsAPI::D3D12;
    int m_adapter = -1;
    size_t m_maxVRAMMb = 0;
    bool m_hasVRAMBudget = false;
    bool m_useCiG = true;
    bool m_skipModelLoad = false;
    uint32_t m_schedulingMode = nvigi::SchedulingMode::kPrioritizeCompute;

    bool m_framerateLimiting = false;
    int m_targetFramerate = 60;
    Timer m_framerateTimer;

    std::unique_ptr<nvigi::Core> m_core;
    std::unique_ptr<nvigi::IHWICuda, std::function<void(nvigi::IHWICuda*)>> m_cig;
    std::unique_ptr<nvigi::IHWICommon, std::function<void(nvigi::IHWICommon*)>> m_hwiCommon;
};
