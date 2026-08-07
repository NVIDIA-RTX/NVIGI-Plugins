// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#define _SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING 1

#include "SDContext.h"

#include <algorithm>
#include <codecvt>
#include <cstring>
#include <filesystem>
#include <locale>

#include <Windows.h>
#include <timeapi.h>

#include <donut/core/log.h>
#include <nvigi_hwi_cuda.h>
namespace nvigi::security
{
bool verifyEmbeddedSignature(const wchar_t* filePath);
}

#include "nvtx3/nvtx3.hpp"

namespace fs = std::filesystem;

namespace
{
void ConfigureRuntime(
    nvigi::sd::RuntimeConfig& runtime,
    const SDContext::PluginModelInfoPtr&)
{
    runtime.set_sample_method(nvigi::SDSampleMethod::eDefault);
    runtime.set_scheduler(nvigi::SDScheduler::eDefault);
}

void ConfigureModel(
    nvigi::sd::ModelConfig& config,
    const SDContext::PluginModelInfoPtr& info)
{
    // Enable vae tiling for all backends to reduce peak VRAM.
    // If enough VRAM, disable it to get better performance.
    config.vae_tiling.enabled = info != nullptr;
    config.vae_tiling.tileSizeX = config.vae_tiling.enabled ? 16 : 0;
    config.vae_tiling.tileSizeY = config.vae_tiling.enabled ? 16 : 0;
}

nvigi::vulkan::VulkanConfig MakeVulkanConfigForBackend(
    const nvigi::vulkan::VulkanConfig& rendererConfig,
    const std::string& backend,
    bool useCiG)
{
    if (backend == "cuda" && useCiG)
        return rendererConfig;

    nvigi::vulkan::VulkanConfig config{};
    if (backend == "vulkan")
        config.physical_device = rendererConfig.physical_device;
    return config;
}
}

bool SDContext::InitializePreDeviceManager(
    nvrhi::GraphicsAPI api,
    int argc,
    const char* const* argv)
{
    m_api = api;

#ifdef NVIGI_PRODUCTION
    bool checkSignature = true;
#else
    bool checkSignature = false;
#endif

    for (int i = 1; i < argc; ++i)
    {
        if (!std::strcmp(argv[i], "-pathToModels") && i + 1 < argc)
            m_modelsPath = argv[++i];
        else if (!std::strcmp(argv[i], "-noSigCheck"))
            checkSignature = false;
        else if (!std::strcmp(argv[i], "-logToFile") && i + 1 < argc)
            m_logPath = argv[++i];
        else if (!std::strcmp(argv[i], "-noCiG") || !std::strcmp(argv[i], "-noCIG"))
            m_useCiG = false;
        else if (!std::strcmp(argv[i], "-skipLoad") || !std::strcmp(argv[i], "-noLoad"))
            m_skipModelLoad = true;
    }

#ifdef _M_ARM64
    donut::log::info("Compiled for Native ARM64 - disabling CiG\n");
    m_useCiG = false;
#else
    // Detect if the process is running under WoW64 (32-bit process on 64-bit Windows) and disable CIG if so.
    HMODULE hKernel32 = GetModuleHandle(TEXT("kernel32.dll"));
    if (hKernel32)
    {
        typedef BOOL (*IsWow64Process2Type)(HANDLE, USHORT *, USHORT *);
        IsWow64Process2Type IsWow64Process2Ptr = (IsWow64Process2Type)GetProcAddress(hKernel32, "IsWow64Process2");
        if (IsWow64Process2Ptr)
        {
            HANDLE process = GetCurrentProcess();
            USHORT processMachine = 0;
            USHORT nativeMachine = 0;
            if (IsWow64Process2Ptr(process, &processMachine, &nativeMachine))
            {
                if (nativeMachine == IMAGE_FILE_MACHINE_ARM64)
                {
                    donut::log::info("Running emulated on ARM64 - disabling CiG\n");
                    m_useCiG = false;
                }
            }
        }
    }
#endif

    wchar_t executablePath[MAX_PATH]{};
    if (!GetModuleFileNameW(nullptr, executablePath, static_cast<DWORD>(std::size(executablePath))))
    {
        donut::log::error("Unable to determine the executable path");
        return false;
    }

    const fs::path basePath = fs::path(executablePath).parent_path();
    static std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> utf8Converter;
    m_appPath = utf8Converter.to_bytes(basePath);

    if (checkSignature)
    {
        const auto corePath = basePath / "nvigi.core.framework.dll";
        donut::log::info("Checking NVIGI core DLL signature");
        if (!nvigi::security::verifyEmbeddedSignature(corePath.wstring().c_str()))
        {
            donut::log::error(
                "NVIGI core DLL is not signed; use -noSigCheck or a signed NVIGI core DLL");
            return false;
        }
    }

    const auto containsSDModels = [](const fs::path& candidate)
    {
        return fs::is_directory(candidate / "nvigi.plugin.sd.ggml");
    };

    if (m_modelsPath.empty())
    {
        fs::path searchPath = basePath;
        for (int level = 0; level <= 6; ++level)
        {
            const fs::path modelsRoot = searchPath / "data" / "nvigi.models";
            if (containsSDModels(modelsRoot))
            {
                m_modelsPath = utf8Converter.to_bytes(modelsRoot.wstring());
                break;
            }
            searchPath = searchPath.parent_path();
        }

        if (m_modelsPath.empty())
        {
            donut::log::error(
                "Unable to find data/nvigi.models/nvigi.plugin.sd.ggml; "
                "specify the model root with -pathToModels <path>");
            return false;
        }
    }
    else
    {
        const fs::path requestedRoot = utf8Converter.from_bytes(m_modelsPath);
        if (!containsSDModels(requestedRoot))
        {
            donut::log::error(
                "The model root '%s' does not contain the required "
                "nvigi.plugin.sd.ggml directory",
                m_modelsPath.c_str());
            return false;
        }
    }

    donut::log::info("Using Stable Diffusion model root '%s'", m_modelsPath.c_str());

    try
    {
        const std::string logPath = m_logPath.empty() ? m_appPath + "\\" : m_logPath;
        m_core = std::make_unique<nvigi::Core>(nvigi::Core::Config{
            .sdkPath = m_appPath,
            .logLevel = nvigi::LogLevel::eVerbose,
            .showConsole = true,
            .pathToLogsAndData = logPath
        });
        donut::log::info("NVIGI core initialized successfully");
    }
    catch (const std::exception& error)
    {
        donut::log::error("Failed to initialize NVIGI: %s", error.what());
        return false;
    }

    const auto& systemInfo = m_core->getSystemInfo();
    uint32_t highestNvidiaArchitecture = 0;
    for (size_t i = 0; i < systemInfo.getNumAdapters(); ++i)
    {
        const auto adapter = systemInfo.getAdapter(i);
        if (adapter.getVendor() == nvigi::VendorId::eNVDA &&
            highestNvidiaArchitecture < adapter.getArchitecture())
        {
            highestNvidiaArchitecture = adapter.getArchitecture();
            m_adapter = static_cast<int>(i);
        }
    }

    if (m_adapter < 0)
    {
        donut::log::warning("No NVIDIA adapter found; CUDA SD will not be available");
        if (systemInfo.getNumAdapters() > 0)
            m_adapter = 0;
    }

    std::string graphicsBackend;
    if (m_api == nvrhi::GraphicsAPI::D3D12)
        graphicsBackend = "d3d12";
    else if (m_api == nvrhi::GraphicsAPI::VULKAN)
        graphicsBackend = "vulkan";
    else
    {
        donut::log::error("The SD 3D sample supports only D3D12 and Vulkan renderers");
        return false;
    }

    m_sd.vramBudget = 8500;
    m_material.vramBudget = 8500;
    m_sd.choices = { .nvidia = "cuda", .gpu = graphicsBackend };
    m_material.choices = m_sd.choices;

    // Enumerate both CUDA and the implementation matching the renderer.
    AddSDPlugin("cuda");
    AddSDPlugin(graphicsBackend);

    m_sd.automaticBackendSelection = true;
    m_sd.info = SelectDefaultModel(m_sd, true);
    m_material.info.reset();
    ConfigureRuntime(m_runtimeConfig, m_sd.info);
    if (m_sd.info && !m_sd.info->supportsImageToImage)
        m_txt2ImgMode = true;

    return true;
}

bool SDContext::InitializePreDeviceCreate(
    donut::app::DeviceManager* deviceManager,
    donut::app::DeviceCreationParameters& params)
{
    nvrhi::RefCountPtr<IDXGIAdapter> dxgiAdapter;
    uint32_t index = 0;

    if (m_api == nvrhi::GraphicsAPI::D3D12)
    {
        donut::app::InstanceParameters instanceParams{};
#ifdef _DEBUG
        instanceParams.enableDebugRuntime = true;
#endif
        params.enableComputeQueue = true;
        params.enableCopyQueue = true;

        if (!deviceManager->CreateInstance(instanceParams))
            return false;

        std::vector<donut::app::AdapterInfo> adapters;
        if (!deviceManager->EnumerateAdapters(adapters))
            return false;

        for (const auto& adapter : adapters)
        {
            if (adapter.vendorID == 0x10DE)
            {
                dxgiAdapter = adapter.dxgiAdapter;
                params.adapterIndex = index;
                break;
            }
            ++index;
        }
    }
    else if (m_api == nvrhi::GraphicsAPI::VULKAN)
    {
        nvrhi::RefCountPtr<IDXGIFactory4> factory;
        if (SUCCEEDED(CreateDXGIFactory1(
            __uuidof(IDXGIFactory4),
            reinterpret_cast<void**>(factory.GetAddressOf()))))
        {
            nvrhi::RefCountPtr<IDXGIAdapter> adapter;
            while (factory->EnumAdapters(index, adapter.GetAddressOf()) != DXGI_ERROR_NOT_FOUND)
            {
                DXGI_ADAPTER_DESC desc{};
                if (SUCCEEDED(adapter->GetDesc(&desc)) &&
                    (desc.VendorId == 0x10DE || desc.VendorId == 0x1002))
                {
                    dxgiAdapter = adapter;
                    params.adapterIndex = index;
                    break;
                }
                adapter = nullptr;
                ++index;
            }
        }
    }

    if (dxgiAdapter && dxgiAdapter->QueryInterface(
        __uuidof(IDXGIAdapter3),
        reinterpret_cast<void**>(m_targetAdapter.GetAddressOf())) != S_OK)
        return false;

    return true;
}

void SDContext::SetDevice(nvrhi::IDevice* device)
{
    m_device = device;
    if (!m_device || m_api != nvrhi::GraphicsAPI::D3D12)
        return;

    m_d3d12Queue = m_device->getNativeQueue(
        nvrhi::ObjectTypes::D3D12_CommandQueue, nvrhi::CommandQueue::Graphics);
    m_d3d12ComputeQueue = m_device->getNativeQueue(
        nvrhi::ObjectTypes::D3D12_CommandQueue, nvrhi::CommandQueue::Compute);
    m_d3d12CopyQueue = m_device->getNativeQueue(
        nvrhi::ObjectTypes::D3D12_CommandQueue, nvrhi::CommandQueue::Copy);
}

bool SDContext::InitializePostDevice()
{
    if (!m_device || !m_core)
        return false;

    if (m_useCiG)
    {
        nvigi::IHWICuda* cig = nullptr;
        nvigi::IHWICommon* common = nullptr;
        nvigiGetInterfaceDynamic(
            nvigi::plugin::hwi::cuda::kId, &cig, m_core->loadInterface());
        nvigiGetInterfaceDynamic(
            nvigi::plugin::hwi::common::kId, &common, m_core->loadInterface());

        if (cig)
        {
            m_cig = decltype(m_cig)(cig, [this](nvigi::IHWICuda* interfacePtr)
            {
                if (interfacePtr && m_core)
                    m_core->unloadInterface()(nvigi::plugin::hwi::cuda::kId, interfacePtr);
            });
        }
        if (common)
        {
            m_hwiCommon = decltype(m_hwiCommon)(common, [this](nvigi::IHWICommon* interfacePtr)
            {
                if (interfacePtr && m_core)
                    m_core->unloadInterface()(nvigi::plugin::hwi::common::kId, interfacePtr);
            });
        }
    }
    else
    {
        donut::log::info("CiG shared CUDA context is disabled");
    }

    if (m_api == nvrhi::GraphicsAPI::D3D12)
    {
        m_d3d12Config.device = m_device->getNativeObject(nvrhi::ObjectTypes::D3D12_Device);
        m_d3d12Config.direct_queue = m_d3d12Queue;
        m_d3d12Config.compute_queue = m_d3d12ComputeQueue;
        m_d3d12Config.transfer_queue = m_d3d12CopyQueue;
    }
    else if (m_api == nvrhi::GraphicsAPI::VULKAN)
    {
        m_vulkanConfig.instance = m_device->getNativeObject(nvrhi::ObjectTypes::VK_Instance);
        m_vulkanConfig.device = m_device->getNativeObject(nvrhi::ObjectTypes::VK_Device);
        m_vulkanConfig.physical_device = m_device->getNativeObject(nvrhi::ObjectTypes::VK_PhysicalDevice);
        m_vulkanConfig.compute_queue = m_device->getNativeQueue(
            nvrhi::ObjectTypes::VK_Queue, nvrhi::CommandQueue::Compute);
        m_vulkanConfig.transfer_queue = m_device->getNativeQueue(
            nvrhi::ObjectTypes::VK_Queue, nvrhi::CommandQueue::Copy);
    }

    size_t currentVram = 0;
    size_t budget = 0;
    GetVRAMStats(currentVram, budget);
    m_maxVRAMMb = budget / (1024 * 1024);

    if (m_hwiCommon)
        m_hwiCommon->SetGpuInferenceSchedulingMode(m_schedulingMode);

    if (!m_skipModelLoad)
        LoadSelectedModels();

    return true;
}

void SDContext::InitializeSDInstance()
{
    if (!m_sdPluginAvailable || m_sdInstance || !m_sd.info)
        return;

    ConfigureRuntime(m_runtimeConfig, m_sd.info);
    if (!m_sd.info->supportsImageToImage)
        m_txt2ImgMode = true;

    nvigi::sd::ModelConfig config;
    config.guid = m_sd.info->guid;
    config.model_path = m_sd.info->modelRoot.empty() ? m_modelsPath : m_sd.info->modelRoot;
    config.width = 1024;
    config.height = 1024;
    config.flash_attention = true;
    config.params_backend_spec = m_paramsOnCpu ? "*=cpu" : "";
    config.vram_budget_mb = m_sd.vramBudget;
    ConfigureModel(config, m_sd.info);

    const nvigi::vulkan::VulkanConfig vulkanConfig =
        MakeVulkanConfigForBackend(
            m_vulkanConfig,
            m_sd.info->backend,
            m_useCiG);

    auto result = nvigi::sd::Instance::create(
        config,
        (m_sd.info->backend != "cuda" || m_useCiG)
            ? m_d3d12Config
            : nvigi::d3d12::D3D12Config{},
        vulkanConfig,
        m_core->loadInterface(),
        m_core->unloadInterface(),
        nvigi::sd::backend_from_string(m_sd.info->backend));

    if (result)
    {
        m_sdInstance = std::move(*result);
        m_sdReady.store(true);
        donut::log::info(
            "SD instance created with model '%s' on '%s'",
            m_sd.info->modelName.c_str(), m_sd.info->backend.c_str());
    }
    else
    {
        donut::log::warning("Failed to create SD instance: %s", result.error().what().c_str());
    }
}

void SDContext::InitializeMaterialInstance()
{
    if (!m_sdPluginAvailable || m_materialInstance || !m_material.info)
        return;

    nvigi::sd::ModelConfig config;
    config.guid = m_material.info->guid;
    config.model_path = m_material.info->modelRoot.empty()
        ? m_modelsPath
        : m_material.info->modelRoot;
    config.width = 512;
    config.height = 512;
    config.flash_attention = true;
    config.params_backend_spec = m_paramsOnCpu ? "*=cpu" : "";
    config.vram_budget_mb = m_material.vramBudget;
    ConfigureModel(config, m_material.info);

    const nvigi::vulkan::VulkanConfig vulkanConfig =
        MakeVulkanConfigForBackend(
            m_vulkanConfig,
            m_material.info->backend,
            m_useCiG);

    auto result = nvigi::sd::Instance::create(
        config,
        (m_material.info->backend != "cuda" || m_useCiG)
            ? m_d3d12Config
            : nvigi::d3d12::D3D12Config{},
        vulkanConfig,
        m_core->loadInterface(),
        m_core->unloadInterface(),
        nvigi::sd::backend_from_string(m_material.info->backend));

    if (result)
    {
        m_materialInstance = std::move(*result);
        m_materialReady.store(true);
        donut::log::info(
            "SD material-map instance created with model '%s' on '%s'",
            m_material.info->modelName.c_str(), m_material.info->backend.c_str());
    }
    else
    {
        donut::log::warning(
            "Failed to create SD material-map instance: %s",
            result.error().what().c_str());
    }
}

void SDContext::ShutdownSD()
{
    m_materialInstance.reset();
    m_sdInstance.reset();
    m_materialReady.store(false);
    m_sdReady.store(false);
    m_loading.store(false);
}

void SDContext::LoadSelectedModels()
{
    if (m_workerThread && m_workerThread->joinable())
        m_workerThread->join();
    m_workerThread.reset();
    m_loading.store(false);

    if (!m_sd.info || m_sd.info->modelStatus == ModelStatus::AvailableManualDownload)
        return;

    m_loading.store(true);
    const bool loadMaterialModel = m_generateMaterialMaps;
    m_workerThread = std::make_unique<std::thread>([this, loadMaterialModel]
    {
        InitializeSDInstance();
        if (loadMaterialModel)
            InitializeMaterialInstance();
        m_loading.store(false);
    });
}

void SDContext::RestartSDInstances()
{
    if (m_workerThread && m_workerThread->joinable())
        m_workerThread->join();
    m_workerThread.reset();

    const bool wasLoaded = m_sdReady.load() || m_sdInstance ||
        m_materialReady.load() || m_materialInstance;
    ShutdownSD();
    m_assetsPopulated = false;
    m_batchNextIndex = -1;
    m_batchTotal = 0;
    m_batchPendingStart = false;

    if (wasLoaded)
        LoadSelectedModels();
}

void SDContext::ReloadImageModel(PluginModelInfoPtr model)
{
    if (m_workerThread && m_workerThread->joinable())
        m_workerThread->join();
    m_workerThread.reset();
    ShutdownSD();
    m_assetsPopulated = false;
    m_sd.info = std::move(model);
    ConfigureRuntime(m_runtimeConfig, m_sd.info);
    if (m_sd.info && !m_sd.info->supportsImageToImage)
        m_txt2ImgMode = true;
    LoadSelectedModels();
}

void SDContext::ReloadMaterialModel(PluginModelInfoPtr model)
{
    if (m_workerThread && m_workerThread->joinable())
        m_workerThread->join();
    m_workerThread.reset();
    m_materialInstance.reset();
    m_materialReady.store(false);
    m_material.info = std::move(model);
    if (m_generateMaterialMaps)
        LoadSelectedModels();
}

void SDContext::Shutdown()
{
    if (m_workerThread && m_workerThread->joinable())
        m_workerThread->join();
    m_workerThread.reset();

    ShutdownSD();

    // Release every renderer-owned object while the NVRHI device is still alive.
    m_assets.clear();
    m_selectedAsset = -1;
    m_assetsPopulated = false;
    {
        std::lock_guard lock(m_resultMutex);
        m_generateResult = {};
    }
    m_rootFs.reset();
    m_invalidateMaterialCaches = {};

    m_hwiCommon.reset();
    m_cig.reset();
    m_core.reset();

    m_d3d12Config = {};
    m_vulkanConfig = {};
    m_d3d12Queue = nullptr;
    m_d3d12ComputeQueue = nullptr;
    m_d3d12CopyQueue = nullptr;
    m_targetAdapter = nullptr;
    m_device = nullptr;
}

void SDContext::GetVRAMStats(size_t& current, size_t& budget) const
{
    DXGI_QUERY_VIDEO_MEMORY_INFO memoryInfo{};
    if (m_targetAdapter)
        m_targetAdapter->QueryVideoMemoryInfo(
            0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memoryInfo);
    current = memoryInfo.CurrentUsage;
    budget = memoryInfo.Budget;
}

void SDContext::FramerateLimit()
{
    if (!m_framerateLimiting)
        return;

    nvtx3::scoped_range range{ "SD FramerateLimit" };
    timeBeginPeriod(1);
    if (m_framerateTimer.running)
    {
        m_framerateTimer.Stop();
        const double remainingMs = 1000.0 / static_cast<double>(m_targetFramerate) -
            m_framerateTimer.GetElapsedMilliseconds();
        if (remainingMs >= 1.0)
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(remainingMs));
    }
    m_framerateTimer.Start();
    timeEndPeriod(1);
}

void SDContext::PresentEnd(donut::app::DeviceManager&, uint32_t)
{
    auto& context = Get();
    if (context.m_hwiCommon)
        context.m_hwiCommon->SetGpuInferenceSchedulingMode(context.m_schedulingMode);
    context.FramerateLimit();
}
