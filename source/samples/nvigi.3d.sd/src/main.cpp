// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#include <cstring>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>

#include <Windows.h>

#include <donut/app/DeviceManager.h>
#include <donut/core/log.h>
#include <nvrhi/utils.h>

#include "NVIGISample.h"
#include "SDUIRenderer.h"
#include "UIData.h"
#include "nvigi/SDContext.h"

#if DONUT_WITH_VULKAN
extern donut::app::DeviceManager* CreateVK(bool enableCiG);
#endif

namespace
{
struct Parameters
{
    donut::app::DeviceCreationParameters device;
    std::string sceneName;
    bool renderScene = true;
    //BEGIN NVIDIA MODIFICATION (SD)
    float vkOccupancyThrottling = 0.0f;
    //END NVIDIA MODIFICATION (SD)
};

bool ProcessCommandLine(int argc, const char* const* argv, Parameters& params)
{
    for (int i = 1; i < argc; ++i)
    {
        if (!std::strcmp(argv[i], "-width") && i + 1 < argc)
            params.device.backBufferWidth = std::stoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-height") && i + 1 < argc)
            params.device.backBufferHeight = std::stoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-debug"))
        {
            params.device.enableDebugRuntime = true;
            params.device.enableNvrhiValidationLayer = true;
        }
        else if (!std::strcmp(argv[i], "-verbose"))
            donut::log::SetMinSeverity(donut::log::Severity::Info);
        else if (!std::strcmp(argv[i], "-vsync"))
            params.device.vsyncEnabled = true;
        else if (!std::strcmp(argv[i], "-scene") && i + 1 < argc)
            params.sceneName = argv[++i];
        else if (!std::strcmp(argv[i], "-ui_only"))
            params.renderScene = false;
        else if (!std::strcmp(argv[i], "-fullscreen"))
            params.device.startFullscreen = true;
        else if (!std::strcmp(argv[i], "-vkOccupancyThrottling"))
        {
            if (i + 1 >= argc)
            {
                donut::log::error(
                    "-vkOccupancyThrottling requires a value in [0, 1]");
                return false;
            }

            const char* value = argv[++i];
            char* end = nullptr;
            errno = 0;
            const float parsed = std::strtof(value, &end);
            if (end == value || *end != 0 || errno == ERANGE ||
                !std::isfinite(parsed) || parsed < 0.0f || parsed > 1.0f)
            {
                donut::log::error(
                    "-vkOccupancyThrottling must be a finite value in [0, 1]");
                return false;
            }
            params.vkOccupancyThrottling = parsed;
        }
    }
    return true;
}

donut::app::DeviceManager* CreateDeviceManager(
    nvrhi::GraphicsAPI api,
    bool enableCiG)
{
#if DONUT_WITH_VULKAN
    if (api == nvrhi::GraphicsAPI::VULKAN)
        return CreateVK(enableCiG);
#endif
    return donut::app::DeviceManager::Create(api);
}

int RunSample(int argc, const char* const* argv, nvrhi::GraphicsAPI api)
{
    Parameters params{};
    params.device.backBufferWidth = 1920;
    params.device.backBufferHeight = 1080;
    params.device.swapChainSampleCount = 1;
    params.device.swapChainBufferCount = 3;
    params.device.startFullscreen = false;
    params.device.vsyncEnabled = false;
    params.device.swapChainFormat = nvrhi::Format::BGRA8_UNORM;
    if (api == nvrhi::GraphicsAPI::VULKAN)
    {
        params.device.enableComputeQueue = true;
        params.device.enableCopyQueue = true;
    }

    if (!ProcessCommandLine(argc, argv, params))
    {
        donut::log::error("Failed to process the command line");
        return 1;
    }

    if (api == nvrhi::GraphicsAPI::VULKAN)
    {
        const std::string throttling =
            std::to_string(params.vkOccupancyThrottling);
        const float priority = 0.5f;
        if (_putenv_s("GGML_VK_COMPUTE_OCCUPANCY_PRIORITY", std::to_string(priority).c_str()) != 0 ||
            _putenv_s(
                "GGML_VK_COMPUTE_OCCUPANCY_THROTTLING",
                throttling.c_str()) != 0)
        {
            donut::log::error(
                "Failed to configure GGML Vulkan compute occupancy control");
            return 1;
        }
        donut::log::info(
            "GGML Vulkan compute occupancy requested: "
            "priority %.3f, throttling %.3f",
            priority,
            params.vkOccupancyThrottling);
    }

    const ScriptingConfig scripting(argc, argv);
    auto& sd = SDContext::Get();
    if (!sd.InitializePreDeviceManager(api, argc, argv))
        return 1;

    donut::app::DeviceManager* deviceManager =
        CreateDeviceManager(api, sd.IsCIGEnabled());
    if (!deviceManager)
    {
        donut::log::error("Failed to create the device manager");
        sd.Shutdown();
        return 1;
    }

    deviceManager->m_callbacks.afterPresent = SDContext::PresentEnd;

    if (!sd.InitializePreDeviceCreate(deviceManager, params.device))
    {
        donut::log::error("Failed to initialize the graphics adapter");
        sd.Shutdown();
        delete deviceManager;
        return 1;
    }

    const char* apiName = nvrhi::utils::GraphicsAPIToString(api);
    const std::string windowTitle =
        "NVIGI Stable Diffusion 3D Sample (" + std::string(apiName) + ")";
    if (!deviceManager->CreateWindowDeviceAndSwapChain(
        params.device,
        windowTitle.c_str()))
    {
        donut::log::error(
            "Cannot initialize a %s graphics device with the requested parameters",
            apiName);
        sd.Shutdown();
        deviceManager->Shutdown();
        delete deviceManager;
        return 1;
    }

    sd.SetDevice(deviceManager->GetDevice());
    if (!sd.InitializePostDevice())
    {
        donut::log::error("Failed to initialize Stable Diffusion");
        sd.Shutdown();
        deviceManager->Shutdown();
        delete deviceManager;
        return 1;
    }

    {
        UIData uiData;
        uiData.Resolution = {
            static_cast<int>(params.device.backBufferWidth),
            static_cast<int>(params.device.backBufferHeight)
        };

        auto demo = std::make_shared<NVIGISample>(
            deviceManager,
            uiData,
            params.sceneName,
            scripting);
        auto gui = std::make_shared<SDUIRenderer>(deviceManager, demo, uiData);
        gui->Init(demo->GetShaderFactory());

        if (params.renderScene)
            deviceManager->AddRenderPassToBack(demo.get());
        deviceManager->AddRenderPassToBack(gui.get());
        deviceManager->RunMessageLoop();
    }

    Sleep(100);
    sd.Shutdown();
    deviceManager->Shutdown();
#ifdef _DEBUG
    deviceManager->ReportLiveObjects();
#endif
    delete deviceManager;
    return 0;
}
}

#ifdef _WIN32
int WINAPI WinMain(HINSTANCE, HINSTANCE, LPSTR, int)
{
    const nvrhi::GraphicsAPI api =
        donut::app::GetGraphicsAPIFromCommandLine(__argc, __argv);
    return RunSample(__argc, __argv, api);
}
#else
int main(int argc, const char* const* argv)
{
    return RunSample(argc, argv, nvrhi::GraphicsAPI::VULKAN);
}
#endif
