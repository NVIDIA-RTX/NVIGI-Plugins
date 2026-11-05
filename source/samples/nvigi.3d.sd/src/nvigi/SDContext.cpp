// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#define _SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING 1

#include "SDContext.h"

#include <algorithm>
#include <cassert>
#include <codecvt>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>

#include <Windows.h>
#include <timeapi.h>

#include <donut/core/log.h>
#include <donut/core/vfs/VFS.h>
#include <donut/engine/Scene.h>
#include <donut/engine/SceneGraph.h>
#include <donut/engine/SceneTypes.h>
#include <imgui.h>
#include <nvrhi/d3d12.h>

#include <nvigi_ai.h>
#include <nvigi_hwi_cuda.h>
#include <nvigi_security.h>
#include <nvigi_vulkan.h>

#include "nvtx3/nvtx3.hpp"

extern "C" __declspec(dllexport) UINT D3D12SDKVersion = 615;
extern "C" __declspec(dllexport) const char* D3D12SDKPath = ".\\D3D12\\";

namespace fs = std::filesystem;

namespace
{
bool ContainsFlux(std::string_view text)
{
    return text.find("flux") != std::string_view::npos ||
        text.find("Flux") != std::string_view::npos ||
        text.find("FLUX") != std::string_view::npos;
}

bool IsFluxModel(const SDContext::PluginModelInfoPtr& info)
{
    return info && (ContainsFlux(info->modelName) || ContainsFlux(info->caption));
}


}

void SDContext::Timer::Start()
{
    totalTime = std::chrono::high_resolution_clock::duration::zero();
    baseTime = std::chrono::high_resolution_clock::now();
    running = true;
}

void SDContext::Timer::Stop()
{
    if (!running)
        return;

    totalTime += std::chrono::high_resolution_clock::now() - baseTime;
    running = false;
}

double SDContext::Timer::GetElapsedMilliseconds() const
{
    const auto elapsed = running
        ? std::chrono::high_resolution_clock::now() - baseTime
        : totalTime;
    return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(elapsed).count();
}

SDContext& SDContext::Get()
{
    static SDContext context;
    return context;
}

bool SDContext::CheckPluginCompat(nvigi::PluginID id, const std::string& name) const
{
    if (!m_core)
        return false;

    const auto& systemInfo = m_core->getSystemInfo();
    const nvigi::Adapter adapter =
        m_adapter >= 0 && static_cast<size_t>(m_adapter) < systemInfo.getNumAdapters()
        ? systemInfo.getAdapter(m_adapter)
        : nvigi::Adapter(nullptr);

    try
    {
        const auto plugin = systemInfo.getPlugin(id);
        const auto requiredVendor = plugin.getRequiredAdapterVendor();
        if (requiredVendor != nvigi::VendorId::eAny &&
            requiredVendor != nvigi::VendorId::eNone &&
            (m_adapter < 0 || requiredVendor != adapter.getVendor()))
        {
            donut::log::warning(
                "Plugin %s cannot run on the selected GPU vendor (found %0x, requires %0x)",
                name.c_str(),
                m_adapter >= 0 ? static_cast<uint32_t>(adapter.getVendor()) : 0,
                static_cast<uint32_t>(requiredVendor));
            return false;
        }

        if (requiredVendor == nvigi::VendorId::eNVDA && m_adapter >= 0 &&
            plugin.getRequiredAdapterArchitecture() > adapter.getArchitecture())
        {
            donut::log::warning(
                "Plugin %s cannot run on this GPU architecture (found %d, requires %d)",
                name.c_str(), adapter.getArchitecture(), plugin.getRequiredAdapterArchitecture());
            return false;
        }

        if (requiredVendor == nvigi::VendorId::eNVDA && m_adapter >= 0 &&
            plugin.getRequiredAdapterDriverVersion() > adapter.getDriverVersion())
        {
            const auto actual = adapter.getDriverVersion();
            const auto required = plugin.getRequiredAdapterDriverVersion();
            donut::log::warning(
                "Plugin %s cannot run on this driver (found %d.%d, requires %d.%d)",
                name.c_str(), actual.major, actual.minor, required.major, required.minor);
            return false;
        }

        return true;
    }
    catch (...)
    {
        donut::log::warning("Plugin %s is not available", name.c_str());
        return false;
    }
}

bool SDContext::AddSDPlugin(const std::string& backend)
{
    if (!m_core)
        return false;

    const nvigi::PluginID id = nvigi::sd::backend_to_plugin_id(backend);
    const std::string pluginName = "sd." + backend;
    if (!CheckPluginCompat(id, pluginName))
        return false;

    nvigi::IStableDiffusion* sd = nullptr;
    if (nvigiGetInterfaceDynamic(id, &sd, m_core->loadInterface()) != nvigi::kResultOk)
        return false;

    nvigi::CommonCreationParameters common{};
    common.numThreads = 1;
    common.vramBudgetMB = static_cast<uint32_t>(m_sd.vramBudget);
    common.utf8PathToModels = m_modelsPath.c_str();
    nvigi::SDCreationParameters queryParameters{};
    nvigi::CommonCapabilitiesAndRequirements* models = nullptr;
    if (queryParameters.chain(common) == nvigi::kResultOk)
        nvigi::getCapsAndRequirements(sd, queryParameters, &models);
    if (!models)
    {
        m_core->unloadInterface()(id, sd);
        donut::log::error("Failed to query capabilities for SD plugin '%s'", pluginName.c_str());
        return false;
    }

    for (uint32_t i = 0; i < models->numSupportedModels; ++i)
    {
        auto info = std::make_shared<PluginModelInfo>();
        info->backend = backend;
        info->modelName = models->supportedModelNames[i];
        info->pluginName = pluginName;
        info->caption = pluginName + " : " + info->modelName;
        info->guid = models->supportedModelGUIDs[i];
        info->modelRoot = m_modelsPath;
        info->vram = models->modelMemoryBudgetMB[i];

        const nvigi::ModelFlags flags = models->modelFlags ? models->modelFlags[i] : 0;
        info->modelStatus = (flags & nvigi::kModelFlagRequiresDownload)
            ? ModelStatus::AvailableManualDownload
            : ModelStatus::AvailableLocally;
        info->supportsTextToImage = !models->modelFlags ||
            (flags & nvigi::kSDModelFlagSupportsTextToImage) != 0;
        info->supportsImageToImage = !models->modelFlags ||
            (flags & nvigi::kSDModelFlagSupportsImageToImage) != 0;
        info->supportsMaterialMaps = models->modelFlags &&
            (flags & nvigi::kSDModelFlagSupportsMaterialMaps) != 0;
        info->usesReferenceImageEditing = models->modelFlags &&
            (flags & nvigi::kSDModelFlagUsesReferenceImageEditing) != 0;

        if (info->supportsTextToImage || info->supportsImageToImage)
            m_sd.pluginModels[info->guid].push_back(info);
        if (info->supportsMaterialMaps)
            m_material.pluginModels[info->guid].push_back(info);
    }

    const size_t modelCount = models->numSupportedModels;
    m_core->unloadInterface()(id, sd);
    m_sdPluginAvailable = true;
    donut::log::info(
        "SD plugin '%s' is available with %zu models",
        pluginName.c_str(), modelCount);
    return true;
}

bool SDContext::SelectAutoPlugin(
    const StageInfo& stage,
    const std::vector<PluginModelInfoPtr>& options,
    PluginModelInfoPtr& model) const
{
    const auto findBackend = [&options](const std::string& backend) -> PluginModelInfoPtr
    {
        if (backend.empty())
            return nullptr;
        const auto found = std::find_if(options.begin(), options.end(),
            [&backend](const PluginModelInfoPtr& option)
            {
                return option->backend == backend;
            });
        return found != options.end() ? *found : nullptr;
    };

    if (auto info = findBackend(stage.choices.nvidia))
    {
        if (info->modelStatus == ModelStatus::AvailableLocally && stage.vramBudget >= info->vram)
        {
            model = info;
            return true;
        }
    }

    if (auto info = findBackend(stage.choices.gpu))
    {
        if (info->modelStatus == ModelStatus::AvailableLocally && stage.vramBudget >= info->vram)
        {
            model = info;
            return true;
        }
    }

    return false;
}

SDContext::PluginModelInfoPtr SDContext::SelectDefaultModel(StageInfo& stage, bool preferFlux)
{
    PluginModelInfoPtr fallback;
    for (const auto& [guid, options] : stage.pluginModels)
    {
        PluginModelInfoPtr info;
        if (!SelectAutoPlugin(stage, options, info))
            continue;

        if (!fallback)
            fallback = info;
        if (!preferFlux || IsFluxModel(info))
            return info;
    }
    return fallback;
}

bool SDContext::ModelsComboBox(
    const std::string& label,
    bool automatic,
    StageInfo& stage,
    PluginModelInfoPtr& value)
{
    PluginModelInfoPtr selected = value;

    if (automatic)
    {
        int vramBudget = static_cast<int>(stage.vramBudget);
        ImGui::Text("VRAM Budget");
        const std::string budgetLabel = "MB ##" + label;
        if (ImGui::InputInt(budgetLabel.c_str(), &vramBudget, 100, 500,
            ImGuiInputTextFlags_EnterReturnsTrue))
        {
            vramBudget = std::max(0, vramBudget);
            if (m_hasVRAMBudget)
                vramBudget = std::min(vramBudget, static_cast<int>(m_maxVRAMMb));
            stage.vramBudget = static_cast<size_t>(vramBudget);
        }

        ImGui::Text("Model Name");
        const char* preview = selected ? selected->modelName.c_str() : "No Selection";
        if (ImGui::BeginCombo(label.c_str(), preview))
        {
            if (ImGui::Selectable("No Selection", !selected))
                selected.reset();

            for (const auto& [guid, options] : stage.pluginModels)
            {
                PluginModelInfoPtr candidate;
                if (!SelectAutoPlugin(stage, options, candidate))
                    continue;
                const bool isSelected = selected && candidate && selected->guid == candidate->guid;
                if (ImGui::Selectable(candidate->modelName.c_str(), isSelected))
                    selected = candidate;
                if (isSelected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        else if (selected)
        {
            for (const auto& [guid, options] : stage.pluginModels)
            {
                PluginModelInfoPtr candidate;
                if (SelectAutoPlugin(stage, options, candidate) && candidate &&
                    candidate->guid == selected->guid)
                {
                    selected = candidate;
                    break;
                }
            }
        }
    }
    else
    {
        ImGui::Text("Model Name (with Backend)");
        const char* preview = selected ? selected->caption.c_str() : "No Selection";
        if (ImGui::BeginCombo(label.c_str(), preview))
        {
            if (ImGui::Selectable("No Selection", !selected))
                selected.reset();

            for (const auto& [guid, options] : stage.pluginModels)
            {
                for (const auto& candidate : options)
                {
                    const bool isSelected = candidate == selected;
                    if (candidate->modelStatus == ModelStatus::AvailableLocally)
                    {
                        if (ImGui::Selectable(candidate->caption.c_str(), isSelected))
                            selected = candidate;
                        if (isSelected)
                            ImGui::SetItemDefaultFocus();
                    }
                    else if (candidate->modelStatus == ModelStatus::AvailableManualDownload)
                    {
                        ImGui::TextDisabled("%s: MANUAL DOWNLOAD", candidate->caption.c_str());
                    }
                }
            }
            ImGui::EndCombo();
        }
    }

    const bool changed = selected != value;
    value = std::move(selected);
    return changed;
}
