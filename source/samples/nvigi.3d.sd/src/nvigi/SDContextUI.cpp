// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#include "SDContext.h"

#include <algorithm>
#include <cstring>

#include <donut/core/log.h>
#include <donut/engine/Scene.h>
#include <imgui.h>

namespace
{
constexpr ImU32 kTitleColor = IM_COL32(0, 255, 0, 255);
}

void SDContext::BuildOptionsUI()
{
    if (ImGui::Button("Options..."))
        ImGui::OpenPopup("SDOptionsPopup");

    if (!ImGui::BeginPopup("SDOptionsPopup"))
        return;

    ImGui::BeginChild("SDOptionsContent", ImVec2(460, 390), false);
    if (ImGui::BeginTabBar("SDSettings"))
    {
        if (ImGui::BeginTabItem("App"))
        {
            const static std::map<std::string, uint32_t> schedulingModes = {
                { "Prioritize Graphics", nvigi::SchedulingMode::kPrioritizeGraphics },
                { "Prioritize Inference", nvigi::SchedulingMode::kPrioritizeCompute },
                { "Balanced", nvigi::SchedulingMode::kBalance }
            };

            std::string currentMode = "Not Selected";
            for (const auto& [name, mode] : schedulingModes)
            {
                if (mode == m_schedulingMode)
                {
                    currentMode = name;
                    break;
                }
            }

            ImGui::Text("GPU Scheduling Priority");
            if (ImGui::BeginCombo("Mode", currentMode.c_str()))
            {
                for (const auto& [name, mode] : schedulingModes)
                {
                    const bool selected = mode == m_schedulingMode;
                    if (ImGui::Selectable(name.c_str(), selected))
                        m_schedulingMode = mode;
                    if (selected)
                        ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }

            ImGui::Checkbox("Frame Rate Limiter", &m_framerateLimiting);
            if (m_framerateLimiting)
            {
                constexpr int kMaximumFps = 300;
                if (ImGui::InputInt(
                    "Target FPS",
                    &m_targetFramerate,
                    1,
                    kMaximumFps,
                    ImGuiInputTextFlags_EnterReturnsTrue))
                {
                    m_targetFramerate = std::clamp(m_targetFramerate, 1, kMaximumFps);
                }
            }
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Stable Diffusion"))
        {
            const bool busy = m_loading || m_generating ||
                m_batchNextIndex >= 0 || m_batchPendingStart;
            if (busy)
                ImGui::BeginDisabled();

            ImGui::PushStyleColor(ImGuiCol_Text, kTitleColor);
            ImGui::Text("Stable Diffusion");
            ImGui::PopStyleColor();

            ImGui::Checkbox(
                "Automatic Backend Selection",
                &m_sd.automaticBackendSelection);
            if (ImGui::Checkbox("Store SD parameters on CPU", &m_paramsOnCpu))
            {
                donut::log::info(
                    "SD: Parameter backend changed to %s",
                    m_paramsOnCpu ? "CPU" : "default");
                RestartSDInstances();
            }

            ImGui::Text("Image Model");
            PluginModelInfoPtr imageModel = m_sd.info;
            if (ModelsComboBox(
                "##SDImageModel",
                m_sd.automaticBackendSelection,
                m_sd,
                imageModel))
            {
                ReloadImageModel(std::move(imageModel));
            }

            ImGui::Separator();
            ImGui::Checkbox(
                "Automatic Material Backend Selection",
                &m_material.automaticBackendSelection);
            ImGui::Text("Material Maps Model");
            PluginModelInfoPtr materialModel = m_material.info;
            if (ModelsComboBox(
                "##SDMaterialModel",
                m_material.automaticBackendSelection,
                m_material,
                materialModel))
            {
                ReloadMaterialModel(std::move(materialModel));
            }

            if (busy)
                ImGui::EndDisabled();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::EndChild();
    ImGui::EndPopup();
}

void SDContext::BuildControlUI()
{
    BuildOptionsUI();
    ImGui::Separator();
    ImGui::Text("CiG: %s", m_useCiG ? "enabled" : "disabled");

    if (!m_sdPluginAvailable)
    {
        ImGui::TextDisabled("No compatible Stable Diffusion plugin found");
        return;
    }

    if (m_sdReady && m_sd.info)
    {
        ImGui::TextWrapped("Image model: %s", m_sd.info->caption.c_str());
    }
    else if (m_loading)
    {
        ImGui::Text("Image model: loading...");
    }
    else if (m_sd.info)
    {
        ImGui::Text("Image model: selected, not loaded");
    }
    else
    {
        ImGui::TextDisabled("Image model: no selection");
    }

    if (m_generateMaterialMaps)
    {
        if (m_materialReady && m_material.info)
            ImGui::TextWrapped("Material model: %s", m_material.info->caption.c_str());
        else if (m_material.info)
            ImGui::Text("Material model: selected, not loaded");
        else
            ImGui::TextDisabled("Material model: no selection");
    }
}

void SDContext::BuildAssetEditorUI(
    donut::engine::Scene* scene,
    nvrhi::IDevice* device,
    std::shared_ptr<donut::vfs::IFileSystem> rootFs,
    std::function<void()> invalidateMaterialCaches,
    std::function<void(const AssetInfo&)> assetSelected)
{
    if (device)
        m_device = device;
    m_rootFs = std::move(rootFs);
    m_invalidateMaterialCaches = std::move(invalidateMaterialCaches);

    if (!m_sdPluginAvailable || !m_sd.info)
    {
        ImGui::TextDisabled("No SD image model is available; select one in Options");
        return;
    }

    const bool optionBusy = m_loading || m_generating ||
        m_batchNextIndex >= 0 || m_batchPendingStart;
    if (optionBusy)
        ImGui::BeginDisabled();

    const bool materialOptionChanged = ImGui::Checkbox(
        "Replace roughness/metallic maps (Marigold)",
        &m_generateMaterialMaps);
    if (m_generateMaterialMaps)
    {
        ImGui::SliderInt("Marigold Steps", &m_materialSteps, 1, 20);
    }

    if (optionBusy)
        ImGui::EndDisabled();

    if (materialOptionChanged)
    {
        donut::log::info(
            "SD: Material-map generation %s",
            m_generateMaterialMaps ? "enabled" : "disabled");
        RestartSDInstances();
        return;
    }

    const bool materialSelectionMissing = m_generateMaterialMaps && !m_material.info;
    const bool modelsReady = m_sdReady &&
        (!m_generateMaterialMaps || m_materialReady);
    if (!modelsReady)
    {
        std::string selected = "Selected image model: " + m_sd.info->caption;
        if (m_generateMaterialMaps && m_material.info)
            selected += " + " + m_material.info->caption;
        ImGui::TextWrapped("%s", selected.c_str());

        if (materialSelectionMissing)
        {
            ImGui::TextDisabled("Select a material-map model in Options");
        }
        else if (m_loading)
        {
            ImGui::TextDisabled("Loading model(s), please wait...");
        }
        else
        {
            if (ImGui::Button("Retry Model Load", ImVec2(ImGui::GetContentRegionAvail().x, 0)))
                LoadSelectedModels();
            ImGui::TextDisabled("The selected model is not loaded");
        }
        return;
    }

    bool assetListRefreshed = false;
    if (scene && scene->GetSceneGraph())
    {
        if (!m_assetsPopulated)
        {
            RefreshAssetList(scene);
            assetListRefreshed = true;
        }
    }
    else if (m_assetsPopulated)
    {
        m_assets.clear();
        m_selectedAsset = -1;
        m_assetsPopulated = false;
    }

    if (assetListRefreshed && assetSelected &&
        m_selectedAsset >= 0 && m_selectedAsset < static_cast<int>(m_assets.size()))
    {
        assetSelected(m_assets[m_selectedAsset]);
    }

    if (m_batchPendingStart && !m_generating)
    {
        m_batchPendingStart = false;
        const int index = m_batchNextIndex++;
        if (m_batchNextIndex >= static_cast<int>(m_assets.size()))
            m_batchNextIndex = -1;
        donut::log::info(
            "SD batch: starting asset %d/%d",
            index + 1, m_batchTotal);
        RunGenerate(index, m_prompt);
    }

    bool resultReady = false;
    bool resultSucceeded = false;
    {
        std::lock_guard lock(m_resultMutex);
        resultReady = m_generateResult.ready;
        resultSucceeded = m_generateResult.succeeded;
    }
    if (resultReady && !m_generating)
    {
        ApplyGenerateResult();
        if (!resultSucceeded)
        {
            m_batchNextIndex = -1;
            m_batchPendingStart = false;
            m_batchTotal = 0;
        }
        else if (m_batchNextIndex >= 0 &&
            m_batchNextIndex < static_cast<int>(m_assets.size()))
        {
            m_batchPendingStart = true;
        }
        else
        {
            m_batchTotal = 0;
        }
    }

    if (m_assets.empty())
    {
        ImGui::Text("No textured assets found in the scene");
        return;
    }

    ImGui::PushStyleColor(ImGuiCol_Text, kTitleColor);
    ImGui::Text("Stable Diffusion - Asset Editor");
    ImGui::PopStyleColor();
    ImGui::Separator();

    constexpr float thumbnailSize = 48.f;
    constexpr float itemHeight = thumbnailSize + 8.f;
    const float listHeight = std::min(
        itemHeight * 6.f,
        itemHeight * static_cast<float>(m_assets.size()));

    ImGui::Text("Assets (%d)", static_cast<int>(m_assets.size()));
    if (ImGui::BeginChild("SDAssetList", ImVec2(0, listHeight), true))
    {
        for (int i = 0; i < static_cast<int>(m_assets.size()); ++i)
        {
            auto& asset = m_assets[i];
            ImGui::PushID(i);
            const ImVec2 cursor = ImGui::GetCursorScreenPos();
            if (ImGui::Selectable(
                "##asset",
                m_selectedAsset == i,
                0,
                ImVec2(0, itemHeight)))
            {
                m_selectedAsset = i;
                if (assetSelected)
                    assetSelected(asset);
            }

            ImGui::SameLine();
            ImGui::SetCursorScreenPos(ImVec2(cursor.x + 4, cursor.y + 4));
            nvrhi::ITexture* texture =
                asset.material->baseOrDiffuseTexture->texture.Get();
            if (texture)
                ImGui::Image(reinterpret_cast<ImTextureID>(texture),
                    ImVec2(thumbnailSize, thumbnailSize));
            else
                ImGui::Dummy(ImVec2(thumbnailSize, thumbnailSize));

            ImGui::SameLine();
            ImGui::BeginGroup();
            std::string displayName = asset.materialName;
            if (displayName.length() > 30)
                displayName = displayName.substr(0, 27) + "...";
            ImGui::Text("%s", displayName.c_str());

            std::string filename = asset.texturePath;
            const auto slash = filename.find_last_of("/\\");
            if (slash != std::string::npos)
                filename = filename.substr(slash + 1);
            if (filename.length() > 35)
                filename = filename.substr(0, 32) + "...";
            ImGui::TextDisabled("%s", filename.c_str());

            if (asset.modified)
            {
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(1.f, .6f, 0.f, 1.f), "[modified]");
            }
            if (asset.generatedMaterialTexture)
            {
                ImGui::SameLine();
                ImGui::TextColored(
                    ImVec4(.4f, .8f, 1.f, 1.f),
                    asset.useGeneratedMaterialMaps
                        ? "[generated maps]"
                        : "[original maps]");
            }
            ImGui::EndGroup();
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
    ImGui::Separator();

    if (m_selectedAsset >= 0 && m_selectedAsset < static_cast<int>(m_assets.size()))
    {
        auto& selected = m_assets[m_selectedAsset];
        nvrhi::ITexture* preview = selected.material->baseOrDiffuseTexture->texture.Get();
        if (preview)
        {
            constexpr float previewSize = 128.f;
            ImGui::Image(
                reinterpret_cast<ImTextureID>(preview),
                ImVec2(previewSize, previewSize));
            if (selected.modified && selected.originalTextureHandle)
            {
                ImGui::SameLine();
                ImGui::BeginGroup();
                ImGui::TextDisabled("Original:");
                ImGui::Image(
                    reinterpret_cast<ImTextureID>(selected.originalTextureHandle.Get()),
                    ImVec2(previewSize, previewSize));
                ImGui::EndGroup();
            }
        }
    }

    const bool batchRunning = m_batchNextIndex >= 0 || m_batchPendingStart;
    const bool generationControlsBusy = m_generating || batchRunning;
    if (generationControlsBusy)
        ImGui::BeginDisabled();
    ImGui::Separator();
    ImGui::Text("Prompt:");
    ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x);
    const bool promptSubmitted = ImGui::InputText(
        "##sdPrompt",
        m_prompt,
        sizeof(m_prompt),
        ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::PopItemWidth();

    if (m_selectedAsset >= 0 &&
        m_selectedAsset < static_cast<int>(m_assets.size()))
    {
        auto& selected = m_assets[m_selectedAsset];
        ImGui::Separator();
        if (!selected.generatedMaterialTexture)
            ImGui::BeginDisabled();
        bool useGeneratedMaps = selected.useGeneratedMaterialMaps;
        if (ImGui::Checkbox(
            "Use generated roughness/metallic maps",
            &useGeneratedMaps))
            SetAssetMaterialMaps(m_selectedAsset, useGeneratedMaps);
        if (!selected.generatedMaterialTexture)
            ImGui::EndDisabled();
    }

    const bool supportsImg2Img = !m_sd.info || m_sd.info->supportsImageToImage;
    if (!supportsImg2Img)
        m_txt2ImgMode = true;

    ImGui::Text("Mode:");
    if (!supportsImg2Img)
        ImGui::BeginDisabled();
    ImGui::Checkbox("Generate from prompt only (txt2img)", &m_txt2ImgMode);
    if (!supportsImg2Img)
        ImGui::EndDisabled();
    ImGui::Checkbox("Apply prompt to all assets", &m_applyToAll);

    const bool referenceEditing = !m_txt2ImgMode && m_sd.info &&
        m_sd.info->usesReferenceImageEditing;
    if (m_txt2ImgMode)
        ImGui::TextDisabled("The image will be generated from the text prompt.");
    else if (referenceEditing)
        ImGui::TextDisabled("The existing texture is a reference for prompt-guided editing.");
    else
        ImGui::TextDisabled("The existing texture is transformed using denoising strength.");

    if (ImGui::TreeNode("Advanced Settings"))
    {
        if (!m_txt2ImgMode)
        {
            if (referenceEditing)
                ImGui::BeginDisabled();
            ImGui::SliderFloat("Strength", &m_runtimeConfig.strength, 0.f, 1.f, "%.2f");
            if (referenceEditing)
            {
                ImGui::EndDisabled();
                ImGui::TextDisabled("Strength is not used by reference-image editing.");
            }
        }
        ImGui::SliderInt("Steps", &m_runtimeConfig.steps, 1, 20);
        ImGui::SliderFloat("CFG Scale", &m_runtimeConfig.cfg_scale, .1f, 15.f, "%.1f");
        int seed = static_cast<int>(m_runtimeConfig.seed);
        if (ImGui::InputInt("Seed", &seed))
            m_runtimeConfig.seed = seed;
        ImGui::TreePop();
    }

    if (generationControlsBusy)
        ImGui::EndDisabled();
    const bool hasTarget = m_applyToAll ||
        (m_selectedAsset >= 0 && m_selectedAsset < static_cast<int>(m_assets.size()));
    const bool materialReady = !m_generateMaterialMaps || m_materialInstance;
    const bool canGenerate = !m_generating && !batchRunning &&
        std::strlen(m_prompt) > 0 && hasTarget && materialReady;
    if (!canGenerate)
        ImGui::BeginDisabled();

    const char* generateLabel = m_applyToAll
        ? "Generate & Apply to All"
        : "Generate & Apply";
    const bool generateRequested =
        ImGui::Button(generateLabel, ImVec2(ImGui::GetContentRegionAvail().x, 0)) ||
        promptSubmitted;
    if (generateRequested && canGenerate)
    {
        if (m_applyToAll)
        {
            m_batchTotal = static_cast<int>(m_assets.size());
            m_batchNextIndex = m_assets.size() > 1 ? 1 : -1;
            m_batchPendingStart = false;
            donut::log::info("SD batch: starting asset 1/%d", m_batchTotal);
            RunGenerate(0, m_prompt);
        }
        else
        {
            RunGenerate(m_selectedAsset, m_prompt);
        }
    }
    if (!canGenerate)
        ImGui::EndDisabled();

    if (m_generating || batchRunning)
    {
        if (batchRunning || m_batchTotal > 1)
        {
            const int currentAsset = m_batchTotal -
                (m_batchNextIndex >= 0
                    ? static_cast<int>(m_assets.size()) - m_batchNextIndex
                    : 0);
            ImGui::TextColored(
                ImVec4(1.f, 1.f, 0.f, 1.f),
                "Generating... (%d/%d)",
                currentAsset,
                m_batchTotal);
        }
        else
        {
            ImGui::TextColored(ImVec4(1.f, 1.f, 0.f, 1.f), "Generating...");
        }
    }

    if (m_selectedAsset >= 0 && m_selectedAsset < static_cast<int>(m_assets.size()))
    {
        if (m_assets[m_selectedAsset].modified &&
            ImGui::Button("Revert to Original", ImVec2(ImGui::GetContentRegionAvail().x, 0)))
            RevertAsset(m_selectedAsset);
    }
    else if (!m_applyToAll)
    {
        ImGui::TextDisabled("Select an asset or enable 'Apply prompt to all assets'");
    }
}
