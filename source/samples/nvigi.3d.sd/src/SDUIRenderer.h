// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

#include <donut/app/DeviceManager.h>
#include <donut/app/imgui_renderer.h>
#include <imgui.h>

#include "AssetCameraPresets.h"
#include "NVIGISample.h"
#include "UIData.h"
#include "nvigi/SDContext.h"

class SDUIRenderer : public ImGui_Renderer
{
public:
    SDUIRenderer(
        DeviceManager* deviceManager,
        std::shared_ptr<NVIGISample> app,
        UIData& ui)
        : ImGui_Renderer(deviceManager)
        , m_app(std::move(app))
        , m_ui(ui)
        , m_cameraPresets(
            m_app->GetRootFs(),
            "/media/sd-camera-poses.json")
    {
        m_smallFont = CreateFontFromFile(
            *m_app->GetRootFs(),
            "/media/fonts/DroidSans/DroidSans-Mono.ttf",
            16.f);
        m_mediumFont = CreateFontFromFile(
            *m_app->GetRootFs(),
            "/media/fonts/DroidSans/DroidSans-Mono.ttf",
            20.f);

        if (!m_cameraPresets.Load())
        {
            donut::log::warning(
                "SD: %s",
                m_cameraPresets.GetStatus().c_str());
        }
        const float inverseGamma = 1.f / 2.2f;
        for (int i = 0; i < ImGuiCol_COUNT; ++i)
        {
            ImGui::GetStyle().Colors[i].x =
                std::pow(ImGui::GetStyle().Colors[i].x, inverseGamma);
            ImGui::GetStyle().Colors[i].y =
                std::pow(ImGui::GetStyle().Colors[i].y, inverseGamma);
            ImGui::GetStyle().Colors[i].z =
                std::pow(ImGui::GetStyle().Colors[i].z, inverseGamma);
            ImGui::GetStyle().Colors[i].w =
                std::pow(ImGui::GetStyle().Colors[i].w, inverseGamma);
        }
    }

protected:
    void buildUI() override
    {
        int width = 0;
        int height = 0;
        GetDeviceManager()->GetWindowDimensions(width, height);
        m_ui.Resolution = { width, height };

        const ImVec2 minWindowSize(360.f, 240.f);
        const ImVec2 maxWindowSize(
            std::max(minWindowSize.x, width * .96f),
            std::max(minWindowSize.y, height * .96f));
        ImGui::SetNextWindowSizeConstraints(minWindowSize, maxWindowSize);
        ImGui::SetNextWindowPos(
            ImVec2(width * .02f, height * .02f),
            ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(
            ImVec2(width * .32f, height * .96f),
            ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowBgAlpha(.88f);
        ImGui::PushFont(m_mediumFont->GetScaledFont());
        ImGui::Begin(
            "NVIGI Stable Diffusion 3D Sample##UnifiedLeft",
            nullptr,
            ImGuiWindowFlags_NoCollapse);

        ImGui::Text("Renderer: %s", GetDeviceManager()->GetRendererString());
        size_t currentVram = 0;
        size_t budget = 0;
        if (SDContext::Get().GetVRAMStats(currentVram, budget))
            ImGui::Text(
                "VRAM: %.2f/%.2f GB",
                currentVram / (1024.0 * 1024.0 * 1024.0),
                budget / (1024.0 * 1024.0 * 1024.0));
        else
            ImGui::TextUnformatted("VRAM: unavailable");
        ImGui::Text(
            "FPS: %.0f",
            1.0 / GetDeviceManager()->GetAverageFrameTimeSeconds());
        SDContext::Get().BuildControlUI();

        ImGui::PopFont();
        ImGui::PushFont(m_smallFont->GetScaledFont());
        ImGui::Separator();

        SDContext::Get().BuildAssetEditorUI(
            m_app->GetScene(),
            GetDeviceManager()->GetDevice(),
            m_app->GetRootFs(),
            [app = m_app] { app->InvalidateMaterialCaches(); },
            [this](const SDContext::AssetInfo& asset)
            {
                ApplyCameraPreset(asset);
            });

        ImGui::PopFont();
        ImGui::End();
    }

private:
    AssetCameraKey MakeCameraKey(const SDContext::AssetInfo& asset) const
    {
        AssetCameraKey key;
        key.scene = m_app->GetCurrentSceneName();
        key.texture = asset.texturePath;
        if (asset.material)
        {
            key.model = asset.material->modelFileName;
            key.materialIndex = asset.material->materialIndexInModel;
        }
        return key;
    }

    void ApplyCameraPreset(const SDContext::AssetInfo& asset)
    {
        const AssetCameraKey key = MakeCameraKey(asset);
        if (const auto pose = m_cameraPresets.Find(key))
        {
            if (m_app->ApplyCameraPose(*pose))
                return;

            donut::log::warning(
                "SD: Ignoring invalid saved camera view for '%s'",
                asset.texturePath.c_str());
        }
    }

    std::shared_ptr<NVIGISample> m_app;
    std::shared_ptr<RegisteredFont> m_smallFont;
    std::shared_ptr<RegisteredFont> m_mediumFont;
    UIData& m_ui;
    AssetCameraPresets m_cameraPresets;
};
