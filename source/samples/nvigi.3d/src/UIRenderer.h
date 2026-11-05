// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#pragma once

#include <windows.h>
#include <shlobj.h>   // SHGetKnownFolderPath, FOLDERID_Fonts

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "NVIGISample.h"
#include "nvigi/NVIGIContext.h"
#include "UIData.h"

#include <donut/app/DeviceManager.h>
#include <imgui_internal.h>
#include <donut/engine/Scene.h>
#include <nvrhi/nvrhi.h>
#include <donut/app/imgui_renderer.h>

// The sample's own font covers Basic Latin and Latin-1 only, so the glyphs for everything else have
// to come from the system. Which fonts those are is Windows' decision, not ours: it keeps the
// installed files and the fallback order it uses for them in the registry, which is how a Japanese
// or Korean desktop ends up drawing this UI with the same fonts as the rest of the machine.
namespace systemfonts
{
    // U+4E2D is the hanzi for "middle", one of the most common characters in Chinese and also used
    // in Japanese and Korean: every font that covers CJK has it, and no font without CJK does, so
    // it is what we probe the atlas with. Written as a code point to keep this file ASCII - the
    // compiler reads the file in the machine's code page, and a literal here would not survive it.
    constexpr ImWchar kHanzi = 0x4E2D;

    // A CJK font fills a 2048x4096 atlas on its own. This is where we stop handing files to the
    // rasterizer, so a machine whose fallback list holds no CJK font cannot grow it without end.
    constexpr int kMaxAtlasPixels = 4096 * 4096;

    // Windows still ships and registers bitmap fonts (sserife.fon is MS Sans Serif, and there are
    // ten more here), and handing one to ImGui takes the process down: stb_truetype reads the
    // tables without checking them first. They cannot turn up in a fallback list, but they can be
    // the desktop's own UI font, so check the file starts the way a TrueType or OpenType one does.
    inline bool IsScalableFont(const std::filesystem::path& file)
    {
        std::ifstream stream(file, std::ios::binary);
        char tag[4] = {};
        if (!stream.read(tag, sizeof(tag)))
            return false;  // missing, unreadable, or far too small to be a font

        return memcmp(tag, "\x00\x01\x00\x00", 4) == 0  // TrueType outlines
            || memcmp(tag, "true", 4) == 0              // the same, with Apple's older tag
            || memcmp(tag, "OTTO", 4) == 0              // CFF outlines
            || memcmp(tag, "ttcf", 4) == 0;             // a collection of either
    }

    // Windows names this folder "Fonts" in every language (only the name Explorer displays is
    // localised), but ask for it rather than assembling it: where it lives is Windows' business.
    inline std::filesystem::path Directory()
    {
        PWSTR fonts = nullptr;
        if (FAILED(SHGetKnownFolderPath(FOLDERID_Fonts, 0, nullptr, &fonts)))
            return {};

        std::filesystem::path directory = fonts;
        CoTaskMemFree(fonts);
        return directory;
    }

    // Registry value names list the faces a file holds: "Segoe UI (TrueType)" but also
    // "Microsoft YaHei & Microsoft YaHei UI (TrueType)".
    inline bool NamesFace(std::wstring_view valueName, const std::wstring& face)
    {
        if (const size_t suffix = valueName.rfind(L" ("); suffix != std::wstring_view::npos)
            valueName = valueName.substr(0, suffix);

        for (size_t start = 0; start <= valueName.size();)
        {
            size_t end = valueName.find(L" & ", start);
            if (end == std::wstring_view::npos)
                end = valueName.size();
            if (valueName.substr(start, end - start) == face)
                return true;
            start = end + 3;
        }
        return false;
    }

    // Empty when the face is not installed under a name we recognise, which is not fatal: the
    // caller carries on with the linked fonts below.
    inline std::filesystem::path FileForFace(const std::wstring& face)
    {
        // Fonts installed for one user are in HKEY_CURRENT_USER, and hold a path, not a file name.
        for (HKEY root : { HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE })
        {
            HKEY key = nullptr;
            if (RegOpenKeyExW(root, L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Fonts",
                    0, KEY_READ, &key) != ERROR_SUCCESS)
                continue;

            std::filesystem::path file;
            for (DWORD index = 0; file.empty(); ++index)
            {
                wchar_t name[256] = {};
                wchar_t value[MAX_PATH] = {};
                DWORD nameLength = (DWORD)std::size(name) - 1;       // the buffers are zeroed and
                DWORD valueLength = sizeof(value) - sizeof(wchar_t); // keep room for a terminator,
                                                                     // which REG_SZ data may lack
                const LSTATUS status = RegEnumValueW(key, index, name, &nameLength, nullptr, nullptr,
                    (LPBYTE)value, &valueLength);
                if (status == ERROR_MORE_DATA)
                    continue;  // a name or path longer than we hold: skip that one, keep looking
                if (status != ERROR_SUCCESS)
                    break;
                if (NamesFace(name, face))
                    file = Directory() / value;  // an absolute value replaces the directory
            }

            RegCloseKey(key);
            if (!file.empty())
                return file;
        }
        return {};
    }

    // The files Windows falls back to when 'face' has no glyph for a code point, in its own order.
    // Entries read "MSYH.TTC,Microsoft YaHei UI,128,96"; only the file is of use to us, because a
    // face name says nothing about which code points the file actually holds.
    inline std::vector<std::wstring> FallbackFiles(const std::wstring& face)
    {
        static const wchar_t* linkKey =
            L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\FontLink\\SystemLink";

        DWORD size = 0;  // ask for the size first: these lists can be edited and have no fixed bound
        if (RegGetValueW(HKEY_LOCAL_MACHINE, linkKey, face.c_str(), RRF_RT_REG_MULTI_SZ,
                nullptr, nullptr, &size) != ERROR_SUCCESS)
            return {};

        std::vector<wchar_t> value(size / sizeof(wchar_t) + 2, L'\0');
        if (RegGetValueW(HKEY_LOCAL_MACHINE, linkKey, face.c_str(), RRF_RT_REG_MULTI_SZ,
                nullptr, value.data(), &size) != ERROR_SUCCESS)
            return {};

        std::vector<std::wstring> files;
        for (const wchar_t* entry = value.data(); *entry; entry += wcslen(entry) + 1)
        {
            const wchar_t* comma = wcschr(entry, L',');
            std::wstring file(entry, comma ? comma : entry + wcslen(entry));
            if (!file.empty() && std::find(files.begin(), files.end(), file) == files.end())
                files.push_back(file);  // the list repeats files with different scaling factors
        }
        return files;
    }
}

void pushDisabled() {
    ImGui::PushItemFlag(ImGuiItemFlags_Disabled, true);
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ImGui::GetStyle().Alpha * 0.5f);
}
void popDisabled() {
    ImGui::PopItemFlag();
    ImGui::PopStyleVar();
}

class UIRenderer : public ImGui_Renderer
{
private:
    std::shared_ptr<NVIGISample> m_app;
    std::shared_ptr<RegisteredFont> m_font_small = nullptr;
    std::shared_ptr<RegisteredFont> m_font_medium = nullptr;
    std::shared_ptr<RegisteredFont> m_font_large = nullptr;
    UIData& m_ui;
    bool m_fontsMerged = false;
    bool m_fontsChecked = false;
    bool m_missingCJK = false;

    bool    m_dev_view = false;

public:
    UIRenderer(DeviceManager* deviceManager, std::shared_ptr<NVIGISample> app, UIData& ui)
        : ImGui_Renderer(deviceManager)
        , m_app(app)
        , m_ui(ui) {

        m_font_small = this->CreateFontFromFile(*(app->GetRootFs()), "/media/fonts/DroidSans/DroidSans-Mono.ttf", 16.f);
        m_font_medium = this->CreateFontFromFile(*(app->GetRootFs()), "/media/fonts/DroidSans/DroidSans-Mono.ttf", 20.f);
        m_font_large = this->CreateFontFromFile(*(app->GetRootFs()), "/media/fonts/DroidSans/DroidSans-Mono.ttf", 25.f);

        // IMGUI by default writes in srgb colorSpace, but our back buffer is in rgb, we will simply pre-empt this by gamma shifting the colors.
        auto invGamma = 1.f / 2.2f;
        for (auto i = 0; i < ImGuiCol_COUNT; i++) {
            ImGui::GetStyle().Colors[i].x = powf(ImGui::GetStyle().Colors[i].x, invGamma);
            ImGui::GetStyle().Colors[i].y = powf(ImGui::GetStyle().Colors[i].y, invGamma);
            ImGui::GetStyle().Colors[i].z = powf(ImGui::GetStyle().Colors[i].z, invGamma);
            ImGui::GetStyle().Colors[i].w = powf(ImGui::GetStyle().Colors[i].w, invGamma);
        }
    }

    // DroidSans-Mono is registered with ImGui's default glyph range - Basic Latin and Latin-1 - so
    // any other code point has no glyph and is drawn as '?', which is what a reply in Chinese looks
    // like. Merge the system's own fonts into the UI font. This has to run before the base class
    // opens the frame: the font atlas is locked between NewFrame() and Render().
    virtual void Animate(float elapsedTimeSeconds) override
    {
        // ImGui_Renderer::Animate() registers the fonts on its first call, and their size is only
        // known once it has built the atlas, so this runs on the second frame.
        if (imgui_nvrhi && !m_beginFrameCalled && !m_fontsMerged && m_font_medium->GetScaledFont())
        {
            m_fontsMerged = true;
            mergeSystemFonts();
        }

        ImGui_Renderer::Animate(elapsedTimeSeconds);

        // Rasterizing is done by now, so the font itself can say whether the system had the glyphs.
        // This is also what decides the message below, so nothing has to guess what a font holds.
        if (m_fontsMerged && !m_fontsChecked && ImGui::GetIO().Fonts->IsBuilt())
        {
            m_fontsChecked = true;
            m_missingCJK = !m_font_medium->GetScaledFont()->FindGlyphNoFallback(systemfonts::kHanzi);
            if (m_missingCJK)
                donut::log::warning("No system font with CJK glyphs was found, such text will be drawn as '?'");
        }
    }

    virtual void DisplayScaleChanged(float scaleX, float scaleY) override
    {
        ImGui_Renderer::DisplayScaleChanged(scaleX, scaleY);

        // When the sample asks for explicit scaling, the base class clears the atlas to rasterize
        // the fonts again at the new scale, which takes the merged system fonts with it.
        if (m_supportExplicitDisplayScaling)
            m_fontsMerged = m_fontsChecked = false;
    }

private:

    // The font this desktop draws its own UI with, then the fonts Windows falls back to for it,
    // merged in that order until Chinese is covered. Earlier fonts win for code points they share,
    // so the text keeps the look the rest of the machine has.
    void mergeSystemFonts()
    try
    {
        NONCLIENTMETRICSW metrics = {};
        metrics.cbSize = sizeof(metrics);
        if (!SystemParametersInfoW(SPI_GETNONCLIENTMETRICS, sizeof(metrics), &metrics, 0))
            return;

        const std::wstring uiFace(metrics.lfMessageFont.lfFaceName,
            wcsnlen(metrics.lfMessageFont.lfFaceName, LF_FACESIZE));
        std::vector<std::filesystem::path> candidates;
        if (std::filesystem::path file = systemfonts::FileForFace(uiFace); !file.empty())
            candidates.push_back(file);
        for (const std::wstring& file : systemfonts::FallbackFiles(uiFace))
        {
            const std::filesystem::path path = systemfonts::Directory() / file;
            if (std::find(candidates.begin(), candidates.end(), path) == candidates.end())
                candidates.push_back(path);
        }

        ImFontAtlas* atlas = ImGui::GetIO().Fonts;
        bool merged = false;
        for (const std::filesystem::path& candidate : candidates)
        {
            if (!systemfonts::IsScalableFont(candidate) || !mergeFont(candidate))
                continue;
            merged = true;

            // Let the atlas say when we are done rather than trusting a font's name: names are
            // localised, the mapper substitutes silently, several of the linked files are not
            // installed, and at least one stock font (meiryo.ttc) rasterizes to nothing here.
            atlas->Build();
            if (m_font_medium->GetScaledFont()->FindGlyphNoFallback(systemfonts::kHanzi)
                || atlas->TexWidth * atlas->TexHeight > systemfonts::kMaxAtlasPixels)
                break;
        }

        if (merged)
            atlas->TexID = 0;  // makes ImGui_NVRHI re-upload the atlas
    }
    catch (const std::exception& error)
    {
        // These fonts are whatever the machine has registered, and the UI works without them: the
        // text comes out as '?' and the message above says so. Never worth taking the sample down.
        donut::log::warning("Could not merge the system fonts: %s", error.what());
    }
    catch (...)
    {
        donut::log::warning("Could not merge the system fonts");
    }

    bool mergeFont(const std::filesystem::path& file)
    {
        // Everything the font holds above Latin-1: code points it does not have are skipped, and
        // the ones already in the atlas keep their glyph. A CJK font costs about 32MB of atlas, so
        // this goes into the one font buildUI() pushes - add the small and large ones if used.
        //
        // Dear ImGui 1.92 rasterizes glyphs on demand and makes this range (and the atlas budget
        // that comes with it) unnecessary, but only once the renderer sets
        // ImGuiBackendFlags_RendererHasTextures, which donut's ImGui_NVRHI does not. That upgrade
        // also retires io.Fonts->TexID, ImFont::FontSize and ImFont::FindGlyphNoFallback(), which
        // this file and donut's backend both use, so the two have to move together.
        static const ImWchar ranges[] = { 0x0100, 0xFFFD, 0 };

        ImFontConfig config;
        config.MergeMode = true;
        config.DstFont = m_font_medium->GetScaledFont();  // merge into this font, not the last one added
        config.OversampleH = 1;                           // CJK glyphs are dense: oversampling them
        config.OversampleV = 1;                           // costs atlas space for no visible gain
        config.PixelSnapH = true;

        // ImGui reads the name as UTF-8, and a font installed for one user sits under their
        // profile, which can be spelled in any script at all.
        const std::u8string path = file.u8string();
        const bool merged = ImGui::GetIO().Fonts->AddFontFromFileTTF((const char*)path.c_str(),
            config.DstFont->FontSize, &config, ranges) != nullptr;
        if (merged)
            donut::log::info("UI text: taking non-Latin glyphs from %s", (const char*)path.c_str());
        return merged;
    }

protected:

    bool combo(const std::string& label, const std::vector<std::string>& values, std::string& value)
    {
        int index = -1;
        for (auto i = 0; i < values.size(); ++i) {
            if (values[i] == value) 
            {
                index = i;
                break;
            }
        }

        bool changed = false;
        if (ImGui::BeginCombo(label.c_str(), values[index].c_str()))
        {
            for (auto i = 0; i < values.size(); ++i)
            {
                bool is_selected = i == index;
                if (ImGui::Selectable(values[i].c_str(), is_selected))
                {
                    changed = index != i;
                    index = i;
                }
                if (is_selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        value = values[index];

        return changed;
    }

    virtual void buildUI(void) override
    {

        int width, height;
        GetDeviceManager()->GetWindowDimensions(width, height);

        //ImGui::SetNextWindowPos(ImVec2(width * 0.25f, height * 0.5f), 0, ImVec2(0.f, 0.5f));
        ImGui::SetNextWindowPos(ImVec2(width * 0.02f, height * 0.5f), 0, ImVec2(0.f, 0.5f));
        ImGui::SetNextWindowBgAlpha(0.75f);
        ImGui::PushFont(m_font_medium->GetScaledFont());
        ImGui::Begin("NVIGI AI Sample", 0, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse);

        if (m_missingCJK)
            ImGui::TextColored(ImVec4(1.f, 0.4f, 0.4f, 1.f),
                "[no system font with CJK glyphs: such text is drawn as '?']");

        ImGui::Text("Renderer: %s", GetDeviceManager()->GetRendererString());

        size_t current = 0;
        size_t budget = 0;
        if (NVIGIContext::Get().GetVRAMStats(current, budget))
            ImGui::Text("VRAM: %.2f/%.2fGB", current / (1024.0 * 1024.0 * 1024.0), budget / (1024.0 * 1024.0 * 1024.0));
        else
            ImGui::TextUnformatted("VRAM: unavailable");

        double fps = 1.0 / GetDeviceManager()->GetAverageFrameTimeSeconds();
        ImGui::Text("FPS: %.0f ", fps);

        m_ui.Resolution = { 1920, 1080 };

        NVIGIContext::Get().BuildUI();

        ImGui::End();
        ImGui::PopFont();
    }
};
