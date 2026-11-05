// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#define _SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING 1

#include "NVIGIContext.h"

#include <donut/core/math/math.h>
#include <donut/core/math/basics.h>
#include <imgui.h>
#include <donut/app/imgui_renderer.h>

#if USE_DX12
#include <d3d12.h>
#include <nvrhi/d3d12.h>
#endif

#include "nvigi_vulkan.h"

// NVIGI headers (many come via wrappers in NVIGIContext.h)
#include <nvigi.h>
#include <nvigi_ai.h>               // For kModelFlagRequiresDownload
#include <nvigi_hwi_common.h>      // For IHWICommon interface
#include <nvigi_hwi_cuda.h>        // For CUDA plugin ID
#include <nvigi_security.h>        // For verifyEmbeddedSignature
#include <nvigi_stl_helpers.h>     // For CpuData, InferenceDataAudio
#include <cstdarg>                 // For the PerfRow(...) varargs helper
#include <source/utils/nvigi.dsound/player.h>  // For audio playback
#include "cxx_wrappers/asr/audio.hpp"

// Note: nvigi_gpt.h, nvigi_asr_whisper.h, nvigi_tts_chatterbox.h, nvigi_cloud.h are included via wrappers

// Standard library headers (some redundant with NVIGIContext.h but kept for clarity)
#include <algorithm>
#include <array>
#include <fstream>       // For speaker JSON metadata
#include <string_view>

#include <assert.h>
#include <codecvt>       // For wstring_convert
#include <filesystem>    // For path operations
#include <regex>         // For regex operations

#ifndef _WIN32
#include <unistd.h>
#include <cstdio>
#include <climits>
#else
#define PATH_MAX MAX_PATH
#include <timeapi.h>
#endif // _WIN32

#include "nvtx3/nvtx3.hpp"

extern "C" __declspec(dllexport) UINT        D3D12SDKVersion = 615;
extern "C" __declspec(dllexport) const char* D3D12SDKPath = ".\\D3D12\\";

namespace fs = std::filesystem;

struct Message {
    enum class Type {
        Question,
        Answer
    } type;
    std::string text;
};

static std::vector<Message> messages =
{
};

constexpr ImU32 TITLE_COL = IM_COL32(0, 255, 0, 255);

// Backend strings are used instead of plugin IDs for cleaner code
// Empty string "" represents "no backend available"

static std::wstring GetNVIGICoreDllLocation() {

    char path[PATH_MAX] = { 0 };
#ifdef _WIN32
    if (GetModuleFileNameA(nullptr, path, dim(path)) == 0)
        return std::wstring();
#else // _WIN32
    // /proc/self/exe is mostly linux-only, but can't hurt to try it elsewhere
    if (readlink("/proc/self/exe", path, std::size(path)) <= 0)
    {
        // portable but assumes executable dir == cwd
        if (!getcwd(path, std::size(path)))
            return ""; // failure
    }
#endif // _WIN32

    auto basePath = std::filesystem::path(path).parent_path();
    auto dllPath = basePath.wstring().append(L"\\nvigi.core.framework.dll");
    return dllPath;
}

static std::wstring GetNVIGICoreDllPath() {

    char path[PATH_MAX] = { 0 };
#ifdef _WIN32
    if (GetModuleFileNameA(nullptr, path, dim(path)) == 0)
        return std::wstring();
#else // _WIN32
    // /proc/self/exe is mostly linux-only, but can't hurt to try it elsewhere
    if (readlink("/proc/self/exe", path, std::size(path)) <= 0)
    {
        // portable but assumes executable dir == cwd
        if (!getcwd(path, std::size(path)))
            return ""; // failure
    }
#endif // _WIN32

    auto basePath = std::filesystem::path(path).parent_path();
    return basePath;
}

// Helper function to query plugin capabilities
inline std::expected<nvigi::ASRWhisperCapabilitiesAndRequirements*, nvigi::asr::Error> query_capabilities(
    nvigi::IAutoSpeechRecognition* iasr,
    const nvigi::asr::ModelConfig& config,
    std::source_location loc = std::source_location::current()
) {
    // Build creation parameters for capability query
    // Note: Convert string_view to string to get null-terminated c_str()
    std::string model_path_str{config.model_path};

    nvigi::CommonCreationParameters* common = new nvigi::CommonCreationParameters;
    common->numThreads = config.num_threads;
    common->vramBudgetMB = config.vram_budget_mb;
    common->utf8PathToModels = model_path_str.c_str();

    nvigi::ASRWhisperCreationParameters* params = new nvigi::ASRWhisperCreationParameters;

    // Chain common parameters
    if (auto res = params->chain(*common); res != nvigi::kResultOk) {
        delete common;
        delete params;
        return std::unexpected(nvigi::asr::Error(std::format("Failed to chain common parameters at {}:{}", loc.file_name(), loc.line())));
    }

    // Query capabilities
    nvigi::ASRWhisperCapabilitiesAndRequirements* caps{};
    nvigi::getCapsAndRequirements(iasr, *params, &caps);

    // Clean up parameters
    delete common;
    delete params;

    if (!caps) {
        return std::unexpected(nvigi::asr::Error(std::format("Failed to query capabilities at {}:{}", loc.file_name(), loc.line())));
    }

    return caps;
}

// Helper function to query plugin capabilities
inline std::expected<nvigi::CommonCapabilitiesAndRequirements*, nvigi::gpt::Error> query_capabilities(
    nvigi::IGeneralPurposeTransformer* igpt,
    const nvigi::gpt::ModelConfig& config,
    std::source_location loc = std::source_location::current()
) {
    // Build creation parameters for capability query
    // Note: Convert string_view to string to get null-terminated c_str()
    std::string model_path_str{config.model_path};
    std::string guid_str{config.guid};

    nvigi::CommonCreationParameters* common = new nvigi::CommonCreationParameters;
    common->numThreads = config.num_threads;
    common->vramBudgetMB = config.vram_budget_mb;
    common->utf8PathToModels = model_path_str.c_str();
    common->modelGUID = guid_str.empty() ? nullptr : guid_str.c_str();

    nvigi::GPTCreationParameters* params = new nvigi::GPTCreationParameters;

    // Chain common parameters
    if (auto res = params->chain(*common); res != nvigi::kResultOk) {
        delete common;
        delete params;
        return std::unexpected(nvigi::gpt::Error(std::format("Failed to chain common parameters at {}:{}", loc.file_name(), loc.line())));
    }

    params->seed = -1;
    params->maxNumTokensToPredict = 200;
    params->contextSize = config.context_size;

    // Query capabilities
    nvigi::CommonCapabilitiesAndRequirements* caps{};
    nvigi::getCapsAndRequirements(igpt, *params, &caps);

    // Clean up parameters
    delete common;
    delete params;

    if (!caps) {
        return std::unexpected(nvigi::gpt::Error(std::format("Failed to query capabilities at {}:{}", loc.file_name(), loc.line())));
    }

    return caps;
}

// Helper function to query plugin capabilities
inline std::expected<nvigi::TTSChatterboxCapabilitiesAndRequirements*, nvigi::tts::Error> query_capabilities(
    nvigi::ITextToSpeech* itts,
    const nvigi::tts::ModelConfig& config,
    std::source_location loc = std::source_location::current()
) {
    // Build creation parameters for capability query
    // Note: Convert string_view to string to get null-terminated c_str()
    std::string model_path_str{config.model_path};

    nvigi::CommonCreationParameters* common = new nvigi::CommonCreationParameters;
    common->numThreads = config.num_threads;
    common->vramBudgetMB = config.vram_budget_mb;
    common->utf8PathToModels = model_path_str.c_str();

    nvigi::TTSChatterboxCreationParameters* params = new nvigi::TTSChatterboxCreationParameters;

    // Chain common parameters
    if (auto res = params->chain(*common); res != nvigi::kResultOk) {
        delete common;
        delete params;
        return std::unexpected(nvigi::tts::Error(std::format("Failed to chain common parameters at {}:{}", loc.file_name(), loc.line())));
    }

    // Query capabilities
    nvigi::TTSChatterboxCapabilitiesAndRequirements* caps{};
    nvigi::getCapsAndRequirements(itts, *params, &caps);

    // Clean up parameters
    delete common;
    delete params;

    if (!caps) {
        return std::unexpected(nvigi::tts::Error(std::format("Failed to query capabilities at {}:{}", loc.file_name(), loc.line())));
    }

    return caps;
}

struct TTSLanguageOption {
    const char* code;
    const char* displayName;
    const char* bundledVoiceStem;
};

static constexpr std::array<TTSLanguageOption, 23> kTTSLanguages = {{
    {"ar", "Arabic", "arabic"},
    {"da", "Danish", "danish"},
    {"de", "German", "german"},
    {"el", "Greek", "greek"},
    {"en", "English", "english"},
    {"es", "Spanish", "spanish"},
    {"fi", "Finnish", "finnish"},
    {"fr", "French", "french"},
    {"he", "Hebrew", "hebrew"},
    {"hi", "Hindi", "hindi"},
    {"it", "Italian", "italian"},
    {"ja", "Japanese", "japanese"},
    {"ko", "Korean", "korean"},
    {"ms", "Malay", "malay"},
    {"nl", "Dutch", "dutch"},
    {"no", "Norwegian", "norwegian"},
    {"pl", "Polish", "polish"},
    {"pt", "Portuguese", "portuguese"},
    {"ru", "Russian", "russian"},
    {"sv", "Swedish", "swedish"},
    {"sw", "Swahili", "swahili"},
    {"tr", "Turkish", "turkish"},
    {"zh", "Chinese", "chinese"},
}};

static const TTSLanguageOption* FindTTSLanguage(std::string_view code)
{
    auto it = std::find_if(kTTSLanguages.begin(), kTTSLanguages.end(),
        [code](const TTSLanguageOption& language) { return code == language.code; });
    return it == kTTSLanguages.end() ? nullptr : &*it;
}

static std::string ExtractJSONStringField(std::string_view jsonPrefix, std::string_view field)
{
    const std::string quotedField = "\"" + std::string(field) + "\"";
    size_t pos = jsonPrefix.find(quotedField);
    if (pos == std::string_view::npos)
        return {};

    pos = jsonPrefix.find(':', pos + quotedField.size());
    if (pos == std::string_view::npos)
        return {};

    const size_t valueStart = jsonPrefix.find('"', pos + 1);
    if (valueStart == std::string_view::npos)
        return {};

    const size_t valueEnd = jsonPrefix.find('"', valueStart + 1);
    if (valueEnd == std::string_view::npos)
        return {};

    return std::string(jsonPrefix.substr(valueStart + 1, valueEnd - valueStart - 1));
}

struct TTSVoiceMetadata {
    std::string stem;
    std::string modelType;
    std::string defaultLanguage;
};

static std::string InferLanguageFromBundledVoiceName(std::string_view voiceStem)
{
    auto it = std::find_if(kTTSLanguages.begin(), kTTSLanguages.end(),
        [voiceStem](const TTSLanguageOption& language) { return voiceStem == language.bundledVoiceStem; });
    return it == kTTSLanguages.end() ? std::string{} : std::string(it->code);
}

// Speaker JSON files are large because they contain base64 tensors. All metadata
// written by the extraction tool is at the beginning, so reading a small prefix is
// enough and avoids decoding every embedding merely to populate the UI.
static std::vector<TTSVoiceMetadata> GetTTSVoiceMetadata(const std::wstring& directory)
{
    static std::mutex cacheMutex;
    static std::map<std::wstring, std::vector<TTSVoiceMetadata>> cache;

    std::scoped_lock lock(cacheMutex);
    if (auto cached = cache.find(directory); cached != cache.end())
        return cached->second;

    std::vector<TTSVoiceMetadata> voices;
    std::error_code ec;
    if (fs::exists(directory, ec))
    {
        for (const auto& entry : fs::directory_iterator(directory, ec))
        {
            if (entry.path().extension() != ".json")
                continue;

            TTSVoiceMetadata voice{};
            voice.stem = entry.path().stem().string();
            if (voice.stem == "speaker_base")
                continue;

            std::ifstream file(entry.path(), std::ios::binary);
            if (file)
            {
                std::array<char, 4096> prefix{};
                file.read(prefix.data(), prefix.size());
                const std::string_view jsonPrefix(prefix.data(), static_cast<size_t>(file.gcount()));
                voice.modelType = ExtractJSONStringField(jsonPrefix, "model_type");
                voice.defaultLanguage = ExtractJSONStringField(jsonPrefix, "default_language");
            }

            // Backward compatibility for legacy JSONs. New embeddings should always
            // carry model_type; bundled language-named voices also get a filename
            // fallback until all downstream packages include default_language.
            if (voice.modelType.empty())
            {
                const bool legacyTurbo = voice.stem == "aaron_turbo" ||
                    voice.stem == "lucy_turbo";
                voice.modelType = legacyTurbo ? "turbo" : "multilingual";
            }
            if (!voice.defaultLanguage.empty() && !FindTTSLanguage(voice.defaultLanguage))
            {
                donut::log::warning("Ignoring unsupported default_language '%s' in speaker JSON '%s'",
                    voice.defaultLanguage.c_str(), entry.path().string().c_str());
                voice.defaultLanguage.clear();
            }
            if (voice.defaultLanguage.empty())
                voice.defaultLanguage = InferLanguageFromBundledVoiceName(voice.stem);

            voices.push_back(std::move(voice));
        }
    }

    std::sort(voices.begin(), voices.end(),
        [](const TTSVoiceMetadata& a, const TTSVoiceMetadata& b) { return a.stem < b.stem; });
    cache.emplace(directory, voices);
    return voices;
}

// Chatterbox Turbo and Multilingual embeddings are not interchangeable. Filter
// using the JSON's model_type metadata rather than relying on filename conventions.
static std::vector<std::string> GetPossibleTargetVoices(const std::wstring& directory, nvigi::TTSChatterboxModelType modelType) {
    std::vector<std::string> voices;
    const std::string_view wantedModelType =
        modelType == nvigi::TTSChatterboxModelType::eTurbo ? "turbo" : "multilingual";
    for (const auto& voice : GetTTSVoiceMetadata(directory)) {
        if (voice.modelType == wantedModelType)
            voices.push_back(voice.stem);
    }
    return voices;
}

static std::optional<std::string> GetVoiceDefaultLanguage(const std::wstring& directory, std::string_view voiceStem)
{
    for (const auto& voice : GetTTSVoiceMetadata(directory))
    {
        if (voice.stem == voiceStem && !voice.defaultLanguage.empty())
            return voice.defaultLanguage;
    }
    return std::nullopt;
}

static void ApplyVoiceDefaultLanguage(const std::wstring& directory,
    nvigi::TTSChatterboxModelType modelType, std::string_view voiceStem, std::string& selectedLanguage)
{
    if (modelType == nvigi::TTSChatterboxModelType::eTurbo)
    {
        selectedLanguage = "en";
        return;
    }

    if (auto preferred = GetVoiceDefaultLanguage(directory, voiceStem))
        selectedLanguage = *preferred;
    else if (!FindTTSLanguage(selectedLanguage))
        selectedLanguage = "en";
}

// Speaker-embedding directory. Prefer the explicit path supplied via
// -pathToSpeakerEmbeddings; otherwise use spk_emb/ next to the binary
// (populated at build time by premake's postbuildcommand and at package time via bin_extras).
inline std::wstring GetSpeakerEmbeddingDir(const std::string& /*modelsPath*/, const std::string& explicitDir) {
    if (!explicitDir.empty()) {
        static std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> convert;
        return convert.from_bytes(explicitDir);
    }
    return (fs::path(GetNVIGICoreDllPath()) / "spk_emb").wstring();
}

NVIGIContext& NVIGIContext::Get() {
    static NVIGIContext instance;
    return instance;
}

void NVIGIContext::FramerateLimit()
{
    if (!m_framerateLimiting)
        return;

    nvtx3::scoped_range r{ "FramerateLimit" };

#ifdef _WIN32
    timeBeginPeriod(1);
#endif
    if (m_framerateTimer.running)
    {
        m_framerateTimer.Stop();
        const double leftoverMs = 1000.0 / (double)m_targetFramerate - m_framerateTimer.GetElapsedMiliseconds();
        if (leftoverMs >= 1.0)
        {
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(leftoverMs));
        }
        m_framerateTimer.Start();
    }
    else
    {
        m_framerateTimer.Start();
    }
#ifdef _WIN32
    timeEndPeriod(1);
#endif
}

void NVIGIContext::PresentEnd(donut::app::DeviceManager& manager, uint32_t i)
{
    if (Get().m_hwiCommon)
        Get().m_hwiCommon->SetGpuInferenceSchedulingMode(Get().m_schedulingMode);

    Get().PollASR();
    Get().PollGPT();
    Get().PollTTS();
    Get().FramerateLimit();
}

bool NVIGIContext::CheckPluginCompat(nvigi::PluginID id, const std::string& name)
{
    if (!m_core)
        return false;

    const auto& systemInfo = m_core->getSystemInfo();
    
    // Get adapter info if we have one selected
    nvigi::Adapter adapterInfo = (m_adapter >= 0 && static_cast<size_t>(m_adapter) < systemInfo.getNumAdapters()) ? 
        systemInfo.getAdapter(m_adapter) : nvigi::Adapter(nullptr);

    try {
        auto plugin = systemInfo.getPlugin(id);

        auto reqVendor = plugin.getRequiredAdapterVendor();
        if (reqVendor != nvigi::VendorId::eAny && reqVendor != nvigi::VendorId::eNone &&
            (m_adapter < 0 || reqVendor != adapterInfo.getVendor()))
        {
            donut::log::warning("Plugin %s could not be loaded on adapters from this GPU vendor (found %0x, requires %0x)", 
                name.c_str(), m_adapter >= 0 ? static_cast<uint32_t>(adapterInfo.getVendor()) : 0, static_cast<uint32_t>(reqVendor));
            return false;
        }

        if (reqVendor == nvigi::VendorId::eNVDA && m_adapter >= 0 && 
            plugin.getRequiredAdapterArchitecture() > adapterInfo.getArchitecture())
        {
            donut::log::warning("Plugin %s could not be loaded on this GPU architecture (found %d, requires %d)", 
                name.c_str(), adapterInfo.getArchitecture(), plugin.getRequiredAdapterArchitecture());
            return false;
        }

        if (reqVendor == nvigi::VendorId::eNVDA && m_adapter >= 0 && 
            plugin.getRequiredAdapterDriverVersion() > adapterInfo.getDriverVersion())
        {
            auto adapterDriver = adapterInfo.getDriverVersion();
            auto reqDriver = plugin.getRequiredAdapterDriverVersion();
            donut::log::warning("Plugin %s could not be loaded on this driver (found %d.%d, requires %d.%d)", 
                name.c_str(), adapterDriver.major, adapterDriver.minor, reqDriver.major, reqDriver.minor);
            return false;
        }

        return true;
    }
    catch (...) {
        // Not found
        donut::log::warning("Plugin %s could not be loaded", name.c_str());
        return false;
    }
}

bool NVIGIContext::AddGPTPlugin(const std::string& backend, bool available)
{
    // Convert backend string to plugin ID
    nvigi::PluginID id = nvigi::gpt::backend_to_plugin_id(backend);
    std::string name = "gpt." + backend;
    
    if (CheckPluginCompat(id, name))
    {
        nvigi::IGeneralPurposeTransformer* igpt{};
        nvigi::Result nvigiRes = nvigiGetInterfaceDynamic(id, &igpt, m_core->loadInterface());
        if (nvigiRes != nvigi::kResultOk)
            return false;

        // Query capabilities using modern wrapper
        nvigi::gpt::ModelConfig query_config{
            .backend = backend,
            .guid = "",
            .model_path = m_shippedModelsPath,
            .context_size = 4096,
            .num_threads = 1,
            .vram_budget_mb = m_gpt.m_vramBudget
        };

        auto caps_result = query_capabilities(igpt, query_config);
        if (!caps_result)
        {
            auto unloadFn = m_core->unloadInterface();
            unloadFn(id, igpt);
            donut::log::error("Failed to query GPT capabilities: %s", caps_result.error().what().c_str());
            return false;
        }

        nvigi::CommonCapabilitiesAndRequirements* models = *caps_result;

        for (uint32_t i = 0; i < models->numSupportedModels; i++)
        {
            auto info = std::make_shared<PluginModelInfo>();
            info->m_backend = backend;
            info->m_modelName = models->supportedModelNames[i];
            info->m_pluginName = name;
            info->m_caption = name + " : " + models->supportedModelNames[i];
            info->m_guid = models->supportedModelGUIDs[i];
            info->m_modelRoot = m_shippedModelsPath;
            info->m_vram = models->modelMemoryBudgetMB[i];
            info->m_modelStatus = !available ? ModelStatus::UNAVAILABLE : (models->modelFlags[i] & nvigi::kModelFlagRequiresDownload)
                ? ModelStatus::AVAILABLE_MANUAL_DOWNLOAD : ModelStatus::AVAILABLE_LOCALLY;
            m_gpt.m_pluginModelsMap[info->m_guid].push_back(info);
        }

        auto unloadFn = m_core->unloadInterface();
        unloadFn(id, igpt);
        return true;
    }

    return false;
}

bool NVIGIContext::AddGPTCloudPlugin()
{
    const std::string backend = "cloud";
    nvigi::PluginID id = nvigi::gpt::backend_to_plugin_id(backend);
    const std::string name = "gpt.cloud";

    if (CheckPluginCompat(id, name))
    {
        nvigi::IGeneralPurposeTransformer* igpt{};
        nvigi::Result nvigiRes = nvigiGetInterfaceDynamic(id, &igpt, m_core->loadInterface());
        if (nvigiRes != nvigi::kResultOk)
            return false;

        // Query capabilities using modern wrapper to get list of models
        nvigi::gpt::ModelConfig query_config{
            .backend = backend,
            .guid = "",
            .model_path = m_shippedModelsPath,
            .context_size = 4096,
            .num_threads = 1,
            .vram_budget_mb = m_gpt.m_vramBudget
        };

        auto caps_result = query_capabilities(igpt, query_config);
        if (!caps_result)
        {
            auto unloadFn = m_core->unloadInterface();
            unloadFn(id, igpt);
            donut::log::error("Failed to query GPT cloud capabilities: %s", caps_result.error().what().c_str());
            return false;
        }

        nvigi::CommonCapabilitiesAndRequirements* models = *caps_result;
        std::vector<std::tuple<std::string, std::string>> cloudItems;

        for (uint32_t i = 0; i < models->numSupportedModels; i++)
            cloudItems.push_back({ models->supportedModelGUIDs[i], models->supportedModelNames[i] });

        // Query capabilities for each specific model
        for (auto& item : cloudItems)
        {
            auto guid = std::get<0>(item);
            auto modelName = std::get<1>(item);
            query_config.guid = guid;
            
            auto model_caps_result = query_capabilities(igpt, query_config);
            if (!model_caps_result) continue;
            
            models = *model_caps_result;
            auto cloudCaps = nvigi::findStruct<nvigi::CloudCapabilities>(*models);

            auto info = std::make_shared<PluginModelInfo>();
            info->m_backend = backend;
            info->m_modelName = modelName;
            info->m_pluginName = name;
            info->m_caption = name + " : " + modelName;
            info->m_guid = guid;
            info->m_modelRoot = m_shippedModelsPath;
            info->m_vram = 0;
            info->m_modelStatus = ModelStatus::AVAILABLE_CLOUD;
            info->m_url = cloudCaps->url;
            m_gpt.m_pluginModelsMap[info->m_guid].push_back(info);

        }

        auto unloadFn = m_core->unloadInterface();
        unloadFn(id, igpt);
        return true;
    }

    return false;
}


bool NVIGIContext::AddASRPlugin(const std::string& backend, bool available)
{
    // Convert backend string to plugin ID
    nvigi::PluginID id = nvigi::asr::backend_to_plugin_id(backend);
    std::string name = "asr." + backend;

    if (CheckPluginCompat(id, name))
    {
        nvigi::IAutoSpeechRecognition* iasr{};
        nvigi::Result nvigiRes = nvigiGetInterfaceDynamic(id, &iasr, m_core->loadInterface());
        if (nvigiRes != nvigi::kResultOk)
            return false;

        // Query capabilities using modern wrapper
        nvigi::asr::ModelConfig query_config{
            .backend = backend,
            .guid = "",
            .model_path = m_shippedModelsPath,
            .num_threads = 4,
            .vram_budget_mb = m_asr.m_vramBudget
        };

        auto caps_result = query_capabilities(iasr, query_config);
        if (!caps_result)
        {
            auto unloadFn = m_core->unloadInterface();
            unloadFn(id, iasr);
            donut::log::error("Failed to query ASR capabilities: %s", caps_result.error().what().c_str());
            return false;
        }

        nvigi::ASRWhisperCapabilitiesAndRequirements* caps = *caps_result;
        nvigi::CommonCapabilitiesAndRequirements& models = *(caps->common);
        for (uint32_t i = 0; i < models.numSupportedModels; i++)
        {
            auto info = std::make_shared<PluginModelInfo>();
            info->m_backend = backend;
            info->m_modelName = models.supportedModelNames[i];
            info->m_pluginName = name;
            info->m_caption = name + " : " + models.supportedModelNames[i];
            info->m_guid = models.supportedModelGUIDs[i];
            info->m_modelRoot = m_shippedModelsPath;
            info->m_vram = models.modelMemoryBudgetMB[i];
            info->m_modelStatus = !available ? ModelStatus::UNAVAILABLE : (models.modelFlags[i] & nvigi::kModelFlagRequiresDownload)
                ? ModelStatus::AVAILABLE_MANUAL_DOWNLOAD : ModelStatus::AVAILABLE_LOCALLY;
            m_asr.m_pluginModelsMap[info->m_guid].push_back(info);
        }

        auto unloadFn = m_core->unloadInterface();
        unloadFn(id, iasr);
        return true;
    }

    return false;
}

bool NVIGIContext::AddTTSPlugin(const std::string& backend, bool available)
{
    // Convert backend string to plugin ID
    nvigi::PluginID id = nvigi::tts::backend_to_plugin_id(backend);
    std::string name = "tts." + backend;

    if (CheckPluginCompat(id, name))
    {
        nvigi::ITextToSpeech* itts{};
        nvigi::Result nvigiRes = nvigiGetInterfaceDynamic(id, &itts, m_core->loadInterface());
        if (nvigiRes != nvigi::kResultOk)
            return false;

        // Query capabilities using modern wrapper
        nvigi::tts::ModelConfig query_config{
            .backend = backend,
            .guid = "",
            .model_path = m_shippedModelsPath,
            .num_threads = 4,
            .vram_budget_mb = m_tts.m_vramBudget
        };

        auto caps_result = query_capabilities(itts, query_config);
        if (!caps_result)
        {
            auto unloadFn = m_core->unloadInterface();
            unloadFn(id, itts);
            donut::log::error("Failed to query TTS capabilities: %s", caps_result.error().what().c_str());
            return false;
        }

        nvigi::TTSChatterboxCapabilitiesAndRequirements* caps = *caps_result;
        nvigi::CommonCapabilitiesAndRequirements& models = *(caps->common);
        for (uint32_t i = 0; i < models.numSupportedModels; i++)
        {
            auto info = std::make_shared<PluginModelInfo>();
            info->m_backend = backend;
            info->m_modelName = models.supportedModelNames[i];
            info->m_pluginName = name;
            info->m_caption = name + " : " + models.supportedModelNames[i];
            info->m_guid = models.supportedModelGUIDs[i];
            info->m_modelRoot = m_shippedModelsPath;
            info->m_vram = models.modelMemoryBudgetMB[i];
            info->m_modelStatus = !available ? ModelStatus::UNAVAILABLE : (models.modelFlags[i] & nvigi::kModelFlagRequiresDownload)
                ? ModelStatus::AVAILABLE_MANUAL_DOWNLOAD : ModelStatus::AVAILABLE_LOCALLY;
            // Capture the model family (Turbo / Multilingual) so create + runtime params match.
            if (caps->modelTypes && i < caps->n_modelTypes)
                info->m_ttsModelType = caps->modelTypes[i];
            m_tts.m_pluginModelsMap[info->m_guid].push_back(info);
        }

        auto unloadFn = m_core->unloadInterface();
        unloadFn(id, itts);
        return true;
    }

    return false;
}

bool NVIGIContext::Initialize_preDeviceManager(nvrhi::GraphicsAPI api, int argc, const char* const* argv)
{
    m_api = api;

    // Hack for now, as we don't really want to check the sigs
#ifdef NVIGI_PRODUCTION
    bool checkSig = true;
#else
    bool checkSig = false;
#endif
    for (int i = 1; i < argc; i++)
    {
        if (!strcmp(argv[i], "-pathToModels"))
        {
            m_shippedModelsPath = argv[++i];
        }
        else if (!strcmp(argv[i], "-pathToSpeakerEmbeddings"))
        {
            m_speakerEmbeddingsPath = argv[++i];
        }
        else if (!strcmp(argv[i], "-systemPromptGPT")) {
            m_systemPromptGPT = argv[++i];
        }
        else if (!strcmp(argv[i], "-noSigCheck"))
        {
            checkSig = false;
        }
        else if (!strcmp(argv[i], "-logToFile"))
        {
            m_LogFilename = argv[++i];
        }
        else if (!strcmp(argv[i], "-noCiG") || !strcmp(argv[i], "-noCIG"))
        {
            m_useCiG = false;
        }
        else if (!_stricmp(argv[i], "-useCUDA") || !_stricmp(argv[i], "-cuda"))
        {
            m_useCUDAInference = true;
        }
        else if(!strcmp(argv[i], "-skipLoad") || !_stricmp(argv[i], "-noLoad"))
        {
            m_skipLaunchLoading = true;
		}
    }

    // Get executable path for SDK location
    wchar_t path[PATH_MAX] = { 0 };
    GetModuleFileNameW(nullptr, path, dim(path));
    auto basePath = std::filesystem::path(path).parent_path();
    static std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> convert;
    m_appUtf8path = convert.to_bytes(basePath);

    if (checkSig) {
        auto pathNVIGIDll = basePath / "nvigi.core.framework.dll";
        donut::log::info("Checking NVIGI core DLL signature");
        if (!nvigi::security::verifyEmbeddedSignature(pathNVIGIDll.wstring().c_str())) {
            donut::log::error("NVIGI core DLL is not signed - disable signature checking with -noSigCheck or use a signed NVIGI core DLL");
            return false;
        }
    }

    // Find models path if not specified
    if (m_shippedModelsPath.empty())
    {
        using convert_type = std::codecvt_utf8<wchar_t>;
        std::wstring_convert<convert_type, wchar_t> converter;

        std::wstring wpath = basePath;
        for (int i = 0; i < 6; i++)
        {
            wpath = wpath + L"\\..";
            if (std::filesystem::exists(wpath + L"\\data\\nvigi.models\\nvigi.plugin.gpt.ggml"))
            {
                m_shippedModelsPath = converter.to_bytes(wpath) + "\\data\\nvigi.models";
                break;
            }
            if (i == 5)
            {
                donut::log::error("Unable to find shipped models path.  Please specify it with -pathToModels <path>");
                return false;
			}
        }
    }

    try {
        // Determine log path
        std::string logPath;
        if (m_LogFilename.empty())
        {
            logPath = m_appUtf8path + "\\";
        }
        else
        {
            logPath = m_LogFilename;
        }

        m_core = std::make_unique<nvigi::Core>(nvigi::Core::Config{
            .sdkPath = m_appUtf8path,
            .logLevel = nvigi::LogLevel::eVerbose,
            .showConsole = true,
            .pathToLogsAndData = logPath
        });

        donut::log::info("NVIGI core initialized successfully");

    } catch (const std::exception& e) {
        donut::log::error("Failed to initialize NVIGI: %s", e.what());
        return false;
    }

    const auto& systemInfo = m_core->getSystemInfo();
    uint32_t nvdaArch = 0;
    for (size_t i = 0; i < systemInfo.getNumAdapters(); i++)
    {
        auto adapter = systemInfo.getAdapter(i);
        if (adapter.getVendor() == nvigi::VendorId::eNVDA && nvdaArch < adapter.getArchitecture())
        {
            nvdaArch = adapter.getArchitecture();
            m_adapter = static_cast<int>(i);
        }
    }

    if (m_adapter < 0)
    {
        donut::log::warning("No NVIDIA adapters found.  GPU plugins will not be available\n");
        if (systemInfo.getNumAdapters() > 0)
            m_adapter = 0;
    }

    m_runningOnARM64 = systemInfo.getFlags() & (nvigi::SystemFlags::eARM64Emu | nvigi::SystemFlags::eARM64Native);

    m_gpt.m_vramBudget = 8500;

    std::string renderAPI = "";
    if (m_api == nvrhi::GraphicsAPI::D3D12)
        renderAPI = "d3d12";
    else if (m_api == nvrhi::GraphicsAPI::VULKAN)
        renderAPI = "vulkan";
    else
    {
        donut::log::error("No supported renderer selected - must be D3D12 or Vulkan");
        return false;
    }

    if (m_useCUDAInference)
    {
        // Setup backend choices using simple strings
        m_gpt.m_choices = {
            .m_nvda = "cuda",   // NVIDIA CUDA
            .m_gpu = "",   // Generic GPU (will be updated based on API)
            .m_cloud = "cloud", // Cloud
            .m_cpu = ""         // CPU (not supported for GPT)
        };

        AddGPTPlugin("cuda", true);
        AddGPTPlugin(renderAPI, false);
    }
    else
    {
        // Setup backend choices using simple strings
        m_gpt.m_choices = {
            .m_nvda = "",
            .m_gpu = "",   // Generic GPU (will be updated based on API)
            .m_cloud = "cloud", // Cloud
            .m_cpu = ""         // CPU (not supported for GPT)
        };

        m_gpt.m_choices.m_gpu = m_gpt.m_choices.m_nvda = renderAPI;
        AddGPTPlugin(renderAPI, true);
        AddGPTPlugin("cuda", false);
    }
    AddGPTCloudPlugin();

    {
		// Select initial plugin m_gpt.m_info...  We have a preferred one, but if it is not available, we select the first one
        m_gpt.m_info = nullptr;
        const std::string preferredModelGUID = "{D5E8DEB3-28C2-4B9E-9412-B9A012B23584}"; // Llama 3
        for (auto& m : m_gpt.m_pluginModelsMap)
        {
            for (auto& info : m.second)
            {
                ModelStatus status = info->m_modelStatus;
                if (status == ModelStatus::AVAILABLE_LOCALLY)
                {
                    // Match by backend string instead of plugin ID
                    if ((m_gpt.m_choices.m_nvda == info->m_backend) ||
                        (m_gpt.m_info == nullptr && m_gpt.m_choices.m_gpu == info->m_backend))
                    {
                        m_gpt.m_info = info;
                        if (m_gpt.m_info->m_guid == preferredModelGUID)
                            break;
                    }
                }
            }
            if (m_gpt.m_info && m_gpt.m_info->m_guid == preferredModelGUID)
                break;
        }
        if (m_skipLaunchLoading)
            m_gpt.m_info = nullptr;
    }

    m_asr.m_vramBudget = 3000;

    if (m_useCUDAInference)
    {
        // Setup backend choices using simple strings
        m_asr.m_choices = {
            .m_nvda = "cuda",   // NVIDIA CUDA
            .m_gpu = "",        // Generic GPU (will be updated based on API)
            .m_cloud = "",      // Cloud (not supported for ASR)
            .m_cpu = "cpu"      // CPU fallback
        };

        AddASRPlugin("cuda", true);
        AddASRPlugin(renderAPI, false);
    }
    else
    {
        // Setup backend choices using simple strings
        m_asr.m_choices = {
            .m_nvda = "",
            .m_gpu = "",        // Generic GPU (will be updated based on API)
            .m_cloud = "",      // Cloud (not supported for ASR)
            .m_cpu = "cpu"      // CPU fallback
        };

        m_asr.m_choices.m_gpu = m_asr.m_choices.m_nvda = renderAPI;
        AddASRPlugin(renderAPI, true);
        AddASRPlugin("cuda", false);
    }
    AddASRPlugin("cpu", true);

    {
        // Select initial plugin m_asr.m_info...  Or we set it to null?
        m_asr.m_info = nullptr;
        for (auto& m : m_asr.m_pluginModelsMap)
        {
            for (auto& info : m.second)
            {
                ModelStatus status = info->m_modelStatus;
                if (status == ModelStatus::AVAILABLE_LOCALLY)
                {
                    // Match by backend string instead of plugin ID
                    if ((m_asr.m_choices.m_nvda == info->m_backend) ||
                        (m_asr.m_info == nullptr && !m_asr.m_choices.m_gpu.empty() && m_asr.m_choices.m_gpu == info->m_backend))
                        m_asr.m_info = info;
                }
            }
            if (m_asr.m_info)
                break;
        }
        if (!m_asr.m_info)
        {
            for (auto& m : m_asr.m_pluginModelsMap)
            {
                for (auto& info : m.second)
                {
                    ModelStatus status = info->m_modelStatus;
                    if (status == ModelStatus::AVAILABLE_LOCALLY)
                    {
                        // Match CPU backend string
                        if (!m_asr.m_choices.m_cpu.empty() && m_asr.m_choices.m_cpu == info->m_backend)
                            m_asr.m_info = info;
                    }
                }
                if (m_asr.m_info)
                    break;
            }
        }
        if (m_skipLaunchLoading)
            m_asr.m_info = nullptr;
    }

    m_tts.m_vramBudget = 8500;

    if (m_useCUDAInference)
    {
        // Setup backend choices using simple strings
        m_tts.m_choices = {
			.m_nvda = "cuda",    // CUDA (NVIDIA GPU)
            .m_gpu = "",        // Generic GPU (will be updated based on API)
            .m_cloud = "",      // Cloud (not supported for TTS)
            .m_cpu = ""         // CPU (not supported for TTS)
        };

        AddTTSPlugin("cuda", true);
        AddTTSPlugin(renderAPI, false);
    }
    else
    {
        // Setup backend choices using simple strings
        m_tts.m_choices = {
            .m_nvda = "",
            .m_gpu = "",        // Generic GPU (will be updated based on API)
            .m_cloud = "",      // Cloud (not supported for TTS)
            .m_cpu = ""         // CPU (not supported for TTS)
        };

        m_tts.m_choices.m_gpu = m_tts.m_choices.m_nvda = renderAPI;
        AddTTSPlugin(renderAPI, true);
        AddTTSPlugin("cuda", false);
    }

    {
        // Set the TTS to unselected initially, as not everyone will want to use it
        m_tts.m_info = nullptr;
        for (auto& m : m_tts.m_pluginModelsMap)
        {
            for (auto& info : m.second)
            {
                ModelStatus status = info->m_modelStatus;
                if (status == ModelStatus::AVAILABLE_LOCALLY)
                {
                    // Match by backend string instead of plugin ID
                    if ((m_tts.m_choices.m_nvda == info->m_backend) ||
                        (m_tts.m_info == nullptr && !m_tts.m_choices.m_gpu.empty() && m_tts.m_choices.m_gpu == info->m_backend))
                        m_tts.m_info = info;
                }
            }
            if (m_tts.m_info)
                break;
        }
        if (m_skipLaunchLoading)
            m_tts.m_info = nullptr;
    }

    messages.push_back({ Message::Type::Answer, "Type a query or record audio to interact!" });


    return true;
}

bool NVIGIContext::Initialize_preDeviceCreate(donut::app::DeviceManager* deviceManager, donut::app::DeviceCreationParameters& params)
{
    uint32_t index = 0;

    if (m_api == nvrhi::GraphicsAPI::D3D11 || m_api == nvrhi::GraphicsAPI::D3D12)
    {
        donut::app::InstanceParameters instParams{};
#ifdef _DEBUG
        if (m_runningOnARM64)
        {
            donut::log::info("Running on ARM64 - D3D Debug disabled\n");
            instParams.enableDebugRuntime = false;
        }
        else
        {
            instParams.enableDebugRuntime = true;
        }
#endif

        params.enableComputeQueue = true;
        params.enableCopyQueue = true;

        if (!deviceManager->CreateInstance(instParams))
            return false;

        std::vector<donut::app::AdapterInfo> outAdapters;
        if (!deviceManager->EnumerateAdapters(outAdapters))
            return false;

        for (auto& adapterDesc : outAdapters)
        {
            if (adapterDesc.vendorID == 4318)
            {
                params.adapterIndex = index;
                break;
            }
            index++;
        }
    }
    else if (m_api == nvrhi::GraphicsAPI::VULKAN)
    {
        nvrhi::RefCountPtr<IDXGIFactory4> factory;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf()))))
        {
            nvrhi::RefCountPtr<IDXGIAdapter> adapter;
            while (factory->EnumAdapters(index, adapter.GetAddressOf()) != DXGI_ERROR_NOT_FOUND)
            {
                DXGI_ADAPTER_DESC desc;
                if (SUCCEEDED(adapter->GetDesc(&desc)))
                {
                    if (desc.VendorId == 4318 /* NVDA */ || desc.VendorId == 4098 /* AMD */)
                    {
                        params.adapterIndex = index;
                        break;
                    }
                }
                adapter = nullptr;
                index++;
            }
        }
    }

    return true;
}

bool NVIGIContext::Initialize_postDevice()
{
    auto readFile = [](const char* fname)->std::vector<uint8_t>
        {
            fs::path p(fname);
            size_t file_size = fs::file_size(p);
            std::vector<uint8_t> ret_buffer(file_size);
            std::fstream file(fname, std::ios::binary | std::ios::in);
            file.read((char*)ret_buffer.data(), file_size);
            return ret_buffer;
        };

    // Setup CiG
    if (m_useCiG)
    {
        // Because of a current bug, we can't create and
        // destroy the CIG context many times in one app (yet). The CIG context is owned by
        // the HWI.cuda plugin, so we need to keep it alive between tests by 
        // getting it here.
        nvigi::IHWICuda* cig_raw = nullptr;
        nvigi::IHWICommon* hwi_raw = nullptr;
        
        nvigiGetInterfaceDynamic(nvigi::plugin::hwi::cuda::kId, &cig_raw, m_core->loadInterface());
        nvigiGetInterfaceDynamic(nvigi::plugin::hwi::common::kId, &hwi_raw, m_core->loadInterface());
        
        // Wrap in unique_ptr with custom deleters that unload the interfaces
        if (cig_raw) {
            m_cig = std::unique_ptr<nvigi::IHWICuda, std::function<void(nvigi::IHWICuda*)>>(
                cig_raw,
                [this](nvigi::IHWICuda* ptr) {
                    if (ptr && m_core) {
                        auto unloadFn = m_core->unloadInterface();
                        unloadFn(nvigi::plugin::hwi::cuda::kId, ptr);
                    }
                }
            );
        }
        
        if (hwi_raw) {
            m_hwiCommon = std::unique_ptr<nvigi::IHWICommon, std::function<void(nvigi::IHWICommon*)>>(
                hwi_raw,
                [this](nvigi::IHWICommon* ptr) {
                    if (ptr && m_core) {
                        auto unloadFn = m_core->unloadInterface();
                        unloadFn(nvigi::plugin::hwi::common::kId, ptr);
                    }
                }
            );
        }
    }
    else
    {
        donut::log::info("Not using a shared CUDA context - CiG disabled");
    }

    if (m_api == nvrhi::GraphicsAPI::D3D11 || m_api == nvrhi::GraphicsAPI::D3D12)
    {
        m_d3d12_config.device = m_Device->getNativeObject(nvrhi::ObjectTypes::D3D12_Device);
        m_d3d12_config.direct_queue = m_D3D12Queue;
        m_d3d12_config.compute_queue = m_D3D12QueueCompute;
        m_d3d12_config.transfer_queue = m_D3D12QueueCopy;
    }
    else if (m_api == nvrhi::GraphicsAPI::VULKAN)
    {
        m_vk_config.instance = m_Device->getNativeObject(nvrhi::ObjectTypes::VK_Instance);
        m_vk_config.device = m_Device->getNativeObject(nvrhi::ObjectTypes::VK_Device);
        m_vk_config.physical_device = m_Device->getNativeObject(nvrhi::ObjectTypes::VK_PhysicalDevice);
        m_vk_config.compute_queue = m_Device->getNativeQueue(nvrhi::ObjectTypes::VK_Queue, nvrhi::CommandQueue::Compute);
        m_vk_config.transfer_queue = m_Device->getNativeQueue(nvrhi::ObjectTypes::VK_Queue, nvrhi::CommandQueue::Copy);
    }

    size_t currentVRAM = 0;
    size_t budget = 0;
    m_hasVRAMBudget = GetVRAMStats(currentVRAM, budget) && budget / (1024 * 1024) > 0;
    if (m_hasVRAMBudget)
        m_maxVRAM = budget / (1024 * 1024);

    if (m_hwiCommon)
        m_hwiCommon->SetGpuInferenceSchedulingMode(m_schedulingMode);

    // Prime the audio system.
    m_recordingData = AudioRecorder::StartRecording();
    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(50));
    if (m_recordingData)
        AudioRecorder::StopRecording(m_recordingData);
    m_recordingData = nullptr;


    //! Load A2T script    
    auto loadASR = [this]()->HRESULT
        {
            nvtx3::scoped_range r{"loadASR"};
            PluginModelInfoPtr gptInfo = m_gpt.m_info;

            if (gptInfo)
            {
                // Build ModelConfig
                nvigi::gpt::ModelConfig model_config{
                    .backend = gptInfo->m_backend,
                    .guid = gptInfo->m_guid,
                    .model_path = gptInfo->m_modelRoot.empty() ? m_shippedModelsPath : gptInfo->m_modelRoot,
                    .context_size = 4096,
                    .num_threads = 1,
                    .vram_budget_mb = m_gpt.m_vramBudget,
                    .flash_attention = true,
                    .cache_type = "fp16"
                };

                nvigi::gpt::CloudConfig cloud_config{};
                if (gptInfo->m_backend == "cloud")
                {
                    const char* key = nullptr;
                    std::string apiKeyName = "";
                    if (!GetCloudModelAPIKey(gptInfo, key, apiKeyName))
                    {
                        std::string text = "CLOUD API key not found at " + apiKeyName + " cloud model will not be available";
                        donut::log::warning(text.c_str());
                    }

                    cloud_config.url = gptInfo->m_url;
                    cloud_config.token = key;
					cloud_config.verbose = true;
				}

                // Create GPT instance using modern wrapper
                auto result = nvigi::gpt::Instance::create(
                    model_config,
                    (gptInfo->m_backend != "cuda" || m_useCiG) ? m_d3d12_config : nvigi::d3d12::D3D12Config(),
                    m_vk_config,
                    cloud_config,
                    {}, // io_config (default file system)
                    m_core->loadInterface(),
                    m_core->unloadInterface(),
                    {} // plugin_path (empty = use default SDK location)
                );

                if (result) {
                    m_gptInstance = std::move(*result);
                    AttachGPTTelemetry(nvigi::gpt::backend_to_plugin_id(gptInfo->m_backend));
                    // Create chat interface with default settings using emplace
                    m_gptChat.emplace(m_gptInstance->create_chat({
                        .tokens_to_predict = 200,
                        .batch_size = 2048,
                        .temperature = 0.3f,
                        .top_p = 0.8f,
                        .interactive = true,
                        .reverse_prompt = "User: "
                    }));
                    ResetGPT();
                } else {
                    donut::log::error("Unable to create GPT instance/model: %s", result.error().what().c_str());
                    m_gpt.m_ready.store(false);
                }
            }
            else
            {
                m_gpt.m_ready.store(false);
            }
            m_gpt.m_loading.store(false);

            PluginModelInfoPtr asrInfo = m_asr.m_info;

            if (asrInfo)
            {
                m_asr.m_loading.store(true);
                // Build ModelConfig
                nvigi::asr::ModelConfig model_config{
                    .backend = asrInfo->m_backend,
                    .guid = asrInfo->m_guid,
                    .model_path = asrInfo->m_modelRoot.empty() ? m_shippedModelsPath : asrInfo->m_modelRoot,
                    .num_threads = 1,
                    .vram_budget_mb = m_asr.m_vramBudget,
                    .flash_attention = true,
                    .language = "en",
                    .translate = false,
                    .detect_language = false
                };

                // Let GGML own its Vulkan device/queues for ASR to avoid sharing renderer queues.
                nvigi::vulkan::VulkanConfig vk_config{};
                if (model_config.backend == "vulkan")
                {
                    vk_config.physical_device = m_vk_config.physical_device;
                }
                else
                {
                    vk_config = m_vk_config;
                }

                // Create ASR instance using modern wrapper
                auto result = nvigi::asr::Instance::create(
                    model_config,
                    (asrInfo->m_backend != "cuda" || m_useCiG) ? m_d3d12_config : nvigi::d3d12::D3D12Config(),
                    vk_config,
                    {}, // io_config (default file system)
                    m_core->loadInterface(),
                    m_core->unloadInterface(),
                    {} // plugin_path (empty = use default SDK location)
                );

                if (result) {
                    m_asrInstance = std::move(*result);
                    AttachASRTelemetry(nvigi::asr::backend_to_plugin_id(asrInfo->m_backend));
                    m_asr.m_ready.store(true);
                } else {
                    donut::log::error("Unable to create ASR instance/model: %s", result.error().what().c_str());
                    m_asr.m_ready.store(false);
                }
            }
            else
            {
                m_asr.m_ready.store(false);
            }
            m_asr.m_loading.store(false);

            PluginModelInfoPtr ttsInfo = m_tts.m_info;

            const nvigi::TTSChatterboxModelType ttsModelType =
                ttsInfo ? ttsInfo->m_ttsModelType : m_ttsInferenceCtx.m_currentModelType;
            const std::wstring speakerEmbeddingDir =
                GetSpeakerEmbeddingDir(m_shippedModelsPath, m_speakerEmbeddingsPath);
            std::vector<std::string> targetVoices = GetPossibleTargetVoices(speakerEmbeddingDir, ttsModelType);
            // The initial value, if non-empty, is the preferred voice when it is compatible.
            if (std::find(targetVoices.begin(), targetVoices.end(), m_ttsInferenceCtx.m_selectedTargetVoice) == targetVoices.end())
                m_ttsInferenceCtx.m_selectedTargetVoice = targetVoices.empty() ? "" : targetVoices.front();
            ApplyVoiceDefaultLanguage(speakerEmbeddingDir, ttsModelType,
                m_ttsInferenceCtx.m_selectedTargetVoice, m_ttsInferenceCtx.m_selectedLanguage);

            if (ttsInfo)
            {
                m_ttsInferenceCtx.m_currentModelType = ttsInfo->m_ttsModelType;
                m_tts.m_loading.store(true);
                // Build ModelConfig
                nvigi::tts::ModelConfig model_config{
                    .backend = ttsInfo->m_backend,
                    .guid = ttsInfo->m_guid,
                    .model_path = ttsInfo->m_modelRoot.empty() ? m_shippedModelsPath : ttsInfo->m_modelRoot,
                    .num_threads = 1,
                    .vram_budget_mb = m_tts.m_vramBudget,
                    .model_type = ttsInfo->m_ttsModelType
                };

                nvigi::vulkan::VulkanConfig vk_config{};
                if (model_config.backend != "vulkan")
                    vk_config = m_vk_config;

                // Create TTS instance using modern wrapper
                auto result = nvigi::tts::Instance::create(
                    model_config,
                    (ttsInfo->m_backend != "cuda" || m_useCiG) ? m_d3d12_config : nvigi::d3d12::D3D12Config(),
                    vk_config,
                    m_core->loadInterface(),
                    m_core->unloadInterface(),
                    {} // plugin_path (empty = use default SDK location)
                );

                if (result) {
                    m_ttsInstance = std::move(*result);
                    AttachTTSTelemetry(nvigi::tts::backend_to_plugin_id(ttsInfo->m_backend));
                    m_tts.m_ready.store(true);
                } else {
                    donut::log::error("Unable to create TTS instance/model: %s", result.error().what().c_str());
                    m_tts.m_ready.store(false);
                }
            }
            else
            {
                m_tts.m_ready.store(false);
            }
            m_tts.m_loading.store(false);

            return S_OK;
        };
    m_gpt.m_loading.store(true);
    m_asr.m_loading.store(true);
    m_tts.m_loading.store(true);

    m_loadingThread = std::make_unique<std::thread>(loadASR);

    return true;
}

void NVIGIContext::SetDevice_nvrhi(nvrhi::IDevice* device)
{
    m_Device = device;
    if (!m_videoMemory.Initialize(device))
        donut::log::warning("Video memory telemetry is unavailable for the rendering device");
    if (m_Device)
    {
        m_D3D12Queue = m_Device->getNativeQueue(nvrhi::ObjectTypes::D3D12_CommandQueue, nvrhi::CommandQueue::Graphics);
        m_D3D12QueueCompute = m_Device->getNativeQueue(nvrhi::ObjectTypes::D3D12_CommandQueue, nvrhi::CommandQueue::Compute);
        m_D3D12QueueCopy = m_Device->getNativeQueue(nvrhi::ObjectTypes::D3D12_CommandQueue, nvrhi::CommandQueue::Copy);
    }
}

void NVIGIContext::Shutdown()
{
    if (m_inferThread && m_inferThread->joinable())
        m_inferThread->join();
    m_inferThread.reset();

    if (m_loadingThread && m_loadingThread->joinable())
        m_loadingThread->join();
    m_loadingThread.reset();

    m_hwiCommon.reset();
    m_cig.reset();

    // Stop the TTS worker before destroying the instance it uses.
    StopTTSWorker();
	m_ttsInstance.reset();
	DetachTTSTelemetry();
	m_gptChat.reset();
	// Destroy the instance (joins the plugin's async worker) before detaching telemetry,
	// so no perf event can be mid-emit when we unregister. We hold the perf interface ref
	// until then, which keeps the plugin loaded across the instance destroy.
	m_gptInstance.reset();
	DetachGPTTelemetry();
	m_asrInstance.reset();
	DetachASRTelemetry();

    m_core.reset();
}

void NVIGIContext::ReloadGPTModel(PluginModelInfoPtr newGptInfo)
{
    if (m_loadingThread && m_loadingThread->joinable())
        m_loadingThread->join();
    m_loadingThread.reset();

    m_conversationInitialized = false;

    PluginModelInfoPtr prevGptInfo = m_gpt.m_info;

    m_gpt.m_info = newGptInfo;

    // A null model selection means the user explicitly requested that GPT be unloaded.
    // Preserve the current model only when an unavailable manual-download option is selected.
    if (newGptInfo && newGptInfo->m_modelStatus == ModelStatus::AVAILABLE_MANUAL_DOWNLOAD)
    {
        m_gpt.m_info = prevGptInfo;
        return;
    }

    m_gpt.m_ready.store(false);

    m_gptChat.reset();
    // Destroy the instance before detaching telemetry (see Destroy()): the async worker is
    // joined here, so no perf callback can be in flight when DetachGPTTelemetry unregisters.
    m_gptInstance.reset();
    DetachGPTTelemetry();

    if (!newGptInfo)
    {
        m_gpt.m_ready.store(false);
        return;
    }

    auto loadModel = [this, prevGptInfo, newGptInfo]()->void
        {
            nvtx3::scoped_range r{ "loadModel" };
            // Build ModelConfig
            nvigi::gpt::ModelConfig model_config{
                .backend = newGptInfo->m_backend,
                .guid = newGptInfo->m_guid,
                .model_path = newGptInfo->m_modelRoot.empty() ? m_shippedModelsPath : newGptInfo->m_modelRoot,
                .context_size = 4096,
                .num_threads = 1,
                .vram_budget_mb = m_gpt.m_vramBudget,
                .flash_attention = true,
                .cache_type = "fp16"
            };

            cerr_redirect ggmlLog;
            
            nvigi::gpt::CloudConfig cloud_config{};
            if (newGptInfo->m_backend == "cloud")
            {
                const char* key = nullptr;
                std::string apiKeyName = "";
                if (!GetCloudModelAPIKey(newGptInfo, key, apiKeyName))
                {
                    std::string text = "CLOUD API key not found at " + apiKeyName + " cloud model will not be available";
                    donut::log::warning(text.c_str());
                }

                cloud_config.url = newGptInfo->m_url;
                cloud_config.token = key;
                cloud_config.verbose = true;
            }

            // Create GPT instance using modern wrapper
            auto result = nvigi::gpt::Instance::create(
                model_config,
                (newGptInfo->m_backend != "cuda" || m_useCiG) ? m_d3d12_config : nvigi::d3d12::D3D12Config(),
                m_vk_config,
                cloud_config,
                {}, // io_config (default file system)
                m_core->loadInterface(),
                m_core->unloadInterface(),
                {} // plugin_path (empty = use default SDK location)
            );

            if (result) {
                m_gptInstance = std::move(*result);
                AttachGPTTelemetry(nvigi::gpt::backend_to_plugin_id(newGptInfo->m_backend));
                // Create chat interface with default settings using emplace
                m_gptChat.emplace(m_gptInstance->create_chat({
                    .tokens_to_predict = 200,
                    .batch_size = 2048,
                    .temperature = 0.3f,
                    .top_p = 0.8f,
                    .interactive = true,
                    .reverse_prompt = "User: "
                }));
                ResetGPT();
            } else {
                // Fallback to previous model
                donut::log::error("Unable to create GPT instance/model: %s. Reverting to previous model", result.error().what().c_str());
                m_gpt.m_info = prevGptInfo;
                
                if (prevGptInfo) {
                    // Try previous model
                    model_config.backend = prevGptInfo->m_backend;
                    model_config.guid = prevGptInfo->m_guid;
                    model_config.model_path = prevGptInfo->m_modelRoot.empty() ? m_shippedModelsPath : prevGptInfo->m_modelRoot;

                    nvigi::gpt::CloudConfig cloud_config{};
                    if (prevGptInfo->m_backend == "cloud")
                    {
                        const char* key = nullptr;
                        std::string apiKeyName = "";
                        if (!GetCloudModelAPIKey(prevGptInfo, key, apiKeyName))
                        {
                            std::string text = "CLOUD API key not found at " + apiKeyName + " cloud model will not be available";
                            donut::log::warning(text.c_str());
                        }

                        cloud_config.url = prevGptInfo->m_url;
                        cloud_config.token = key;
                        cloud_config.verbose = true;
                    }

                    auto fallback_result = nvigi::gpt::Instance::create(
                        model_config,
                        (prevGptInfo->m_backend != "cuda" || m_useCiG) ? m_d3d12_config : nvigi::d3d12::D3D12Config(),
                        m_vk_config,
                        cloud_config,
                        {},
                        m_core->loadInterface(),
                        m_core->unloadInterface(),
                        {} // plugin_path
                    );

                    if (fallback_result) {
                        m_gptInstance = std::move(*fallback_result);
                        AttachGPTTelemetry(nvigi::gpt::backend_to_plugin_id(prevGptInfo->m_backend));
                        m_gptChat.emplace(m_gptInstance->create_chat({
                            .tokens_to_predict = 200,
                            .batch_size = 2048,
                            .temperature = 0.3f,
                            .top_p = 0.8f,
                            .interactive = true,
                            .reverse_prompt = "User: "
                        }));
                        ResetGPT();
                    } else {
                        donut::log::error("Unable to create GPT instance/model and cannot revert to previous model");
                        m_gpt.m_ready.store(false);
                    }
                } else {
                    m_gpt.m_ready.store(false);
                }
            }
            m_gpt.m_loading.store(false);
        };
    m_gpt.m_loading.store(true);
    m_loadingThread = std::make_unique<std::thread>(loadModel);
}

void NVIGIContext::ReloadASRModel(PluginModelInfoPtr newAsrInfo)
{
    if (m_loadingThread && m_loadingThread->joinable())
    {
        m_loadingThread->join();
    }
    m_loadingThread.reset();
    m_asr.m_ready.store(false);

    m_asr.m_info = newAsrInfo;

    m_asrInstance.reset();
    DetachASRTelemetry();

    m_asrStream.reset();

    if (!newAsrInfo)
    {
        m_asr.m_ready.store(false);
        return;
    }

    auto loadModel = [this, newAsrInfo]()->void
        {
            nvtx3::scoped_range r{ "loadModel" };
            cerr_redirect ggmlLog;

            // Build ModelConfig
            nvigi::asr::ModelConfig model_config{
                .backend = newAsrInfo->m_backend,
                .guid = newAsrInfo->m_guid,
                .model_path = newAsrInfo->m_modelRoot.empty() ? m_shippedModelsPath : newAsrInfo->m_modelRoot,
                .num_threads = 1,
                .vram_budget_mb = m_asr.m_vramBudget,
                .flash_attention = true,
                .language = "en",
                .translate = false,
                .detect_language = false
            };

            // Let GGML own its Vulkan device/queues for ASR to avoid sharing renderer queues.
            nvigi::vulkan::VulkanConfig vk_config{};
            if (model_config.backend == "vulkan")
            {
                vk_config.physical_device = m_vk_config.physical_device;
            }
            else
            {
                vk_config = m_vk_config;
            }

            // Create ASR instance using modern wrapper
            auto result = nvigi::asr::Instance::create(
                model_config,
                (newAsrInfo->m_backend != "cuda" || m_useCiG) ? m_d3d12_config : nvigi::d3d12::D3D12Config(),
                vk_config,
                {},
                m_core->loadInterface(),
                m_core->unloadInterface(),
                {}
            );

            if (result) {
                m_asrInstance = std::move(*result);
                AttachASRTelemetry(nvigi::asr::backend_to_plugin_id(newAsrInfo->m_backend));
                m_asr.m_ready.store(true);
            } else {
                donut::log::error("Unable to create ASR instance/model: %s", result.error().what().c_str());
                m_asr.m_ready.store(false);
            }
            m_asr.m_loading.store(false);
        };
    m_asr.m_loading.store(true);
    m_loadingThread = std::make_unique<std::thread>(loadModel);
}

void NVIGIContext::ReloadTTSModel(PluginModelInfoPtr newTtsInfo)
{
    if (m_loadingThread && m_loadingThread->joinable())
    {
        m_loadingThread->join();
    }
    m_loadingThread.reset();
    m_tts.m_ready.store(false);

    m_tts.m_info = newTtsInfo;
    m_ttsInput = "";

    // Tear down the worker before destroying the instance it calls into.
    StopTTSWorker();
    m_ttsInstance.reset();
    DetachTTSTelemetry();

    if (!newTtsInfo)
    {
        m_tts.m_ready.store(false);
        return;
    }

    m_ttsInferenceCtx.m_currentModelType = newTtsInfo->m_ttsModelType;
    const std::wstring speakerEmbeddingDir =
        GetSpeakerEmbeddingDir(m_shippedModelsPath, m_speakerEmbeddingsPath);
    const std::vector<std::string> targetVoices =
        GetPossibleTargetVoices(speakerEmbeddingDir, m_ttsInferenceCtx.m_currentModelType);
    if (std::find(targetVoices.begin(), targetVoices.end(), m_ttsInferenceCtx.m_selectedTargetVoice) == targetVoices.end())
        m_ttsInferenceCtx.m_selectedTargetVoice = targetVoices.empty() ? "" : targetVoices.front();
    ApplyVoiceDefaultLanguage(speakerEmbeddingDir, m_ttsInferenceCtx.m_currentModelType,
        m_ttsInferenceCtx.m_selectedTargetVoice, m_ttsInferenceCtx.m_selectedLanguage);

    auto loadModel = [this, newTtsInfo]()->void
        {
            nvtx3::scoped_range r{ "loadModel" };
            // Build ModelConfig
            nvigi::tts::ModelConfig model_config{
                .backend = newTtsInfo->m_backend,
                .guid = newTtsInfo->m_guid,
                .model_path = newTtsInfo->m_modelRoot.empty() ? m_shippedModelsPath : newTtsInfo->m_modelRoot,
                .num_threads = 1,
                .vram_budget_mb = m_tts.m_vramBudget,
                .model_type = newTtsInfo->m_ttsModelType
            };

            nvigi::vulkan::VulkanConfig vk_config{};
            if (model_config.backend != "vulkan")
                vk_config = m_vk_config;

            // Create TTS instance using modern wrapper
            auto result = nvigi::tts::Instance::create(
                model_config,
                (newTtsInfo->m_backend != "cuda" || m_useCiG) ? m_d3d12_config : nvigi::d3d12::D3D12Config(),
                vk_config, // TODO send this down
                m_core->loadInterface(),
                m_core->unloadInterface(),
                {} // plugin_path
            );

            if (result) {
                m_ttsInstance = std::move(*result);
                AttachTTSTelemetry(nvigi::tts::backend_to_plugin_id(newTtsInfo->m_backend));
                m_tts.m_ready.store(true);
            } else {
                donut::log::error("Unable to create TTS instance/model: %s", result.error().what().c_str());
                m_tts.m_ready.store(false);
            }
            m_tts.m_loading.store(false);
        };
    m_tts.m_loading.store(true);
    m_loadingThread = std::make_unique<std::thread>(loadModel);
}

void NVIGIContext::LaunchASR()
{
    m_recording = true;

    m_a2t = "";
    m_gptInput = "";

    m_newInferenceSequence = true;

    if (!m_asr.m_ready)
    {
        donut::log::warning("Skipping Speech to Text as it is still loading or failed to load");
        return;
    }

    // Current approach: accumulation mode (backward compatible)
    m_recordingData = AudioRecorder::StartRecording();
    if (!m_recordingData) {
        donut::log::error("Failed to start recording!\n"
            "Please check your microphone settings in Windows.");
        return;
    }

    // Create a stream for audio processing
    if (!m_asrStream)
        m_asrStream.emplace(m_asrInstance->create_stream(
            nvigi::asr::RuntimeConfig{}
            .set_sampling(nvigi::asr::SamplingStrategy::Greedy)
            .set_temperature(0.0f)
            .set_best_of(2)
        ));

    m_asr.m_running.store(true);

    m_asrBytesProcessed = 0;

    m_asrPartialText = "";
}

// Starts the end-to-end clock. Called when the user hands the turn over - the ASR Stop click for a
// spoken turn, Enter for a typed one - so it measures system latency rather than how long they talked.
// Clears the previous turn's result so the HUD can never show a stale mix of two turns.
void NVIGIContext::BeginPipelineTiming()
{
    std::lock_guard<std::mutex> lk(m_pipeMtx);
    m_pipeStart = std::chrono::steady_clock::now();
    m_pipeLastMark = m_pipeStart;
    m_pipeRunning = true;
    m_pipeTtsStarted = false;
    for (auto& leg : m_pipeLegMs) leg = 0.0f;
    m_pipeTotalMs = 0.0f;
    m_pipeHasSample = false;
}

// Called on the TTS worker when the first sentence of the turn starts synthesising. TTS is the one
// stage that does not begin where the previous one ended, so it needs its own start mark.
void NVIGIContext::NotePipelineTTSStart()
{
    std::lock_guard<std::mutex> lk(m_pipeMtx);
    if (!m_pipeRunning || m_pipeTtsStarted) return;
    m_pipeTtsStart = std::chrono::steady_clock::now();
    m_pipeTtsStarted = true;
}

// Called as each stage finishes, recording that stage's own span. ASR and GPT run back to back, so
// each measures from the previous stage's finish. TTS measures from its own first sentence, which
// starts while GPT is still generating - hence the overlap the tooltips call out.
void NVIGIContext::NotePipelineStageDone(PipeStage stage)
{
    std::lock_guard<std::mutex> lk(m_pipeMtx);
    if (!m_pipeRunning) return;
    const auto now = std::chrono::steady_clock::now();

    if (stage == PipeStage::TTS)
    {
        // No sentence ever synthesised (TTS disabled, or nothing speakable) - leave the leg at 0.
        if (m_pipeTtsStarted)
            m_pipeLegMs[size_t(stage)] =
                std::chrono::duration<float, std::milli>(now - m_pipeTtsStart).count();
    }
    else
    {
        m_pipeLegMs[size_t(stage)] =
            std::chrono::duration<float, std::milli>(now - m_pipeLastMark).count();
        m_pipeLastMark = now;
    }

    m_pipeTotalMs = std::chrono::duration<float, std::milli>(now - m_pipeStart).count();
    m_pipeHasSample = true;
}

void NVIGIContext::StopASR()
{
    m_recording = false;

    BeginPipelineTiming();

    std::vector<uint8_t> audioData;
    if (m_recordingData)
        audioData = AudioRecorder::StopRecording(m_recordingData);

    if (audioData.size() > m_asrBytesProcessed)
    {
        const bool is_first = !m_asrAsyncOp;
        m_asrAsyncOp = m_asrStream->send_audio_async(
            audioData.data() + m_asrBytesProcessed,
            audioData.size() - m_asrBytesProcessed,
            is_first,
            false
        ).value();
        m_asrBytesProcessed = audioData.size();
    }

    uint8_t chunk_data[8] = {};
    m_asrAsyncOp = m_asrStream->send_audio_async(
        chunk_data,
        sizeof(chunk_data),
        false,
        true
    ).value();

    m_recordingData = nullptr;
}

void NVIGIContext::PollASR()
{
    nvtx3::scoped_range r{ "PollASR" };
    // 1. Poll audio input

    // Get new audio chunk if available
    std::vector<uint8_t> chunk_data;
	bool newChunk = false;
    if (m_recordingData)
    {
        // Thread-safe: Read current size and copy chunk data
        std::lock_guard<std::mutex> lock(m_recordingData->mutex);
        size_t current_size = m_recordingData->bytesWritten;

        // Audio format: 16000 Hz, 16-bit, mono = 32000 bytes/second
        const size_t chunk_size = size_t(0.2f * 32000); // 200ms

        // Check if we have new data
        if (current_size > m_asrBytesProcessed) {
            nvtx3::scoped_range r{ "PollASR received data" };
            size_t available = current_size - m_asrBytesProcessed;

            // Only process if we have at least chunk_size of new data
            if (available >= chunk_size) {
                // Copy the new chunk while holding the lock
                chunk_data.resize(chunk_size);
                memcpy(chunk_data.data(),
                    m_recordingData->audioBuffer.data() + m_asrBytesProcessed,
                    chunk_size);
                m_asrBytesProcessed += chunk_size;
                newChunk = true;
            }
        }
    }
    // Audio buffer lock released

	// 2. Pass any new new audio to  ASR stream

    // Send chunk of data to ASR Stream; send "last block" if we are stopping the recording
    if (newChunk) {
        nvtx3::scoped_range r{ "PollASR send audio" };
        bool is_first = !m_asrAsyncOp;

        // Send chunk to ASR (non-blocking, managed internally!)
        m_asrAsyncOp = m_asrStream->send_audio_async(
            chunk_data.data(),
            chunk_data.size(),
            is_first,
            false
        ).value();
    }

    // 3. Poll stream for results (manages operations internally!)
    if (m_asrAsyncOp) {
        if (auto result = m_asrAsyncOp->try_get_results())
        {
            nvtx3::scoped_range r{ "PollASR received result" };

            std::scoped_lock lock(m_mtx);
                               
            if (messages.size() == 0 || messages.back().type != Message::Type::Question)
                messages.push_back({ Message::Type::Question, "" });

            std::string redacted = std::regex_replace(result->text, std::regex("\\[BLANK\\_AUDIO\\]"), "");
            if (!result->text.empty()) {
                if (result->state == nvigi::asr::ExecutionState::DataPartial)
                {
                    // Partial
                    m_asrPartialText = redacted;
                }

                if (result->state != nvigi::asr::ExecutionState::DataPartial) {
                    // Non-partial
                    m_asrPartialText = "";
                    m_a2t.append(redacted);
                    m_gptInput.append(redacted);
                }
            }
            messages.back().text = m_gptInput + m_asrPartialText;
        }

        // Look for Done messages only after (or as) we end recording
        // // This ignores any spurious "Done" messages at the start of things before
        // real data has come in from recording
        if (!m_recording && m_asrAsyncOp->is_complete())
        {
            nvtx3::scoped_range r{ "PollASR received done" };

            // At end of stream
            // If GPT is not available, we give output of ASR directly to TTS.
            if (!m_gpt.m_ready && m_tts.m_ready)
            {
                AppendTTSText(m_a2t, true);
            }

            m_gptInputReady = true;
            m_asrAsyncOp->reset();
            m_asrAsyncOp.reset();
            m_asr.m_running.store(false);
            NotePipelineStageDone(PipeStage::ASR);
        }
    }
}

void NVIGIContext::ResetGPT()
{
    if (!m_gptChat) {
        donut::log::error("GPT Chat interface not initialized");
        return;
    }

    // Active GPT - skip
    if (m_gptAsyncOp)
        return;

    m_gpt.m_ready.store(false);
    m_conversationInitialized = false;
    m_gptAsyncOp = m_gptChat->send_message_polled(
        { .role = nvigi::gpt::Instance::Chat::Message::Role::System,
        .content = m_systemPromptGPT
        }
    ).value();
}

void NVIGIContext::LaunchGPT(std::string prompt)
{
    nvtx3::scoped_range r{"LaunchGPT"};
    if (!m_gptChat) {
        donut::log::error("GPT Chat interface not initialized");
        return;
    }

    m_newInferenceSequence = true;

    {
        std::scoped_lock lock(m_mtx);
        messages.push_back({ Message::Type::Answer, "" });
    }

    m_gpt.m_running.store(true);
    m_nvtxGptFirstTokenRangeId = nvtxRangeStartA("nvigi.3d: GPT time to first token");
    m_nvtxGptFirstTokenRangeActive = true;

    // Send user message with callback for streaming
    m_gptAsyncOp = m_gptChat->send_message_polled(
        { .role = nvigi::gpt::Instance::Chat::Message::Role::User,
        .content = prompt
        }
    ).value();
}

void NVIGIContext::PollGPT()
{    
    if (!m_gptChat) {
        return;
    }

    // Initialize conversation with system prompt if not already done
    if (m_gptAsyncOp)
    {
        if (!m_conversationInitialized)
        {
            // Poll for tokens (non-blocking - returns immediately!)
            if (auto result = m_gptAsyncOp->try_get_results()) {
                if (!result->tokens.empty())
                {                
                    nvtx3::scoped_range r{ "PollGPT received pre-init token" };
                }
                std::cout << result->tokens; // Show immediately!

                // Can inspect state for debugging or control flow
                if (result->state == nvigi::gpt::ExecutionState::Done) {
                    std::cout << "\n[System prompt inference complete]";
                }
                else if (result->state == nvigi::gpt::ExecutionState::Cancel) {
                    std::cout << "\n[System prompt inference cancelled]";
                    return;
                }
                else if (result->state == nvigi::gpt::ExecutionState::Invalid) {
                    std::cout << "\n[System prompt inference error]";
                    return;
                }
            }

            // Check if done
            if (m_gptAsyncOp->is_complete()) {
                m_gptChat->finalize_async_response(*m_gptAsyncOp);
                m_gptAsyncOp->reset(); // Optional here since we're breaking, but good practice if reusing variable
                m_gptAsyncOp.reset();
                m_conversationInitialized = true;
                m_gpt.m_ready.store(true);
            }
        }
        else
        {
            std::string str{};

            // Poll for tokens (non-blocking - returns immediately!)
            if (auto result = m_gptAsyncOp->try_get_results()) {
                nvtx3::scoped_range r{ "PollGPT received answer tokens" };
                // Can inspect state for debugging or control flow
                if (result->state == nvigi::gpt::ExecutionState::Done) {
                    std::cout << "\n[System prompt inference complete]";
                }
                else if (result->state == nvigi::gpt::ExecutionState::Cancel) {
                    std::cout << "\n[System prompt inference cancelled]";
                }
                else if (result->state == nvigi::gpt::ExecutionState::Invalid) {
                    std::cout << "\n[System prompt inference error]";
                    if (m_nvtxGptFirstTokenRangeActive) {
                        nvtxRangeEnd(m_nvtxGptFirstTokenRangeId);
                        m_nvtxGptFirstTokenRangeActive = false;
                    }
                    return;
                }
                str = result->tokens; // Show immediately!

                // End the NVTX first-token range on the first token (for Nsight timelines).
                // On-screen TTFT now comes from the GPT perf HUD (GPTPerformanceData::timeToFirstTokenMs).
                if (!str.empty() && m_nvtxGptFirstTokenRangeActive) {
                    nvtx3::scoped_range r{ "Received first token" };
                    nvtxRangeEnd(m_nvtxGptFirstTokenRangeId);
                    m_nvtxGptFirstTokenRangeActive = false;
                }

                // Clean up response text (remove common tags)
                if (str.find("<JSON>") == std::string::npos) {
                    // Remove the most common tags that may appear in the output
                    str = std::regex_replace(str, std::regex("</?THINK>", std::regex::icase), "");
                    str = std::regex_replace(str, std::regex("</?USER>", std::regex::icase), "");
                    str = std::regex_replace(str, std::regex("</?AGENT>", std::regex::icase), "");

                    // Append to messages
                    if (!messages.empty()) {
                        std::scoped_lock lock(m_mtx);
                        messages.back().text.append(str);
                    }
                }
            }

            // Send to TTS for audio output
            bool done = m_gptAsyncOp->is_complete();
            if (m_tts.m_ready && (!str.empty() || done)) {
                nvtx3::scoped_range r{ "Send to TTS" };
                AppendTTSText(str, done);
            }

            // Check if done
            if (done) {
                m_gptChat->finalize_async_response(*m_gptAsyncOp);
                m_gptAsyncOp->reset(); // Optional here since we're breaking, but good practice if reusing variable
                m_gptAsyncOp.reset();
                m_gpt.m_running.store(false);
                NotePipelineStageDone(PipeStage::GPT);
                if (m_nvtxGptFirstTokenRangeActive) {
                    nvtxRangeEnd(m_nvtxGptFirstTokenRangeId);
                    m_nvtxGptFirstTokenRangeActive = false;
                }
            }
        }
    }
}

void NVIGIContext::AppendTTSText(std::string text, bool done)
{
    m_ttsInput += text;

    if (m_ttsInput != "") {

        // We try to process chunks between 64 and 128 chracters maximum and avoid cutting sentences
        bool isLastCharacterPeriod = (m_ttsInput.back() == '\n' || m_ttsInput.back() == '.' ||
            m_ttsInput.back() == '!' || m_ttsInput.back() == '?' || m_ttsInput.back() == '"');

        if (isLastCharacterPeriod) {
            m_ttsInferenceCtx.posLastPeriod = m_ttsInput.size() - 1;
        }
        else if (m_ttsInput.back() == ' ') {
            m_ttsInferenceCtx.posLastSpace = m_ttsInput.size() - 1;
        }
        else if (m_ttsInput.back() == ',') {
            m_ttsInferenceCtx.posLastComma = m_ttsInput.size() - 1;
        }

        if ((isLastCharacterPeriod && (m_ttsInput.size() >= 64)) ||
            (m_ttsInput.size() > 128) || done) {

            std::string chunkToProcess;
            if (done || isLastCharacterPeriod ||
                (m_ttsInferenceCtx.posLastPeriod == 0
                    && m_ttsInferenceCtx.posLastSpace == 0
                    && m_ttsInferenceCtx.posLastComma == 0)) {
                chunkToProcess = m_ttsInput;
                m_ttsInput = "";
            }
            else if (m_ttsInferenceCtx.posLastPeriod != 0) {
                chunkToProcess = m_ttsInput.substr(0, m_ttsInferenceCtx.posLastPeriod + 1);
                m_ttsInput = m_ttsInput.substr(m_ttsInferenceCtx.posLastPeriod + 1);
            }
            else if (m_ttsInferenceCtx.posLastComma != 0) {
                chunkToProcess = m_ttsInput.substr(0, m_ttsInferenceCtx.posLastComma + 1);
                m_ttsInput = m_ttsInput.substr(m_ttsInferenceCtx.posLastComma + 1);
            }
            else if (m_ttsInferenceCtx.posLastSpace != 0) {
                chunkToProcess = m_ttsInput.substr(0, m_ttsInferenceCtx.posLastSpace + 1);
                m_ttsInput = m_ttsInput.substr(m_ttsInferenceCtx.posLastSpace + 1);

            }

            m_ttsInferenceCtx.posLastPeriod = 0;
            m_ttsInferenceCtx.posLastSpace = 0;
            m_ttsInferenceCtx.posLastComma = 0;

            // Synchronous TTS inference. We wait for TTS to finish before resuming GPT
            if (m_tts.m_ready)
                LaunchTTS(chunkToProcess, done);
        }
    }
    else if (m_tts.m_ready && done)
    {
        LaunchTTS("", true);
    }
}

// True if the text has at least one character worth synthesizing. The Chatterbox
// engine rejects empty / punctuation-only / whitespace-only input ("No speakable
// content"), which otherwise surfaces as a spurious "speech generation failed"
// error. GPT occasionally emits such chunks, so callers skip them.
static bool ttsHasSpeakableContent(const std::string& s)
{
    for (unsigned char c : s)
    {
        if (c >= 128) return true;                  // non-ASCII (e.g. accented letters)
        if (c >= '0' && c <= '9') return true;
        if (c >= 'A' && c <= 'Z') return true;
        if (c >= 'a' && c <= 'z') return true;
    }
    return false;
}

void NVIGIContext::LaunchTTS(std::string prompt, bool final)
{
    nvtx3::scoped_range r{ "LaunchTTS" };

    if (m_newInferenceSequence)
    {
        m_ttsFirstAudioTimer.Start();
        m_nvtxTtsFirstAudioRangeId = nvtxRangeStartA("nvigi.3d: TTS time to first audio");
        m_nvtxTtsFirstAudioRangeActive = true;
        m_newInferenceSequence = false;
    }

    // Drop only *malformed* UTF-8 byte sequences while preserving valid multi-byte
    // characters (accented Latin letters, CJK, etc.). The previous implementation
    // discarded every byte >= 0x80, which silently deleted accents for languages
    // like French ("cafe\u0301" -> "caf") and broke Multilingual output entirely.
    auto sanitizeUTF8 = [](const std::string& input)->std::string
        {
            std::string output;
            output.reserve(input.size());
            const size_t n = input.size();
            for (size_t i = 0; i < n; )
            {
                unsigned char c = static_cast<unsigned char>(input[i]);
                size_t len;
                if (c < 0x80)                len = 1; // ASCII (0xxxxxxx)
                else if ((c & 0xE0) == 0xC0) len = 2; // 110xxxxx
                else if ((c & 0xF0) == 0xE0) len = 3; // 1110xxxx
                else if ((c & 0xF8) == 0xF0) len = 4; // 11110xxx
                else { ++i; continue; }               // invalid lead byte -> drop

                if (i + len > n) { ++i; continue; }   // truncated sequence -> drop lead

                bool valid = true;
                for (size_t k = 1; k < len; ++k)
                {
                    if ((static_cast<unsigned char>(input[i + k]) & 0xC0) != 0x80) { valid = false; break; }
                }
                if (!valid) { ++i; continue; }        // bad continuation byte -> drop lead

                output.append(input, i, len);
                i += len;
            }
            return output;
        };

    auto preprocessPrompt = [](std::string prompt)->std::string
        {
            // GPT answers can produce a lot of asterisks, and TTS will read them as a word.
            // We need to remove them except when they're between numbers (e.g., keep "3*5" but remove standalone *)

            // Step 1: Temporarily replace number*number patterns with a placeholder
            std::string result = std::regex_replace(prompt, std::regex(R"((\d)\*(\d))"), "$1MULT$2");

            // Step 2: Remove all remaining asterisks
            result = std::regex_replace(result, std::regex(R"(\*)"), "");

            // Step 3: Restore the multiplication patterns
            result = std::regex_replace(result, std::regex(R"(MULT)"), "*");

            return result;
        };

    std::string promptSanitized = sanitizeUTF8(preprocessPrompt(prompt));

    // Drop non-final chunks with no speakable content (empty / punctuation / whitespace
    // only). Feeding these to generate() makes the engine error out. The final sentinel
    // is always let through so the worker can flush and clear m_running.
    if (!final && !ttsHasSpeakableContent(promptSanitized))
        return;

    // Hand the chunk to the dedicated TTS worker. We intentionally use the synchronous
    // generate() path (driven on a background thread) rather than per-chunk generate_async:
    // chatterbox tears its async streaming job down on every END_PROMPT, and a new
    // generate_async issued while that teardown is in flight can orphan the queued text
    // (symptoms: a response not spoken, or its tail spoken with the next prompt).
    StartTTSWorker();
    {
        std::scoped_lock lock(m_ttsQueueMtx);
        m_ttsTexts.push(std::tuple<std::string, bool>(promptSanitized, final));
    }
    m_ttsQueueCv.notify_one();

    m_tts.m_running.store(true);
}

void NVIGIContext::StartTTSWorker()
{
    if (m_ttsWorker)
        return;
    m_ttsWorkerStop.store(false);
    m_ttsWorker = std::make_unique<std::thread>([this]() { TTSWorkerLoop(); });
}

void NVIGIContext::StopTTSWorker()
{
    if (!m_ttsWorker)
        return;
    m_ttsWorkerStop.store(true);
    m_ttsQueueCv.notify_all();
    if (m_ttsWorker->joinable())
        m_ttsWorker->join();
    m_ttsWorker.reset();

    // Drain any pending input/queued chunks so a reload starts clean.
    {
        std::scoped_lock lock(m_ttsQueueMtx);
        std::queue<std::tuple<std::string, bool>> empty;
        std::swap(m_ttsTexts, empty);
    }
    m_ttsInput.clear();
    m_tts.m_running.store(false);
}

void NVIGIContext::TTSWorkerLoop()
{
    static std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> convert;

    while (true)
    {
        std::tuple<std::string, bool> item;
        {
            std::unique_lock<std::mutex> lk(m_ttsQueueMtx);
            m_ttsQueueCv.wait(lk, [this]() { return m_ttsWorkerStop.load() || !m_ttsTexts.empty(); });
            if (m_ttsTexts.empty())
                return;  // stop requested with nothing left to speak
            item = std::move(m_ttsTexts.front());
            m_ttsTexts.pop();
        }

        const std::string text = std::get<0>(item);
        const bool final = std::get<1>(item);

        if (ttsHasSpeakableContent(text) && m_ttsInstance && m_tts.m_ready.load())
        {
            NotePipelineTTSStart();

            nvigi::tts::RuntimeConfig config;
            config.model_type = m_ttsInferenceCtx.m_currentModelType;
            const bool isMultilingual =
                config.model_type == nvigi::TTSChatterboxModelType::eMultilingual;
            const std::string language =
                isMultilingual && FindTTSLanguage(m_ttsInferenceCtx.m_selectedLanguage)
                ? m_ttsInferenceCtx.m_selectedLanguage : "en";
            config.set_language(language);

            std::string speakerJsonPath = convert.to_bytes(GetSpeakerEmbeddingDir(m_shippedModelsPath, m_speakerEmbeddingsPath))
                + "/" + m_ttsInferenceCtx.m_selectedTargetVoice + ".json";

            // Stream audio chunks out as they are produced by the synchronous generate().
            // The callback runs on this worker thread; playback happens on short-lived
            // threads serialized by mtxPlayAudio so playback order is preserved and
            // overlaps with synthesis of subsequent chunks.
            auto cb = [this](const int16_t* samples, size_t numSamples,
                             nvigi::tts::ExecutionState state) -> nvigi::tts::ExecutionState
            {
                if (samples && numSamples > 0)
                {
                    if (m_nvtxTtsFirstAudioRangeActive)
                    {
                        m_ttsFirstAudioTimer.Stop();
                        nvtxRangeEnd(m_nvtxTtsFirstAudioRangeId);
                        m_nvtxTtsFirstAudioRangeActive = false;
                    }

                    auto chunkAudio = std::make_shared<std::vector<int16_t>>(samples, samples + numSamples);
                    m_ttsOutputAudio.insert(m_ttsOutputAudio.end(), chunkAudio->begin(), chunkAudio->end());

                    auto playAudio = [](std::shared_ptr<std::vector<int16_t>> audio, std::mutex& mtxPlayAudio) -> void
                    {
                        constexpr int bytesPerSample = 16;
                        constexpr int sampling_rate = 24000;   // Chatterbox outputs 24 kHz
                        std::scoped_lock playLock(mtxPlayAudio);
                        nvigi::utils::Player player(bytesPerSample, sampling_rate);
                        nvigi::utils::Buffer buffer(player, audio->data(), (DWORD)(audio->size() * sizeof(int16_t)));
                        buffer.Play();
                        buffer.Wait();
                    };

                    m_ttsInferenceCtx.playAudioThreads.push(
                        std::make_unique<std::thread>(playAudio, chunkAudio, std::ref(m_ttsInferenceCtx.mtxPlayAudio)));
                }

                return m_ttsWorkerStop.load() ? nvigi::tts::ExecutionState::Cancel : state;
            };

            auto result = m_ttsInstance->generate(text, speakerJsonPath, config, cb);
            if (!result)
                donut::log::error("TTS generation failed: %s", result.error().what().c_str());
        }

        if (final)
        {
            NotePipelineStageDone(PipeStage::TTS);
            m_tts.m_running.store(false);
        }
    }
}

void NVIGIContext::PollTTS()
{
    // TTS generation and audio playback are driven entirely by the dedicated TTS worker
    // thread (see TTSWorkerLoop). Nothing to poll on the render thread; this is kept as a
    // no-op so the per-frame call site (alongside PollASR/PollGPT) stays unchanged.
}

void NVIGIContext::FlushInferenceThread()
{
    if (m_inferThread && m_inferThread->joinable())
    {
        m_inferThread->join();
    }
    m_inferThread.reset();
}

void NVIGIContext::FlushLoadingThread()
{
    if (m_loadingThread && m_loadingThread->joinable())
    {
        m_loadingThread->join();
    }
    m_loadingThread.reset();
}

bool NVIGIContext::ModelsComboBox(const std::string& label, bool automatic, StageInfo& stage, PluginModelInfoPtr& value)
{
    const std::map<std::string, std::vector<PluginModelInfoPtr>>& models = stage.m_pluginModelsMap;
    PluginModelInfoPtr info = value;
    bool changed = false;
    if (automatic)
    {
        int newVram = (int)stage.m_vramBudget;

        const std::string uniqueLabel = "MB ##" + label;
        ImGui::Text("VRAM Budget");
        if (ImGui::InputInt(uniqueLabel.c_str(), &newVram, 100, 500, ImGuiInputTextFlags_EnterReturnsTrue))
        {
            if (newVram < 0)
                newVram = 0;
            if (m_hasVRAMBudget && newVram > (int)m_maxVRAM)
                newVram = (int)m_maxVRAM;
            stage.m_vramBudget = newVram;
        }

        ImGui::Text("Model Name");
        PluginModelInfoPtr newInfo = nullptr;
        if (ImGui::BeginCombo(label.c_str(), (value == nullptr) ? "No Selection" : value->m_modelName.c_str()))
        {
            if (ImGui::Selectable("No Selection", (value == nullptr)))
            {
                info = nullptr;
            }

            for (auto m : stage.m_pluginModelsMap)
            {
                PluginModelInfoPtr newInfo = nullptr;
                if (SelectAutoPlugin(stage, m.second, newInfo))
                {
                    bool is_selected_guid = info && newInfo && newInfo->m_guid == info->m_guid;
                    if (ImGui::Selectable(newInfo->m_modelName.c_str(), is_selected_guid) || is_selected_guid)
                    {
                        info = newInfo;
                    }
                }
            }
            ImGui::EndCombo();
        }
        else if (info)
        {
            // This will be hit when we move from manual to auto or adjust the vram values.
            for (auto m : stage.m_pluginModelsMap)
            {
                PluginModelInfoPtr newInfo = nullptr;
                if (SelectAutoPlugin(stage, m.second, newInfo))
                {
                    if (newInfo && newInfo->m_guid == info->m_guid)
                    {
                        info = newInfo;
                        break;
                    }
                }
            }
        }

        changed = (value != info);
    }
    else
    {
        ImGui::Text("Model Name (with Backend)");
        if (ImGui::BeginCombo(label.c_str(), (info == nullptr) ? "No Selection" : info->m_caption.c_str()))
        {
            if (ImGui::Selectable("No Selection", (info == nullptr)))
            {
                info = nullptr;
                changed = true;
            }

            // Available models
            for (auto m : models)
            {
                for (auto it : m.second)
                {
                    PluginModelInfoPtr newInfo = it;
                    bool is_selected = newInfo == info;
                    const char* key = nullptr;
                    if (newInfo)
                    {
                        std::string apiKeyName = "";
                        bool cloudNotAvailable = (newInfo->m_modelStatus == ModelStatus::AVAILABLE_CLOUD) && !GetCloudModelAPIKey(newInfo, key, apiKeyName);
                        if (cloudNotAvailable)
                        {
                            // skip
                        }
                        else if (newInfo->m_modelStatus == ModelStatus::AVAILABLE_LOCALLY || newInfo->m_modelStatus == ModelStatus::AVAILABLE_CLOUD)
                        {
                            if (ImGui::Selectable(newInfo->m_caption.c_str(), is_selected))
                            {
                                changed = !is_selected;
                                info = newInfo;
                            }
                        }
                        if (is_selected) ImGui::SetItemDefaultFocus();
                    }
                }
            }
            // Unavailable models
            for (auto m : models)
            {
                for (auto it : m.second)
                {
                    PluginModelInfoPtr newInfo = it;
                    bool is_selected = newInfo == info;
                    const char* key = nullptr;
                    if (newInfo)
                    {
                        std::string apiKeyName = "";
                        bool cloudNotAvailable = (newInfo->m_modelStatus == ModelStatus::AVAILABLE_CLOUD) && !GetCloudModelAPIKey(newInfo, key, apiKeyName);
                        if (cloudNotAvailable)
                        {
                            ImGui::TextDisabled((newInfo->m_pluginName + ": No " + apiKeyName + " API KEY " + newInfo->m_modelName).c_str());
                        }
                        else if (newInfo->m_modelStatus == ModelStatus::AVAILABLE_MANUAL_DOWNLOAD)
                        {
                            ImGui::TextDisabled((newInfo->m_caption + ": MANUAL DOWNLOAD").c_str());
                        }
                        else if (newInfo->m_modelStatus == ModelStatus::UNAVAILABLE)
                        {
                            ImGui::TextDisabled((newInfo->m_caption + ": RUN APP WITH DIFFERENT INFER OPTION").c_str());
                        }
                    }
                }
            }
            ImGui::EndCombo();
        }
    }

    value = info; // shared_ptr assignment

    return changed;
}

bool NVIGIContext::SelectAutoPlugin(const StageInfo& stage, const std::vector<PluginModelInfoPtr>& options, PluginModelInfoPtr& model)
{
    // Helper to find option by backend string
    auto findOption = [&options](const std::string& backend) -> PluginModelInfoPtr {
        if (backend.empty())
            return nullptr;
        for (auto info : options)
            if (info->m_backend == backend)
                return info;
        return nullptr;
    };

    // First, can we use the NV-specific plugin?
    if (auto info = findOption(stage.m_choices.m_nvda))
    {
        // Only use if we have enough VRAM budgetted
        if (info->m_modelStatus == ModelStatus::AVAILABLE_LOCALLY && stage.m_vramBudget >= info->m_vram)
        {
            model = info;
            return true;
        }
    }

    // Can we use a generic GPU plugin?
    if (auto info = findOption(stage.m_choices.m_gpu))
    {
        // Only use if we have enough VRAM budgetted
        if (info->m_modelStatus == ModelStatus::AVAILABLE_LOCALLY && stage.m_vramBudget >= info->m_vram)
        {
            model = info;
            return true;
        }
    }

    // Is cloud an option?
    if (auto info = findOption(stage.m_choices.m_cloud))
    {
        const char* key = nullptr;
        std::string apiKeyName = "";
        if (GetCloudModelAPIKey(info, key, apiKeyName))
        {
            model = info;
            return true;
        }
    }

    // What about CPU?
    if (auto info = findOption(stage.m_choices.m_cpu))
    {
        if (info->m_modelStatus == ModelStatus::AVAILABLE_LOCALLY)
        {
            model = info;
            return true;
        }
    }

    // No viable options...
    return false;
}

bool NVIGIContext::BuildOptionsUI()
{
    bool isOpen = false;

    if (ImGui::Button("Options..."))
    {
        ImGui::OpenPopup("OptionsPopup");
    }
    if (ImGui::BeginPopup("OptionsPopup"))
    {
        ImGui::BeginChild("PopupContent", ImVec2(350, 250), false);
        isOpen = true;
        if (ImGui::BeginTabBar("Settings..."))
        {
            if (ImGui::BeginTabItem("App"))
            {
                const static std::map<std::string, uint32_t> schedulingModes = {
                    { "Prioritize Graphics", (uint32_t)nvigi::SchedulingMode::kPrioritizeGraphics },
                    { "Prioritize Inference", (uint32_t)nvigi::SchedulingMode::kPrioritizeCompute },
                    { "Balanced", (uint32_t)nvigi::SchedulingMode::kBalance}
                };
                std::string value = "Not Selected";
                for (auto& iter : schedulingModes)
                    if (iter.second == m_schedulingMode)
                    {
                        value = iter.first;
                        break;
                    }

                ImGui::Text("GPU Scheduling Priority");
                if (ImGui::BeginCombo("Mode", value.c_str()))
                {
                    for (auto m : schedulingModes)
                    {
                        bool is_selected = m_schedulingMode == m.second;
                        if (ImGui::Selectable(m.first.c_str(), &is_selected) || is_selected)
                        {
                            m_schedulingMode = m.second;
                        }
                    }
                    ImGui::EndCombo();
                }
                ImGui::Checkbox("Frame Rate Limiter", &m_framerateLimiting);
                if (m_framerateLimiting)
                {
                    ImGui::Separator();
                    const int maxFPS = 300;
                    if (ImGui::InputInt("Target FPS", &m_targetFramerate, 1, maxFPS, ImGuiInputTextFlags_EnterReturnsTrue))
                    {
                        if (m_targetFramerate < 1)
                            m_targetFramerate = 1;
                        if (m_targetFramerate > maxFPS)
                            m_targetFramerate = maxFPS;
                    }
                }
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("ASR"))
            {
                ImGui::BeginDisabled(m_recording || m_asr.m_running);
                ImGui::PushStyleColor(ImGuiCol_Text, TITLE_COL);
                ImGui::Text("Automatic Speech Recognition");
                ImGui::PopStyleColor();

                ImGui::Checkbox("Automatic Backend Selection", &m_asr.m_automaticBackendSelection);
                {
                    PluginModelInfoPtr newInfo = m_asr.m_info;
                    if (ModelsComboBox("##ASR", m_asr.m_automaticBackendSelection, m_asr, newInfo))
                        ReloadASRModel(newInfo);
                    ImGui::EndDisabled();
                }
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("GPT"))
            {
                ImGui::BeginDisabled(m_gpt.m_running);
                ImGui::PushStyleColor(ImGuiCol_Text, TITLE_COL);
                ImGui::Text("GPT");
                ImGui::PopStyleColor();

                ImGui::Checkbox("Automatic Backend Selection", &m_gpt.m_automaticBackendSelection);
                {
                    PluginModelInfoPtr newInfo = m_gpt.m_info;
                    if (ModelsComboBox("##GPT", m_gpt.m_automaticBackendSelection, m_gpt, newInfo))
                        ReloadGPTModel(newInfo);
                    ImGui::EndDisabled();
                }
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("TTS"))
            {
                ImGui::BeginDisabled(m_tts.m_running);
                ImGui::PushStyleColor(ImGuiCol_Text, TITLE_COL);
                ImGui::Text("TTS");
                ImGui::PopStyleColor();

                ImGui::Checkbox("Automatic Backend Selection", &m_tts.m_automaticBackendSelection);
                {
                    PluginModelInfoPtr newInfo = m_tts.m_info;
                    if (ModelsComboBox("##TTS", m_tts.m_automaticBackendSelection, m_tts, newInfo))
                        ReloadTTSModel(newInfo);

                    // Add comboBox for target voice files (filtered by JSON model_type).
                    const std::wstring speakerEmbeddingDir =
                        GetSpeakerEmbeddingDir(m_shippedModelsPath, m_speakerEmbeddingsPath);
                    const std::vector<std::string> targetVoices =
                        GetPossibleTargetVoices(speakerEmbeddingDir, m_ttsInferenceCtx.m_currentModelType);
                    const std::string previousVoice = m_ttsInferenceCtx.m_selectedTargetVoice;
                    if (std::find(targetVoices.begin(), targetVoices.end(), previousVoice) == targetVoices.end())
                        m_ttsInferenceCtx.m_selectedTargetVoice =
                            targetVoices.empty() ? "" : targetVoices.front();
                    if (previousVoice != m_ttsInferenceCtx.m_selectedTargetVoice)
                        ApplyVoiceDefaultLanguage(speakerEmbeddingDir, m_ttsInferenceCtx.m_currentModelType,
                            m_ttsInferenceCtx.m_selectedTargetVoice, m_ttsInferenceCtx.m_selectedLanguage);

                    ImGui::Text("Voice Name");
                    if (ImGui::BeginCombo("##TargetVoices", m_ttsInferenceCtx.m_selectedTargetVoice.empty()
                        ? "Select a target voice" : m_ttsInferenceCtx.m_selectedTargetVoice.c_str()))
                    {
                        for (const auto& file : targetVoices)
                        {
                            const bool isSelected = m_ttsInferenceCtx.m_selectedTargetVoice == file;
                            if (ImGui::Selectable(file.c_str(), isSelected))
                            {
                                m_ttsInferenceCtx.m_selectedTargetVoice = file;
                                ApplyVoiceDefaultLanguage(speakerEmbeddingDir, m_ttsInferenceCtx.m_currentModelType,
                                    file, m_ttsInferenceCtx.m_selectedLanguage);
                            }
                            if (isSelected)
                                ImGui::SetItemDefaultFocus();
                        }
                        ImGui::EndCombo();
                    }

                    const bool isMultilingual =
                        m_ttsInferenceCtx.m_currentModelType == nvigi::TTSChatterboxModelType::eMultilingual;
                    if (!isMultilingual)
                        m_ttsInferenceCtx.m_selectedLanguage = "en";
                    const TTSLanguageOption* selectedLanguage =
                        FindTTSLanguage(m_ttsInferenceCtx.m_selectedLanguage);
                    const std::string languagePreview = selectedLanguage
                        ? std::string(selectedLanguage->displayName) + " (" + selectedLanguage->code + ")"
                        : "Select a language";

                    ImGui::Text("Language");
                    ImGui::BeginDisabled(!isMultilingual);
                    if (ImGui::BeginCombo("##TTSLanguage", languagePreview.c_str()))
                    {
                        for (const auto& language : kTTSLanguages)
                        {
                            const bool isSelected = m_ttsInferenceCtx.m_selectedLanguage == language.code;
                            const std::string label =
                                std::string(language.displayName) + " (" + language.code + ")";
                            if (ImGui::Selectable(label.c_str(), isSelected))
                                m_ttsInferenceCtx.m_selectedLanguage = language.code;
                            if (isSelected)
                                ImGui::SetItemDefaultFocus();
                        }
                        ImGui::EndCombo();
                    }
                    ImGui::EndDisabled();
                    if (!isMultilingual)
                        ImGui::TextDisabled("Chatterbox Turbo supports English only.");
                    ImGui::EndDisabled();
                }
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
		ImGui::EndChild();
        ImGui::EndPopup();
    }
    return isOpen;
}

void NVIGIContext::BuildModelsStatusUI()
{
    ImGui::Separator();
    ImGui::Text(m_useCUDAInference ? "Using CUDA-based inference" : "Using 3D API-based inference");

    if (m_asr.m_ready)
    {
        std::string asr = "ASR: " + m_asr.m_info->m_caption;
        ImGui::Text(asr.c_str());
    }
    else
    {
        if (m_asr.m_info != nullptr)
            ImGui::Text("ASR: Loading model please wait...");
        else
            ImGui::Text("ASR: No model selected ...");
    }

    if (m_gpt.m_ready)
    {
        std::string gpt = "GPT: " + m_gpt.m_info->m_caption;
        ImGui::Text(gpt.c_str());
    }
    else
    {
        if (m_gpt.m_info != nullptr)
            ImGui::Text("GPT: Loading model please wait...");
        else
            ImGui::Text("GPT: No model selected ...");
    }

    if (m_tts.m_ready)
    {
        std::string tts = "TTS: " + m_tts.m_info->m_caption;
        ImGui::Text(tts.c_str());

        std::string tts_voice = "TTS Voice: " + m_ttsInferenceCtx.m_selectedTargetVoice;
        ImGui::Text(tts_voice.c_str());
        const TTSLanguageOption* language = FindTTSLanguage(m_ttsInferenceCtx.m_selectedLanguage);
        ImGui::Text("TTS Language: %s (%s)",
            language ? language->displayName : "Unknown",
            m_ttsInferenceCtx.m_selectedLanguage.c_str());
    }
    else
    {
        if (m_tts.m_info != nullptr)
            ImGui::Text("TTS: Loading model please wait...");
        else
            ImGui::Text("TTS: No model selected ...");
    }
}

void NVIGIContext::BuildChatUI()
{
    if (m_asr.m_ready || m_gpt.m_ready || m_tts.m_ready)
    {
        std::scoped_lock lock(m_mtx);

        static char inputBuffer[512] = {};

        static bool setFocusOnPromptInput = false;
        static float lastScrollMaxY = 0.0f;
        static size_t lastMsgCount = 0;

        // Shorten text box if settings are visible
        auto child_size = ImVec2(ImGui::GetContentRegionAvail().x, 800);
        if (ImGui::BeginChild("Chat UI", child_size, false))
        {
            if (m_gpt.m_ready || m_asr.m_ready || m_tts.m_ready)
            {
                // Create a child window with a scrollbar for messages
                if (ImGui::BeginChild("Messages", ImVec2(0, -5 * ImGui::GetFrameHeightWithSpacing()), true))
                {
                    ImGui::PushTextWrapPos(ImGui::GetCursorPos().x + child_size.x - 30);  // Wrapping text before the edge, added a small offset for aesthetics

                    for (const auto& message : messages)
                    {
                        if (message.type == Message::Type::Question)
                            ImGui::TextColored(ImVec4(1, 1, 0, 1), "Q: %s", message.text.c_str());
                        else
                            ImGui::TextColored(ImVec4(0, 1, 0, 1), "A: %s", message.text.c_str());
                    }

                    ImGui::PopTextWrapPos();  // Reset wrapping position

                    // Scroll to the bottom when a new message is added, if we were previously at the bottom
                    float newScrollMaxY = ImGui::GetScrollMaxY();
                    if (newScrollMaxY > lastScrollMaxY)
                    {
                        if (ImGui::GetScrollY() == lastScrollMaxY)
                        {
                            ImGui::SetScrollHereY(1.0f);
                        }
                        // We need to reacquire focus on the prompt input
                        setFocusOnPromptInput = true;
                    }
                    else if ((newScrollMaxY == 0.0f) && (lastMsgCount != messages.size()))
                    {
                        // New text was added, but there's not enough text to require a scrollbar yet, but we still need to set focus to the prompt input
                        setFocusOnPromptInput = true;
                    }

                    // Update maximum scroll position and message count to check against next frame
                    lastScrollMaxY = newScrollMaxY;
                    lastMsgCount = messages.size();
                }
                ImGui::EndChild();
            }
        }

        // Do not show Send when ASR or GPT is running, when we're recording audio, or when we are loading any model
        if (!m_gpt.m_running &&!m_tts.m_running && !(m_asr.m_loading || m_gpt.m_loading || m_tts.m_loading))
        {
            if (!m_asr.m_running)
            {
                ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x);
                // Input text box and button to send messages
                if (ImGui::InputText("##Input", inputBuffer, sizeof(inputBuffer), ImGuiInputTextFlags_EnterReturnsTrue))
                {
                    BeginPipelineTiming();
                    if (m_gpt.m_ready)
                    {
                        m_gptInput = inputBuffer;
                        m_gptInputReady = true;
                        inputBuffer[0] = '\0';  // Clear the buffer
                        messages.push_back({ Message::Type::Question, m_gptInput });
                    }
                    else if (m_tts.m_ready)
                    {
                        FlushInferenceThread();
                        FlushLoadingThread();

                        m_newInferenceSequence = true;

                        auto inferTTS = [this]()->void
                            {
                                nvtx3::scoped_range r{ "inferTTS" };
                                AppendTTSText(inputBuffer, true);
                                inputBuffer[0] = '\0';  // Clear the buffer
                            };
                        m_inferThread = std::make_unique<std::thread>(inferTTS);
                    }
                    // Focus is lost when we hit enter, so we need to reacquire it to type another prompt
                    setFocusOnPromptInput = true;
                }
                // If we have lost focus and need to re-acquire it, do so now and clear the flag so we don't keep setting it.
                // Also make sure we don't try to steal it away from another active element
                if (setFocusOnPromptInput && !ImGui::IsAnyItemActive())
                {
                    ImGui::SetKeyboardFocusHere(-1);
                    setFocusOnPromptInput = false;
                }
                ImGui::PopItemWidth();
            }

            if (m_asr.m_ready)
            {
                if (m_recording)
                {
                    if (ImGui::Button("Stop"))
                    {
                        StopASR();
                    }
                } // Do not show Record button when ASR or GPT is running
                else if (!m_gpt.m_running && !m_asr.m_running && ImGui::Button("Record"))
                {
                    FlushInferenceThread();
                    FlushLoadingThread();
                    LaunchASR();
                }
            }

            if (!m_recording && m_gpt.m_ready)
            {
                ImGui::SameLine();
                if (ImGui::Button("Reset Chat"))
                {
                    ResetGPT();
                    messages.clear();
                    messages.push_back({ Message::Type::Answer, "Conversation Reset: I'm here to chat - type a query or record audio to interact!" });
                }
            }
        }
        else
        {
            if (m_asr.m_loading || m_gpt.m_loading || m_tts.m_loading)
                ImGui::Text("Loading models please wait ...");
        }
        if (ImGui::BeginChild("Performance"))
        {
            // End-to-end latency now lives in the perf HUD's Pipeline section. m_ttsFirstAudioTimer
            // is left driving its NVTX range for Nsight, but it is no longer displayed: it starts in
            // LaunchTTS, so it never spanned ASR or GPT and only duplicated the TTS First audio row.
        }
        ImGui::EndChild();
        ImGui::EndChild();
    }
    else
    {
        if (m_asr.m_loading || m_gpt.m_loading || m_tts.m_loading)
            ImGui::Text("Loading models please wait ...");
        else
            ImGui::Text("No models selected ...");
    }
}

// One HUD row: left-aligned label, then the formatted value, with a hover tooltip explaining what the
// number actually means. ImGui 1.77 predates SetItemTooltip(), so the hover is spelled out.
static void PerfRow(const char* label, const char* tooltip, const char* fmt, ...)
{
    char value[128];
    va_list args;
    va_start(args, fmt);
    vsnprintf(value, sizeof(value), fmt, args);
    va_end(args);

    ImGui::Text("%-13s%s", label, value);

    if (tooltip && ImGui::IsItemHovered())
    {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 34.0f);
        ImGui::TextUnformatted(tooltip);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

// Unified performance HUD: one floating window in the top-right corner, one collapsible section per
// stage. Kept separate from the main panel so chat-history growth in BuildChatUI can't push it
// off-screen. The per-plugin sections consume the same IPerformanceTelemetry data path an external
// profiler would, which proves the interface works end-to-end.
void NVIGIContext::BuildPerfUI()
{
    // Snapshot the plugin payloads under their locks; they are written from inference worker threads.
    nvigi::GPTPerformanceData gpt{};
    bool hasGpt = false;
    {
        std::lock_guard<std::mutex> lk(m_gptPerfMtx);
        gpt = m_gptPerfLast;
        hasGpt = m_gptPerfHasSample;
    }

    nvigi::ASRWhisperPerformanceData asr{};
    bool hasAsr = false;
    {
        std::lock_guard<std::mutex> lk(m_asrPerfMtx);
        asr = m_asrPerfLast;
        hasAsr = m_asrPerfHasSample;
    }

    nvigi::TTSChatterboxPerformanceData tts{};
    bool hasTts = false;
    {
        std::lock_guard<std::mutex> lk(m_ttsPerfMtx);
        tts = m_ttsPerfLast;
        hasTts = m_ttsPerfHasSample;
    }

    float pipeLegMs[size_t(PipeStage::Count)]{};
    float pipeTotalMs = 0.0f;
    bool hasPipe = false;
    {
        std::lock_guard<std::mutex> lk(m_pipeMtx);
        for (size_t i = 0; i < size_t(PipeStage::Count); i++) pipeLegMs[i] = m_pipeLegMs[i];
        pipeTotalMs = m_pipeTotalMs;
        hasPipe = m_pipeHasSample;
    }

    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 10.0f, 10.0f), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.75f);

    const ImGuiWindowFlags hudFlags =
        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;

    if (ImGui::Begin("NVIGI Perf", nullptr, hudFlags))
    {
        ImGui::TextDisabled("hover any row for details");
        ImGui::Separator();

        // -------------------------------------------------------------------------------------
        // ASR. Rows come from ASRWhisperPerformanceData (one report per utterance) except the
        // trailing Finalize row, which the sample measures itself - see below.
        // -------------------------------------------------------------------------------------
        if (ImGui::CollapsingHeader("ASR - speech to text", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (hasAsr)
            {
                // Derived metrics are not stored on the payload; compute them at the point of display.
                const float computeRTF = (asr.inputAudioMs > 0)
                    ? asr.inferenceTimeMs / float(asr.inputAudioMs) : 0.0f;
                const float perWindowMs = (asr.windowCount > 0)
                    ? asr.inferenceTimeMs / float(asr.windowCount) : 0.0f;
                const float idlePct = (asr.wallClockMs > 0.0f)
                    ? 100.0f * (1.0f - asr.inferenceTimeMs / asr.wallClockMs) : 0.0f;

                PerfRow("First text", "Time until the first words come back.\n\n"
                                      "You feel slightly more: the app buffers 200 ms of audio before sending "
                                      "any. Silence counts too, so this can tick even if nothing was said.",
                        "%7.1f ms", asr.timeToFirstTextMs);

                PerfRow("Stall", "Time until the first inference runs.\n\n"
                                 "Not wasted work. The plugin waits for 2 seconds of audio before it can "
                                 "start. Lower stepMs to shrink it.",
                        "%7.1f ms", asr.contextStallMs);

                PerfRow("Compute", "Time actually spent running whisper, added up over every window.\n\n"
                                   "Real GPU work. Waiting for audio is not counted, so this is much smaller "
                                   "than Wall.",
                        "%7.1f ms", asr.inferenceTimeMs);

                PerfRow("Wall", "How long the whole stream lasted.\n\n"
                                "Mostly you talking, not the model working. Do not divide Speech by this - "
                                "it is always about 1 and tells you nothing.",
                        "%7.1f ms", asr.wallClockMs);

                PerfRow("Speech", "How much audio was transcribed.\n\n"
                                  "Each sample counts once, even though the windows overlap and re-read it.",
                        "%7u ms", asr.inputAudioMs);

                PerfRow("Idle", "Share of the stream spent waiting for audio instead of working.\n\n"
                                "High is normal - people talk slower than the model transcribes. Near 0 % "
                                "means it is about to fall behind.",
                        "%6.1f %%", idlePct);

                PerfRow("Windows", "How many times the plugin ran, and what one run costs.\n\n"
                                   "It re-transcribes a growing window every 2 seconds, so cost goes up the "
                                   "more often it runs. Raising stepMs is the way to cut it.",
                        "%4u (%.0f ms ea)", asr.windowCount, perWindowMs);

                PerfRow("Output", "Tokens in the final transcript.\n\n"
                                  "Interim guesses are not counted.",
                        "%7u tok", asr.outputTokens);

                PerfRow("RTF", "Compute divided by Speech.\n\n"
                               "Under 1 means it transcribes faster than people talk. 0.2 means a fifth of "
                               "the budget is used. Same direction as the TTS RTF.",
                        "%7.3f", computeRTF);
            }
            else
            {
                ImGui::TextDisabled("  waiting for transcription...");
            }
        }

        // -------------------------------------------------------------------------------------
        // GPT plugin telemetry (GPTPerformanceData, one report per call).
        // -------------------------------------------------------------------------------------
        if (ImGui::CollapsingHeader("GPT - text to text", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (hasGpt)
            {
                const float tps = (gpt.decodeTimeMs > 0.0f && gpt.outputTokens > 0)
                    ? gpt.outputTokens * 1000.0f / gpt.decodeTimeMs : 0.0f;
                const float reusePct = (gpt.inputTokens > 0)
                    ? 100.0f * gpt.cachedTokens / gpt.inputTokens : 0.0f;

                PerfRow("First token", "Time until the first token comes back.\n\n"
                                       "Streaming calls only - blocking calls show 0.",
                        "%7.1f ms", gpt.timeToFirstTokenMs);

                PerfRow("Stall", "Setup time before the model starts.\n\n"
                                 "Should be small and steady. A jump here is real overhead.",
                        "%7.1f ms", gpt.contextStallMs);

                PerfRow("Prefill", "Reading the new part of the prompt.\n\n"
                                   "Cached tokens are skipped, which is why Reuse matters.",
                        "%7.1f ms", gpt.prefillTimeMs);

                PerfRow("Decode", "Writing the answer, one token at a time.\n\n"
                                  "Grows with answer length. Throughput comes from this.",
                        "%7.1f ms", gpt.decodeTimeMs);

                PerfRow("Total", "The whole call: Stall + Prefill + Decode + dispatch.\n\n"
                                 "The gap versus those three rows is dispatch cost.",
                        "%7.1f ms", gpt.totalTimeMs);

                PerfRow("Prompt", "Prompt tokens the model read, and how many came from cache.\n\n"
                                  "Includes the whole chat history, not just your last message.",
                        "%5u tok (%u cached)", gpt.inputTokens, gpt.cachedTokens);

                PerfRow("Reuse", "Share of the prompt taken from cache instead of recomputed.\n\n"
                                 "Higher is better, and should climb as the chat grows. A sudden drop means "
                                 "the cache was thrown away.",
                        "%6.1f %%", reusePct);

                PerfRow("Output", "Tokens the model wrote this call.", "%7u tok", gpt.outputTokens);

                PerfRow("Throughput", "Tokens per second while writing.\n\n"
                                      "About 8-10 is reading speed, so above that it streams faster than you "
                                      "can read.",
                        "%7.1f t/s", tps);
            }
            else
            {
                ImGui::TextDisabled("  waiting for inference...");
            }
        }

        // -------------------------------------------------------------------------------------
        // TTS plugin telemetry (TTSChatterboxPerformanceData, one report per synthesised prompt).
        // -------------------------------------------------------------------------------------
        if (ImGui::CollapsingHeader("TTS - text to speech", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (hasTts)
            {
                // Compute per second of audio, matching ASR's RTF so the two read the same way.
                const float rtf = (tts.outputAudioMs > 0)
                    ? tts.inferenceTimeMs / float(tts.outputAudioMs) : 0.0f;

                PerfRow("First audio", "Time until the first chunk of audio is ready.\n\n"
                                       "With one chunk this equals Total - nothing is heard until it all "
                                       "finishes.",
                        "%7.1f ms", tts.timeToFirstAudioMs);

                PerfRow("Stall", "Setup before the model starts: loading the voice and splitting the text.\n\n"
                                 "A jump means the voice was reloaded.",
                        "%7.1f ms", tts.contextStallMs);

                PerfRow("Total", "The whole call.\n\n"
                                 "All of it is real work - unlike ASR, the text is complete when the call "
                                 "starts, so nothing here is spent waiting.",
                        "%7.1f ms", tts.inferenceTimeMs);

                PerfRow("Chunks", "How many pieces the text was split into, and what one costs.\n\n"
                                  "Set by maxWordsPerChunk. One chunk means no streaming.",
                        "%4u (%.0f ms ea)", tts.chunkCount,
                        tts.chunkCount ? tts.inferenceTimeMs / tts.chunkCount : 0.0f);

                PerfRow("Output", "How much speech was produced.",
                        "%7u ms", tts.outputAudioMs);

                PerfRow("RTF", "Total divided by Output.\n\n"
                               "Under 1 means speech is made faster than you hear it, so playback has no "
                               "gaps. Same direction as the ASR RTF.",
                        "%7.3f", rtf);
            }
            else
            {
                ImGui::TextDisabled("  waiting for synthesis...");
            }
        }
        // -------------------------------------------------------------------------------------
        // Pipeline. Every row here is measured by the sample, not reported by IPerformanceTelemetry -
        // the spans cross three plugins and the app's own queueing, so every row is starred. Last in the
        // HUD because it summarises the per-stage sections above.
        // -------------------------------------------------------------------------------------
        if (ImGui::CollapsingHeader("Pipeline - end to end", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (hasPipe)
            {
                PerfRow("ASR*", "From the Stop click to the transcript being ready.\n\n"
                                "The wait after you stop talking. 0 if you typed instead.\n\n"
                                "* Timed by the sample, not the plugin.",
                        "%7.1f ms", pipeLegMs[size_t(PipeStage::ASR)]);

                PerfRow("GPT*", "From the transcript to GPT finishing.\n\n"
                                "TTS is already speaking during this, so this row and TTS overlap. 0 if GPT "
                                "is off.\n\n"
                                "* Timed by the sample.",
                        "%7.1f ms", pipeLegMs[size_t(PipeStage::GPT)]);

                PerfRow("TTS*", "From the first sentence starting to the last one finishing.\n\n"
                                "Overlaps GPT, so the three rows add up to more than Total. That is normal. "
                                "Includes time spent waiting for GPT to write the next sentence. 0 if TTS "
                                "is off.\n\n"
                                "* Timed by the sample.",
                        "%7.1f ms", pipeLegMs[size_t(PipeStage::TTS)]);

                PerfRow("Total*", "From handing over the turn to the machine finishing.\n\n"
                                  "Less than the three rows added up, because GPT and TTS run at the same "
                                  "time. Audio keeps playing after this.\n\n"
                                  "* Timed by the sample.",
                        "%7.1f ms", pipeTotalMs);
            }
            else
            {
                ImGui::TextDisabled("  waiting for a full turn...");
            }
        }

    }
    ImGui::End();
}

void NVIGIContext::OnGPTPerfEvent(const nvigi::PerformanceEvent* ev, void* userData)
{
    // Runs on the inference worker thread. Contract: return promptly, no re-entry.
    auto* self = static_cast<NVIGIContext*>(userData);
    if (!self || !ev) return;

    if (auto* gpd = nvigi::findStruct<nvigi::GPTPerformanceData>(static_cast<const nvigi::BaseStructure*>(&ev->_base)))
    {
        std::lock_guard<std::mutex> lk(self->m_gptPerfMtx);
        self->m_gptPerfLast = *gpd;
        self->m_gptPerfHasSample = true;
    }
}

void NVIGIContext::AttachGPTTelemetry(nvigi::PluginID id)
{
    if (m_gptPerfApi) return; // already attached

    nvigi::IPerformanceTelemetry* iperf{};
    nvigi::Result rc = nvigiGetInterfaceDynamic(id, &iperf, m_core->loadInterface());
    if (rc != nvigi::kResultOk || !iperf)
    {
        donut::log::info("GPT performance telemetry not available on this plugin (rc=0x%x)", rc);
        return;
    }

    nvigi::PerformanceCallbackHandle h{};
    if (iperf->registerCallback(&NVIGIContext::OnGPTPerfEvent, this, &h) != nvigi::kResultOk)
    {
        auto unloadFn = m_core->unloadInterface();
        unloadFn(id, iperf);
        return;
    }
    m_gptPerfApi = iperf;
    m_gptPerfHandle = h;
    m_gptPerfPluginId = id;
}

void NVIGIContext::DetachGPTTelemetry()
{
    if (!m_gptPerfApi) return;
    m_gptPerfApi->unregisterCallback(m_gptPerfHandle);
    auto unloadFn = m_core->unloadInterface();
    unloadFn(m_gptPerfPluginId, m_gptPerfApi);
    m_gptPerfApi = nullptr;
    m_gptPerfHandle = 0;
    {
        std::lock_guard<std::mutex> lk(m_gptPerfMtx);
        m_gptPerfHasSample = false;
        m_gptPerfLast = {};
    }
}

void NVIGIContext::OnASRPerfEvent(const nvigi::PerformanceEvent* ev, void* userData)
{
    // Runs on the inference worker thread. Contract: return promptly, no re-entry.
    auto* self = static_cast<NVIGIContext*>(userData);
    if (!self || !ev) return;

    if (auto* apd = nvigi::findStruct<nvigi::ASRWhisperPerformanceData>(static_cast<const nvigi::BaseStructure*>(&ev->_base)))
    {
        std::lock_guard<std::mutex> lk(self->m_asrPerfMtx);
        self->m_asrPerfLast = *apd;
        self->m_asrPerfHasSample = true;
    }
}

void NVIGIContext::AttachASRTelemetry(nvigi::PluginID id)
{
    if (m_asrPerfApi) return; // already attached

    nvigi::IPerformanceTelemetry* iperf{};
    nvigi::Result rc = nvigiGetInterfaceDynamic(id, &iperf, m_core->loadInterface());
    if (rc != nvigi::kResultOk || !iperf)
    {
        donut::log::info("ASR performance telemetry not available on this plugin (rc=0x%x)", rc);
        return;
    }

    nvigi::PerformanceCallbackHandle h{};
    if (iperf->registerCallback(&NVIGIContext::OnASRPerfEvent, this, &h) != nvigi::kResultOk)
    {
        auto unloadFn = m_core->unloadInterface();
        unloadFn(id, iperf);
        return;
    }
    m_asrPerfApi = iperf;
    m_asrPerfHandle = h;
    m_asrPerfPluginId = id;
}

void NVIGIContext::DetachASRTelemetry()
{
    if (!m_asrPerfApi) return;
    m_asrPerfApi->unregisterCallback(m_asrPerfHandle);
    auto unloadFn = m_core->unloadInterface();
    unloadFn(m_asrPerfPluginId, m_asrPerfApi);
    m_asrPerfApi = nullptr;
    m_asrPerfHandle = 0;
    {
        std::lock_guard<std::mutex> lk(m_asrPerfMtx);
        m_asrPerfHasSample = false;
        m_asrPerfLast = {};
    }
}

void NVIGIContext::OnTTSPerfEvent(const nvigi::PerformanceEvent* ev, void* userData)
{
    // Runs on the inference worker thread. Contract: return promptly, no re-entry.
    auto* self = static_cast<NVIGIContext*>(userData);
    if (!self || !ev) return;

    if (auto* tpd = nvigi::findStruct<nvigi::TTSChatterboxPerformanceData>(static_cast<const nvigi::BaseStructure*>(&ev->_base)))
    {
        std::lock_guard<std::mutex> lk(self->m_ttsPerfMtx);
        self->m_ttsPerfLast = *tpd;
        self->m_ttsPerfHasSample = true;
    }
}

void NVIGIContext::AttachTTSTelemetry(nvigi::PluginID id)
{
    if (m_ttsPerfApi) return; // already attached

    nvigi::IPerformanceTelemetry* iperf{};
    nvigi::Result rc = nvigiGetInterfaceDynamic(id, &iperf, m_core->loadInterface());
    if (rc != nvigi::kResultOk || !iperf)
    {
        donut::log::info("TTS performance telemetry not available on this plugin (rc=0x%x)", rc);
        return;
    }

    nvigi::PerformanceCallbackHandle h{};
    if (iperf->registerCallback(&NVIGIContext::OnTTSPerfEvent, this, &h) != nvigi::kResultOk)
    {
        auto unloadFn = m_core->unloadInterface();
        unloadFn(id, iperf);
        return;
    }
    m_ttsPerfApi = iperf;
    m_ttsPerfHandle = h;
    m_ttsPerfPluginId = id;
}

void NVIGIContext::DetachTTSTelemetry()
{
    if (!m_ttsPerfApi) return;
    m_ttsPerfApi->unregisterCallback(m_ttsPerfHandle);
    auto unloadFn = m_core->unloadInterface();
    unloadFn(m_ttsPerfPluginId, m_ttsPerfApi);
    m_ttsPerfApi = nullptr;
    m_ttsPerfHandle = 0;
    {
        std::lock_guard<std::mutex> lk(m_ttsPerfMtx);
        m_ttsPerfHasSample = false;
        m_ttsPerfLast = {};
    }
}

void NVIGIContext::BuildUI()
{

    if (m_gptInputReady && !m_asr.m_running)
    {
        m_gptInputReady = false;
        if (m_gptInput != "") // Avoid sending empty prompts to GPT, which may cause a crash
        {
            if (m_gpt.m_ready) {
                FlushInferenceThread();
                FlushLoadingThread();

                LaunchGPT(m_gptInput);
            }
        }
    }

    BuildModelsStatusUI();
    BuildOptionsUI();
    BuildChatUI();
    BuildPerfUI();
}

bool NVIGIContext::GetVRAMStats(size_t& current, size_t& budget) const
{
    return m_videoMemory.Query(current, budget);
}
