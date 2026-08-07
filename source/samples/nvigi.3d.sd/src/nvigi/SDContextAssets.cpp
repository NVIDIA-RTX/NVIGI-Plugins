// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
#include "SDContext.h"

#include <donut/core/log.h>
#include <donut/core/vfs/VFS.h>
#include <donut/engine/Scene.h>
#include <donut/engine/SceneGraph.h>
#include <donut/engine/SceneTypes.h>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

namespace
{
constexpr uint32_t kMinimumListedTextureDimension = 64;
constexpr char kDefaultAssetTextureName[] = "5823059166183034438.jpg";

void ConfigureMaterialRuntime(
    nvigi::sd::RuntimeConfig& runtime,
    const SDContext::PluginModelInfoPtr&)
{
    runtime.set_sample_method(nvigi::SDSampleMethod::eDefault);
    runtime.set_scheduler(nvigi::SDScheduler::eDefault);
}

uint8_t ReadImageChannel(
    const nvigi::sd::Image& image,
    size_t pixel,
    int channel,
    uint8_t fallback = 255)
{
    if (image.width <= 0 || image.height <= 0 || image.channels <= 0 ||
        channel < 0 || channel >= image.channels || image.data.empty())
        return fallback;

    const size_t pixelCount = static_cast<size_t>(image.width) * image.height;
    if (pixel >= pixelCount)
        return fallback;

    const size_t index = pixel * static_cast<size_t>(image.channels) +
        static_cast<size_t>(channel);
    return index < image.data.size() ? image.data[index] : fallback;
}

std::vector<uint8_t> ConvertToRgba(const nvigi::sd::Image& image)
{
    if (image.width <= 0 || image.height <= 0)
        return {};

    const size_t pixelCount = static_cast<size_t>(image.width) * image.height;
    std::vector<uint8_t> rgba(pixelCount * 4);
    for (size_t i = 0; i < pixelCount; ++i)
    {
        rgba[i * 4 + 0] = ReadImageChannel(image, i, 0, 0);
        rgba[i * 4 + 1] = ReadImageChannel(image, i, 1, rgba[i * 4 + 0]);
        rgba[i * 4 + 2] = ReadImageChannel(image, i, 2, rgba[i * 4 + 0]);
        rgba[i * 4 + 3] = ReadImageChannel(image, i, 3, 255);
    }
    return rgba;
}

std::vector<uint8_t> PackMetalRough(
    const nvigi::sd::Image& roughness,
    const nvigi::sd::Image& metallic)
{
    if (roughness.width <= 0 || roughness.height <= 0)
        return {};

    const size_t pixelCount = static_cast<size_t>(roughness.width) * roughness.height;
    std::vector<uint8_t> rgba(pixelCount * 4);
    for (size_t i = 0; i < pixelCount; ++i)
    {
        rgba[i * 4 + 0] = 255;
        rgba[i * 4 + 1] = ReadImageChannel(roughness, i, 0, 255);
        rgba[i * 4 + 2] = ReadImageChannel(metallic, i, 0, 0);
        rgba[i * 4 + 3] = 255;
    }
    return rgba;
}

nvrhi::TextureHandle UploadRgbaTexture(
    nvrhi::IDevice* device,
    const char* debugName,
    int width,
    int height,
    nvrhi::Format format,
    const std::vector<uint8_t>& rgba)
{
    if (!device || rgba.empty())
        return nullptr;

    nvrhi::TextureDesc desc;
    desc.width = width;
    desc.height = height;
    desc.format = format;
    desc.dimension = nvrhi::TextureDimension::Texture2D;
    desc.initialState = nvrhi::ResourceStates::ShaderResource;
    desc.keepInitialState = true;
    desc.debugName = debugName;

    auto texture = device->createTexture(desc);
    if (!texture)
        return nullptr;

    auto commandList = device->createCommandList();
    commandList->open();
    commandList->writeTexture(texture, 0, 0, rgba.data(), width * 4);
    commandList->close();
    device->executeCommandList(commandList);
    return texture;
}
}

void SDContext::RefreshAssetList(donut::engine::Scene* scene)
{
    if (!scene || !scene->GetSceneGraph())
        return;

    auto previousAssets = std::move(m_assets);
    std::shared_ptr<donut::engine::Material> selectedMaterial;
    if (m_selectedAsset >= 0 && m_selectedAsset < static_cast<int>(previousAssets.size()))
        selectedMaterial = previousAssets[m_selectedAsset].material;

    m_assets.clear();
    m_selectedAsset = -1;
    m_assetsPopulated = true;
    int requestedDefaultAsset = -1;

    for (const auto& material : scene->GetSceneGraph()->GetMaterials())
    {
        if (!material->baseOrDiffuseTexture || !material->baseOrDiffuseTexture->texture)
            continue;

        const auto& textureDesc = material->baseOrDiffuseTexture->texture->getDesc();
        if (textureDesc.width < kMinimumListedTextureDimension ||
            textureDesc.height < kMinimumListedTextureDimension)
        {
            donut::log::info(
                "SD: Skipping material '%s'; base texture '%s' is only %ux%u",
                material->name.c_str(),
                material->baseOrDiffuseTexture->path.c_str(),
                textureDesc.width,
                textureDesc.height);
            continue;
        }

        AssetInfo info;
        info.materialName = material->name;
        info.texturePath = material->baseOrDiffuseTexture->path;
        info.material = material;
        info.originalTextureHandle = material->baseOrDiffuseTexture->texture;
        info.originalMetalRoughOrSpecularTexture = material->metalRoughOrSpecularTexture;
        info.originalUseSpecularGlossModel = material->useSpecularGlossModel;
        info.originalEnableMetalRoughOrSpecularTexture =
            material->enableMetalRoughOrSpecularTexture;
        info.originalMetalnessInRedChannel = material->metalnessInRedChannel;
        info.originalMetalness = material->metalness;
        info.originalRoughness = material->roughness;

        for (const auto& previous : previousAssets)
        {
            if (previous.material != material)
                continue;

            info.originalTextureHandle = previous.originalTextureHandle
                ? previous.originalTextureHandle
                : material->baseOrDiffuseTexture->texture;
            info.originalMetalRoughOrSpecularTexture =
                previous.originalMetalRoughOrSpecularTexture;
            info.originalUseSpecularGlossModel = previous.originalUseSpecularGlossModel;
            info.originalEnableMetalRoughOrSpecularTexture =
                previous.originalEnableMetalRoughOrSpecularTexture;
            info.originalMetalnessInRedChannel = previous.originalMetalnessInRedChannel;
            info.originalMetalness = previous.originalMetalness;
            info.originalRoughness = previous.originalRoughness;
            info.generatedTextureHandle = previous.generatedTextureHandle;
            info.generatedMaterialTexture = previous.generatedMaterialTexture;
            info.generatedMaterialTextureHandle = previous.generatedMaterialTextureHandle;
            info.useGeneratedMaterialMaps = previous.generatedMaterialTexture &&
                material->metalRoughOrSpecularTexture == previous.generatedMaterialTexture;
            info.materialMapsModified = info.useGeneratedMaterialMaps;
            const bool textureModified = previous.generatedTextureHandle &&
                material->baseOrDiffuseTexture->texture.Get() ==
                    previous.generatedTextureHandle.Get();
            info.modified = previous.modified &&
                (textureModified || info.materialMapsModified);
            break;
        }

        const int assetIndex = static_cast<int>(m_assets.size());
        if (selectedMaterial == material)
            m_selectedAsset = assetIndex;

        const size_t separator = info.texturePath.find_last_of("/\\");
        const size_t filenameStart = separator == std::string::npos ? 0 : separator + 1;
        if (requestedDefaultAsset < 0 &&
            info.texturePath.compare(
                filenameStart,
                std::string::npos,
                kDefaultAssetTextureName) == 0)
        {
            requestedDefaultAsset = assetIndex;
        }
        m_assets.push_back(std::move(info));
    }

    if (requestedDefaultAsset > 0)
    {
        AssetInfo defaultAsset = std::move(m_assets[requestedDefaultAsset]);
        m_assets.erase(m_assets.begin() + requestedDefaultAsset);
        m_assets.insert(m_assets.begin(), std::move(defaultAsset));

        if (m_selectedAsset == requestedDefaultAsset)
            m_selectedAsset = 0;
        else if (m_selectedAsset >= 0 &&
            m_selectedAsset < requestedDefaultAsset)
            ++m_selectedAsset;

        requestedDefaultAsset = 0;
    }

    if (m_selectedAsset < 0)
    {
        if (requestedDefaultAsset >= 0)
            m_selectedAsset = requestedDefaultAsset;
        else if (!m_assets.empty())
            m_selectedAsset = 0;
    }
}

void SDContext::RunGenerate(int assetIndex, const std::string& prompt)
{
    if (assetIndex < 0 || assetIndex >= static_cast<int>(m_assets.size()) ||
        !m_sdReady || m_generating || !m_sdInstance)
        return;

    m_generating.store(true);
    {
        std::lock_guard lock(m_resultMutex);
        m_generateResult = {};
        m_generateResult.assetIndex = assetIndex;
    }

    const auto& asset = m_assets[assetIndex];
    const bool txt2img = m_txt2ImgMode || (m_sd.info && !m_sd.info->supportsImageToImage);
    if (txt2img)
        m_txt2ImgMode = true;

    const auto runtimeConfig = m_runtimeConfig;
    const int materialSteps = m_materialSteps;
    const bool shouldGenerateMaterialMaps = m_generateMaterialMaps;
    auto rootFs = m_rootFs;
    auto materialInfo = m_material.info;

    auto generate = [this, assetIndex, prompt, texturePath = asset.texturePath, txt2img,
        runtimeConfig, materialSteps, shouldGenerateMaterialMaps,
        rootFs = std::move(rootFs), materialInfo = std::move(materialInfo)]
    {
        const auto generateMaterialMaps = [this, shouldGenerateMaterialMaps,
            materialSteps, seed = runtimeConfig.seed,
            materialInfo](nvigi::sd::GenerationResult& images)
        {
            if (!shouldGenerateMaterialMaps)
                return;
            if (!m_materialInstance)
            {
                donut::log::error("SD: Material-map model is not loaded");
                return;
            }

            nvigi::sd::RuntimeConfig materialConfig{};
            ConfigureMaterialRuntime(materialConfig, materialInfo);
            materialConfig.steps = materialSteps;
            materialConfig.seed = seed;

            auto result = m_materialInstance->generate_material_maps(images.image, materialConfig);
            if (!result)
            {
                donut::log::error(
                    "SD: Material-map generation failed: %s",
                    result.error().what().c_str());
                return;
            }

            auto materialImages = std::move(*result);
            images.roughness = std::move(materialImages.roughness);
            images.metallic = std::move(materialImages.metallic);
            donut::log::info("SD: Material-map generation complete");
        };

        nvigi::sd::GenerationResult images;
        bool succeeded = false;

        if (txt2img)
        {
            donut::log::info("SD: Running txt2img with prompt '%s'", prompt.c_str());
            auto result = m_sdInstance->generate_images(prompt, runtimeConfig);
            if (result)
            {
                images = std::move(*result);
                succeeded = true;
            }
            else
            {
                donut::log::error("SD: txt2img failed: %s", result.error().what().c_str());
            }
        }
        else
        {
            nvigi::sd::Image inputImage;
            int width = 0;
            int height = 0;
            int channels = 0;

            if (rootFs)
            {
                auto blob = rootFs->readFile(texturePath);
                if (blob)
                {
                    uint8_t* pixels = stbi_load_from_memory(
                        static_cast<const uint8_t*>(blob->data()),
                        static_cast<int>(blob->size()),
                        &width, &height, &channels, 0);
                    if (pixels)
                    {
                        inputImage.width = width;
                        inputImage.height = height;
                        inputImage.channels = channels;
                        inputImage.data.assign(
                            pixels,
                            pixels + static_cast<size_t>(width) * height * channels);
                        stbi_image_free(pixels);
                    }
                }
            }

            if (inputImage.empty())
            {
                donut::log::error(
                    "SD: Failed to load texture '%s' for img2img",
                    texturePath.c_str());
            }
            else
            {
                donut::log::info(
                    "SD: Loaded %dx%d input texture '%s'",
                    width, height, texturePath.c_str());
                auto result = m_sdInstance->generate_images(
                    inputImage, prompt, runtimeConfig);
                if (result)
                {
                    images = std::move(*result);
                    succeeded = true;
                }
                else
                {
                    donut::log::error("SD: img2img failed: %s", result.error().what().c_str());
                }
            }
        }

        if (succeeded)
        {
            generateMaterialMaps(images);
            donut::log::info(
                "SD: Generation complete (%dx%d)",
                images.image.width, images.image.height);
        }

        {
            std::lock_guard lock(m_resultMutex);
            if (succeeded)
            {
                m_generateResult.image = std::move(images.image);
                m_generateResult.roughness = std::move(images.roughness);
                m_generateResult.metallic = std::move(images.metallic);
            }
            m_generateResult.succeeded = succeeded;
            m_generateResult.ready = true;
        }

        m_generating.store(false);
    };

    if (m_workerThread && m_workerThread->joinable())
        m_workerThread->join();
    m_workerThread = std::make_unique<std::thread>(std::move(generate));
}

void SDContext::SetAssetMaterialMaps(int assetIndex, bool useGeneratedMaps)
{
    if (assetIndex < 0 || assetIndex >= static_cast<int>(m_assets.size()))
        return;

    auto& asset = m_assets[assetIndex];
    if (!asset.material || (useGeneratedMaps && !asset.generatedMaterialTexture))
        return;

    if (useGeneratedMaps)
    {
        asset.material->metalRoughOrSpecularTexture = asset.generatedMaterialTexture;
        asset.material->useSpecularGlossModel = false;
        asset.material->enableMetalRoughOrSpecularTexture = true;
        asset.material->metalnessInRedChannel = false;
        asset.material->metalness = 1.f;
        asset.material->roughness = 1.f;
    }
    else
    {
        asset.material->metalRoughOrSpecularTexture =
            asset.originalMetalRoughOrSpecularTexture;
        asset.material->useSpecularGlossModel = asset.originalUseSpecularGlossModel;
        asset.material->enableMetalRoughOrSpecularTexture =
            asset.originalEnableMetalRoughOrSpecularTexture;
        asset.material->metalnessInRedChannel = asset.originalMetalnessInRedChannel;
        asset.material->metalness = asset.originalMetalness;
        asset.material->roughness = asset.originalRoughness;
    }

    asset.useGeneratedMaterialMaps = useGeneratedMaps;
    asset.materialMapsModified = useGeneratedMaps;
    asset.material->dirty = true;
    if (m_invalidateMaterialCaches)
        m_invalidateMaterialCaches();

    donut::log::info(
        "SD: Using %s material maps for '%s'",
        useGeneratedMaps ? "generated" : "original",
        asset.materialName.c_str());
}

void SDContext::ApplyGenerateResult()
{
    nvigi::sd::Image image;
    nvigi::sd::Image roughness;
    nvigi::sd::Image metallic;
    int assetIndex = -1;
    bool succeeded = false;
    {
        std::lock_guard lock(m_resultMutex);
        if (!m_generateResult.ready || m_generateResult.assetIndex < 0 ||
            m_generateResult.assetIndex >= static_cast<int>(m_assets.size()))
            return;

        assetIndex = m_generateResult.assetIndex;
        succeeded = m_generateResult.succeeded;
        image = std::move(m_generateResult.image);
        roughness = std::move(m_generateResult.roughness);
        metallic = std::move(m_generateResult.metallic);
        m_generateResult.ready = false;
    }

    if (!succeeded)
        return;

    auto& asset = m_assets[assetIndex];
    if (image.empty() || image.width <= 0 || image.height <= 0)
    {
        donut::log::error("SD: Generated image is empty or has invalid dimensions");
        return;
    }

    nvrhi::Format outputFormat = nvrhi::Format::SRGBA8_UNORM;
    if (asset.originalTextureHandle)
    {
        const auto& format = nvrhi::getFormatInfo(
            asset.originalTextureHandle->getDesc().format);
        outputFormat = format.isSRGB
            ? nvrhi::Format::SRGBA8_UNORM
            : nvrhi::Format::RGBA8_UNORM;
    }

    const std::string textureName = asset.materialName + "_sd_generated";
    auto newTexture = UploadRgbaTexture(
        m_device,
        textureName.c_str(),
        image.width,
        image.height,
        outputFormat,
        ConvertToRgba(image));
    if (!newTexture)
    {
        donut::log::error("SD: Failed to create generated output texture");
        return;
    }

    bool materialMapsApplied = false;
    if (m_generateMaterialMaps)
    {
        if (roughness.empty() || metallic.empty())
        {
            donut::log::warning(
                "SD: Material maps were requested but no roughness/metallic outputs were returned");
        }
        else if (roughness.width != metallic.width || roughness.height != metallic.height)
        {
            donut::log::warning(
                "SD: Material-map dimensions do not match (%dx%d and %dx%d)",
                roughness.width, roughness.height, metallic.width, metallic.height);
        }
        else
        {
            const std::string materialName = asset.materialName + "_sd_metal_rough";
            auto handle = UploadRgbaTexture(
                m_device,
                materialName.c_str(),
                roughness.width,
                roughness.height,
                nvrhi::Format::RGBA8_UNORM,
                PackMetalRough(roughness, metallic));
            if (handle)
            {
                auto loadedTexture = std::make_shared<donut::engine::LoadedTexture>();
                loadedTexture->texture = handle;
                loadedTexture->alphaMode = donut::engine::TextureAlphaMode::OPAQUE_;
                loadedTexture->originalBitsPerPixel = 32;
                loadedTexture->path = materialName;
                asset.generatedMaterialTexture = loadedTexture;
                asset.generatedMaterialTextureHandle = handle;
                SetAssetMaterialMaps(assetIndex, true);
                materialMapsApplied = true;
            }
            else
            {
                donut::log::warning("SD: Failed to create generated metal-rough texture");
            }
        }
    }

    asset.generatedTextureHandle = newTexture;
    asset.material->baseOrDiffuseTexture->texture = newTexture;
    asset.material->dirty = true;
    asset.modified = true;
    if (m_invalidateMaterialCaches)
        m_invalidateMaterialCaches();

    donut::log::info(
        "SD: Applied generated texture%s to '%s' (%dx%d)",
        materialMapsApplied ? " and material maps" : "",
        asset.materialName.c_str(), image.width, image.height);
}

void SDContext::RevertAsset(int assetIndex)
{
    if (assetIndex < 0 || assetIndex >= static_cast<int>(m_assets.size()))
        return;

    auto& asset = m_assets[assetIndex];
    if (!asset.modified || !asset.material)
        return;

    asset.material->baseOrDiffuseTexture->texture = asset.originalTextureHandle;
    asset.material->metalRoughOrSpecularTexture =
        asset.originalMetalRoughOrSpecularTexture;
    asset.material->useSpecularGlossModel = asset.originalUseSpecularGlossModel;
    asset.material->enableMetalRoughOrSpecularTexture =
        asset.originalEnableMetalRoughOrSpecularTexture;
    asset.material->metalnessInRedChannel = asset.originalMetalnessInRedChannel;
    asset.material->metalness = asset.originalMetalness;
    asset.material->roughness = asset.originalRoughness;
    asset.material->dirty = true;
    asset.modified = false;
    asset.generatedTextureHandle = nullptr;
    asset.generatedMaterialTexture = nullptr;
    asset.generatedMaterialTextureHandle = nullptr;
    asset.materialMapsModified = false;
    asset.useGeneratedMaterialMaps = false;

    if (m_invalidateMaterialCaches)
        m_invalidateMaterialCaches();
    donut::log::info("SD: Reverted '%s' to its original textures", asset.materialName.c_str());
}
