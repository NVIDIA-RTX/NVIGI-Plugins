// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//

#include "AssetCameraPresets.h"

#include <donut/core/vfs/VFS.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <tuple>
#include <utility>

using json = nlohmann::json;

namespace
{
using donut::math::float3;

bool HasExactMembers(
    const json& object,
    std::initializer_list<const char*> memberNames)
{
    if (!object.is_object() || object.size() != memberNames.size())
        return false;

    return std::all_of(
        memberNames.begin(),
        memberNames.end(),
        [&object](const char* memberName)
        {
            return object.contains(memberName);
        });
}

bool ReadFloat3(const json& value, float3& result)
{
    if (!value.is_array() || value.size() != 3)
        return false;

    float components[3]{};
    for (size_t index = 0; index < 3; ++index)
    {
        if (!value[index].is_number())
            return false;

        const double component = value[index].get<double>();
        if (!std::isfinite(component) ||
            component < -std::numeric_limits<float>::max() ||
            component > std::numeric_limits<float>::max())
        {
            return false;
        }

        components[index] = static_cast<float>(component);
    }

    result = float3(components[0], components[1], components[2]);
    return true;
}

float LengthSquared(const float3& value)
{
    return value.x * value.x + value.y * value.y + value.z * value.z;
}

float3 Cross(const float3& a, const float3& b)
{
    return float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

std::string PathForStatus(const std::filesystem::path& path)
{
    return path.generic_string();
}

std::string NormalizePathKey(std::string path)
{
    std::replace(path.begin(), path.end(), '\\', '/');
    path = std::filesystem::path(path).lexically_normal().generic_string();
#ifdef _WIN32
    std::transform(path.begin(), path.end(), path.begin(), [](unsigned char c)
    {
        return static_cast<char>(std::tolower(c));
    });
#endif
    return path;
}

AssetCameraKey NormalizeKey(AssetCameraKey key)
{
    key.scene = NormalizePathKey(std::move(key.scene));
    key.model = NormalizePathKey(std::move(key.model));
    key.texture = NormalizePathKey(std::move(key.texture));
    return key;
}
}

bool AssetCameraKey::operator<(const AssetCameraKey& other) const
{
    return std::tie(scene, model, materialIndex, texture) <
        std::tie(other.scene, other.model, other.materialIndex, other.texture);
}

AssetCameraPresets::AssetCameraPresets(
    std::shared_ptr<donut::vfs::IFileSystem> fileSystem,
    std::filesystem::path virtualPath)
    : m_fileSystem(std::move(fileSystem))
    , m_virtualPath(std::move(virtualPath))
{
    m_status = "Camera presets have not been loaded from " +
        PathForStatus(m_virtualPath) + '.';
}

bool AssetCameraPresets::Load()
{
    m_poses.clear();

    PoseMap loadedPoses;
    std::string error;
    if (!ReadStrict(loadedPoses, error))
    {
        m_status = "Camera presets NOT LOADED from " +
            PathForStatus(m_virtualPath) + ": " + error;
        return false;
    }

    m_poses = std::move(loadedPoses);
    std::ostringstream status;
    status << "Loaded and verified " << m_poses.size() <<
        " camera preset" << (m_poses.size() == 1 ? "" : "s") <<
        " from " << PathForStatus(m_virtualPath) << '.';
    m_status = status.str();
    return true;
}

bool AssetCameraPresets::ReadStrict(
    PoseMap& poses,
    std::string& error) const
{
    if (!m_fileSystem)
    {
        error = "the virtual file system is unavailable.";
        return false;
    }

    try
    {
        const auto blob = m_fileSystem->readFile(m_virtualPath);
        if (!blob)
        {
            error = "the exact VFS file is missing or unreadable.";
            return false;
        }
        if (blob->size() == 0)
        {
            error = "the file is empty.";
            return false;
        }
        if (!blob->data())
        {
            error = "the file has no readable data.";
            return false;
        }

        const auto* data = static_cast<const char*>(blob->data());
        const json document = json::parse(data, data + blob->size());
        if (!HasExactMembers(document, { "version", "poses" }) ||
            !document["version"].is_number_integer() ||
            document["version"].get<int64_t>() != kSchemaVersion ||
            !document["poses"].is_array())
        {
            error = "the root schema is invalid or unsupported.";
            return false;
        }

        PoseMap loadedPoses;
        size_t entryIndex = 0;
        for (const json& entry : document["poses"])
        {
            if (!HasExactMembers(
                    entry,
                    {
                        "scene",
                        "model",
                        "materialIndex",
                        "texture",
                        "position",
                        "direction",
                        "up"
                    }) ||
                !entry["scene"].is_string() ||
                !entry["model"].is_string() ||
                !entry["materialIndex"].is_number_integer() ||
                !entry["texture"].is_string())
            {
                error = "entry " + std::to_string(entryIndex) +
                    " has an invalid key schema.";
                return false;
            }

            const int64_t materialIndex =
                entry["materialIndex"].get<int64_t>();
            if (materialIndex < std::numeric_limits<int>::min() ||
                materialIndex > std::numeric_limits<int>::max())
            {
                error = "entry " + std::to_string(entryIndex) +
                    " has an out-of-range material index.";
                return false;
            }

            AssetCameraKey key;
            key.scene = entry["scene"].get<std::string>();
            key.model = entry["model"].get<std::string>();
            key.materialIndex = static_cast<int>(materialIndex);
            key.texture = entry["texture"].get<std::string>();

            NVIGISample::CameraPose pose;
            if (!ReadFloat3(entry["position"], pose.position) ||
                !ReadFloat3(entry["direction"], pose.direction) ||
                !ReadFloat3(entry["up"], pose.up) ||
                !IsValidPose(pose))
            {
                error = "entry " + std::to_string(entryIndex) +
                    " has an invalid camera pose.";
                return false;
            }

            const bool inserted = loadedPoses.emplace(
                NormalizeKey(std::move(key)),
                pose).second;
            if (!inserted)
            {
                error = "entry " + std::to_string(entryIndex) +
                    " duplicates an earlier normalized key.";
                return false;
            }

            ++entryIndex;
        }

        poses = std::move(loadedPoses);
        error.clear();
        return true;
    }
    catch (const std::exception& exception)
    {
        error = std::string("cannot parse the file: ") + exception.what();
        return false;
    }
}

std::optional<NVIGISample::CameraPose> AssetCameraPresets::Find(
    const AssetCameraKey& key) const
{
    const auto found = m_poses.find(NormalizeKey(key));
    if (found == m_poses.end())
        return std::nullopt;

    return found->second;
}

bool AssetCameraPresets::IsValidPose(const NVIGISample::CameraPose& pose)
{
    const auto isFinite = [](const float3& value)
    {
        return std::isfinite(value.x) &&
            std::isfinite(value.y) &&
            std::isfinite(value.z);
    };

    if (!isFinite(pose.position) ||
        !isFinite(pose.direction) ||
        !isFinite(pose.up))
    {
        return false;
    }

    constexpr float kMinimumVectorLengthSquared = 1e-8f;
    const float directionLengthSquared = LengthSquared(pose.direction);
    const float upLengthSquared = LengthSquared(pose.up);
    if (directionLengthSquared <= kMinimumVectorLengthSquared ||
        upLengthSquared <= kMinimumVectorLengthSquared)
    {
        return false;
    }

    // Parallel direction and up vectors cannot define a camera orientation.
    const float crossLengthSquared = LengthSquared(Cross(
        pose.direction,
        pose.up));
    return crossLengthSquared >
        kMinimumVectorLengthSquared *
        directionLengthSquared *
        upLengthSquared;
}
