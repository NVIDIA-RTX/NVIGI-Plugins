// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once

#include "NVIGISample.h"

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>

// Identifies a material independently of the Stable Diffusion implementation.
// Keeping all four fields avoids collisions when scenes reuse texture names.
struct AssetCameraKey
{
    std::string scene;
    std::string model;
    int materialIndex = -1;
    std::string texture;

    bool operator<(const AssetCameraKey& other) const;
};

class AssetCameraPresets
{
public:
    static constexpr int kSchemaVersion = 1;

    AssetCameraPresets(
        std::shared_ptr<donut::vfs::IFileSystem> fileSystem,
        std::filesystem::path virtualPath);

    bool Load();

    std::optional<NVIGISample::CameraPose> Find(const AssetCameraKey& key) const;

    const std::string& GetStatus() const { return m_status; }

private:
    using PoseMap = std::map<AssetCameraKey, NVIGISample::CameraPose>;

    static bool IsValidPose(const NVIGISample::CameraPose& pose);

    bool ReadStrict(PoseMap& poses, std::string& error) const;

    std::shared_ptr<donut::vfs::IFileSystem> m_fileSystem;
    std::filesystem::path m_virtualPath;
    PoseMap m_poses;
    std::string m_status;
};
