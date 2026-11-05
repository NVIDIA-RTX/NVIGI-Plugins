// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "nvigi_types.h"

namespace nvigi
{
namespace plugin
{

// CUDA plugins on ARM64 require driver 620.0.0 or newer.
// Apply after backend-specific requirements. Runtime flags also cover x64 plugins
// running under emulation on ARM64; the binary's build architecture is insufficient.
inline void applyArm64CudaDriverMinimum(Version& minDriver, SystemFlags flags)
{
    const Version arm64MinDriver{ 620, 0, 0 };
    if ((flags & (SystemFlags::eARM64Native | SystemFlags::eARM64Emu)) && minDriver < arm64MinDriver)
    {
        minDriver = arm64MinDriver;
    }
}

} // namespace plugin
} // namespace nvigi
