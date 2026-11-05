// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "external/vulkanSDK/include/vulkan/vulkan.h"
#include "ggml-vulkan.h"
#include "source/core/nvigi.api/nvigi_vulkan.h"
#include "source/core/nvigi.framework/framework.h"
#include "source/core/nvigi.log/log.h"
#include "source/plugins/nvigi.hwi/vulkan/nvigi_hwi_vulkan.h"

namespace nvigi::vulkan {

// State remains in the caller's plugin context. GetContext also lets the
// captureless GGML callback access that context without storing it here.
template<auto GetContext>
void configureScheduling(const VulkanParameters* params, framework::IFramework* framework)
{
    auto& ctx = *GetContext();
    ggml_set_vk_dispatch_callback(nullptr);
    ctx.schedulingDevice = VK_NULL_HANDLE;
    if (!params || !params->physicalDevice)
        return;

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(params->physicalDevice, &properties);
    if (static_cast<VendorId>(properties.vendorID) != VendorId::eNVDA)
        return;

    if (!ctx.ihwiVulkan && !framework::getInterface(framework,
        plugin::hwi::vulkan::kId, &ctx.ihwiVulkan))
    {
        NVIGI_LOG_WARN_ONCE("Missing hwi.vulkan interface for Vulkan compute scheduling");
    }
    if (params->device && ctx.ihwiVulkan &&
        ctx.ihwiVulkan->getVersion() >= kStructVersion1 &&
        ctx.ihwiVulkan->vulkanApplyGlobalGpuInferenceSchedulingModeToCommandList &&
        vkGetDeviceProcAddr(params->device, "vkCmdSetComputeOccupancyPriorityNV"))
    {
        ctx.schedulingDevice = params->device;
        auto applySchedulingModeCallback = [](VkCommandBuffer commandBuffer, int action)
        {
            if (action != GGML_VK_COMMAND_BUFFER_ACTION_DISPATCH_BEGIN)
                return;
            // Interface and extension checks are done when the callback is registered.
            auto& ctx = *GetContext();
            const auto result = ctx.ihwiVulkan->vulkanApplyGlobalGpuInferenceSchedulingModeToCommandList(
                ctx.schedulingDevice, commandBuffer);
            if (result != kResultOk)
                NVIGI_LOG_WARN_ONCE("Failed to apply Vulkan inference scheduling mode: %u", result);
        };
        ggml_set_vk_dispatch_callback(applySchedulingModeCallback);
    }
    else if (ctx.ihwiVulkan)
    {
        NVIGI_LOG_WARN_ONCE("Vulkan compute scheduling requires hwi.vulkan v1 and VK_NV_compute_occupancy_priority");
    }
}

} // namespace nvigi::vulkan
