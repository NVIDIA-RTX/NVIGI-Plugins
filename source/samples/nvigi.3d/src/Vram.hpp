// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>
#include <dxgi1_4.h>
#include <nvrhi/nvrhi.h>
#include <vulkan/vulkan.h>

#include <cstring>

namespace nvigi::samples
{
class VideoMemoryInfo
{
public:
    void Reset()
    {
        m_adapter = nullptr;
        m_nodeIndex = 0;
    }

    bool Initialize(nvrhi::IDevice* device)
    {
        Reset();
        if (!device)
            return false;

        LUID luid{};
        if (device->getGraphicsAPI() == nvrhi::GraphicsAPI::D3D12)
        {
            ID3D12Device* nativeDevice = device->getNativeObject(nvrhi::ObjectTypes::D3D12_Device);
            if (!nativeDevice)
                return false;
            luid = nativeDevice->GetAdapterLuid();
        }
        else if (device->getGraphicsAPI() == nvrhi::GraphicsAPI::VULKAN)
        {
            VkInstance instance = device->getNativeObject(nvrhi::ObjectTypes::VK_Instance);
            VkPhysicalDevice physicalDevice = device->getNativeObject(nvrhi::ObjectTypes::VK_PhysicalDevice);
            HMODULE loader = GetModuleHandleW(L"vulkan-1.dll");
            if (!instance || !physicalDevice || !loader)
                return false;

            // Use the renderer's loader rather than adding a Vulkan import-library dependency.
            auto getInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                GetProcAddress(loader, "vkGetInstanceProcAddr"));
            if (!getInstanceProcAddr)
                return false;
            auto getProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                getInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2"));
            if (!getProperties)
                return false;

            VkPhysicalDeviceIDProperties id{};
            id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 properties{};
            properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            properties.pNext = &id;
            getProperties(physicalDevice, &properties);
            if (!id.deviceLUIDValid || !id.deviceNodeMask)
                return false;

            static_assert(sizeof(luid) == VK_LUID_SIZE);
            std::memcpy(&luid, id.deviceLUID, sizeof(luid));
            while ((id.deviceNodeMask & (1u << m_nodeIndex)) == 0)
                ++m_nodeIndex;
        }
        else
        {
            return false;
        }

        // Match the device actually used for rendering, independent of vendor/enumeration order.
        nvrhi::RefCountPtr<IDXGIFactory4> factory;
        return SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf()))) &&
            SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(m_adapter.GetAddressOf())));
    }

    bool Query(size_t& current, size_t& budget) const
    {
        current = budget = 0;
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (!m_adapter || FAILED(m_adapter->QueryVideoMemoryInfo(
            m_nodeIndex, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
            return false;

        current = info.CurrentUsage;
        budget = info.Budget;
        return true;
    }

private:
    nvrhi::RefCountPtr<IDXGIAdapter3> m_adapter;
    UINT m_nodeIndex = 0;
};
}
