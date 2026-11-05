// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once

namespace nvigi
{
using namespace Microsoft::WRL;

struct D3D12ContextInfo {
    ComPtr <IDXGIAdapter3> adapter{};
    ComPtr <IDXGIFactory2> factory{};
    ComPtr<ID3D12Device> device{};
    ComPtr<ID3D12CommandQueue> d3d_direct_queue{};
    ComPtr<ID3D12CommandQueue> d3d_compute_queue{};
    ComPtr<ID3D12CommandQueue> d3d_copy_queue{};

    static D3D12ContextInfo* CreateD3D12Device()
    {
        if (active_instance)
            return active_instance;

        D3D12ContextInfo* p = new D3D12ContextInfo;
        UINT dxgi_factory_flags = 0;

#ifdef _DEBUG
        {
            // Enable the debug layer (requires the Graphics Tools "optional feature").
            // NOTE: Enabling the debug layer after device creation will invalidate the active device.
            {
                ComPtr<ID3D12Debug> debug_controller;
                if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug_controller))))
                {
                    debug_controller->EnableDebugLayer();

                    // Enable additional debug layers.
                    dxgi_factory_flags |= DXGI_CREATE_FACTORY_DEBUG;
                }
            }
        }
#endif

        HRESULT hres = CreateDXGIFactory2(dxgi_factory_flags, IID_PPV_ARGS(&p->factory));
        if (FAILED(hres))
        {
            std::cerr << "error: failed to create a DXGI factory" << std::endl;
            delete p;
            return nullptr;
        }

        for (unsigned int adapter_no = 0; ; adapter_no++)
        {
            ComPtr<IDXGIAdapter> p_adapter;
            hres = p->factory->EnumAdapters(adapter_no, &p_adapter);
            if (hres == DXGI_ERROR_NOT_FOUND)
                break;

            if (FAILED(hres))
            {
                std::cerr << "error: failed to enumerate DXGI adapters" << std::endl;
                delete p;
                return nullptr;
            }

            DXGI_ADAPTER_DESC a_desc{};
            if (FAILED(p_adapter->GetDesc(&a_desc)))
                continue;

            // The D3D12 backend supports NVIDIA and AMD adapters.
            if (a_desc.VendorId != 0x10DE && a_desc.VendorId != 0x1002)
                continue;

            ComPtr<IDXGIAdapter3> candidate_adapter;
            if (FAILED(p_adapter.As(&candidate_adapter)))
                continue;

            ComPtr<ID3D12Device> candidate_device;
            if (FAILED(D3D12CreateDevice(candidate_adapter.Get(), D3D_FEATURE_LEVEL_12_2,
                IID_PPV_ARGS(&candidate_device))))
                continue;

            p->adapter = candidate_adapter;
            p->device = candidate_device;
            break;
        }

        if (!p->device)
        {
            std::cerr << "error: No NVIDIA or AMD adapter supports D3D12 feature level 12_2!" << std::endl;
            delete p;
            return nullptr;
        }

        // create command queue for the device
        D3D12_COMMAND_QUEUE_DESC commandqueue_desc{};
        commandqueue_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
        commandqueue_desc.NodeMask = 0;
        commandqueue_desc.Priority = 0;
        commandqueue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;

        if (!SUCCEEDED(p->device->CreateCommandQueue(&commandqueue_desc, __uuidof(ID3D12CommandQueue), (void**)&p->d3d_direct_queue)))
        {
            std::cerr << "error: failed to create a D3D12 direct queue" << std::endl;
            delete p;
            return nullptr;
        }

        commandqueue_desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;

        if (!SUCCEEDED(p->device->CreateCommandQueue(&commandqueue_desc, __uuidof(ID3D12CommandQueue), (void**)&p->d3d_compute_queue)))
        {
            std::cerr << "error: failed to create a D3D12 compute queue" << std::endl;
            delete p;
            return nullptr;
        }

        commandqueue_desc.Type = D3D12_COMMAND_LIST_TYPE_COPY;

        if (!SUCCEEDED(p->device->CreateCommandQueue(&commandqueue_desc, __uuidof(ID3D12CommandQueue), (void**)&p->d3d_copy_queue)))
        {
            std::cerr << "error: failed to create a D3D12 copy queue" << std::endl;
            delete p;
            return nullptr;
        }

        active_instance = p;
        return p;
    }

    void WaitForIdle()
    {
        if (!device)
            return;

        for (auto* queue : { d3d_direct_queue.Get(), d3d_compute_queue.Get(), d3d_copy_queue.Get() })
        {
            if (!queue)
                continue;

            ComPtr<ID3D12Fence> fence;
            if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
            {
                std::cerr << "error: failed to create a D3D12 idle fence" << std::endl;
                continue;
            }
            if (FAILED(queue->Signal(fence.Get(), 1)))
            {
                std::cerr << "error: failed to signal a D3D12 idle fence" << std::endl;
                continue;
            }
            if (FAILED(fence->SetEventOnCompletion(1, nullptr)))
                std::cerr << "error: failed to wait for a D3D12 idle fence" << std::endl;
        }
    }

    ~D3D12ContextInfo()
    {
        // Failed initialization has not submitted any GPU work. Do not create
        // fences while releasing a partially constructed device/queue set.
        if (active_instance == this)
            WaitForIdle();
        d3d_direct_queue = nullptr;
        d3d_compute_queue = nullptr;
        d3d_copy_queue = nullptr;
        device = nullptr;
        adapter = nullptr;
        factory = nullptr;

        if (active_instance == this)
            active_instance = nullptr;
    }

    static D3D12ContextInfo* GetActiveInstance() { return active_instance; }

    private:
        D3D12ContextInfo() {}

        static D3D12ContextInfo* active_instance;
};
D3D12ContextInfo* D3D12ContextInfo::active_instance = nullptr;
}
