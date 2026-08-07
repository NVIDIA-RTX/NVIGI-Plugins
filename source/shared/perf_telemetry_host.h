// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
// PerfTelemetryHost - a reference implementation of the callback registry behind
// nvigi::IPerformanceTelemetry. The interface contract lives in nvigi_perf.h (the
// registerCallback/unregisterCallback function pointers + the PerformanceEvent format);
// this class is just one convenient way to back them. It is OPTIONAL: plugins are not
// required to use it and may supply their own registry / dispatch however they like.
// Plugin authors who do use it create a file-scope
// PerfTelemetryHost, wire it to the IPerformanceTelemetry function pointers, and call
// emit() at the points they want to surface telemetry.

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#include "nvigi_perf.h"

namespace nvigi
{

class PerfTelemetryHost
{
public:
    Result registerCallback(PFun_nvigiPerformanceCallback* fn, void* userData, PerformanceCallbackHandle* outHandle)
    {
        if (!fn || !outHandle) return kResultInvalidParameter;
        const PerformanceCallbackHandle handle = m_nextHandle.fetch_add(1, std::memory_order_relaxed);
        {
            std::unique_lock<std::shared_mutex> lk(m_mtx);
            m_callbacks.push_back(Entry{ handle, fn, userData });
        }
        *outHandle = handle;
        return kResultOk;
    }

    Result unregisterCallback(PerformanceCallbackHandle handle)
    {
        std::unique_lock<std::shared_mutex> lk(m_mtx);
        for (auto it = m_callbacks.begin(); it != m_callbacks.end(); ++it)
        {
            if (it->handle == handle)
            {
                m_callbacks.erase(it);
                return kResultOk;
            }
        }
        return kResultInvalidParameter;
    }

    //! Snapshot the callback list and dispatch. Snapshot-copying under shared lock keeps
    //! emit() reentrant-safe: callback unregister mid-dispatch can't deadlock, concurrent
    //! register/unregister can't race the dispatch, and we never hold the lock across the
    //! user callback (so the callback can't deadlock with re-registration). This also
    //! means unregisterCallback is not a quiescing barrier: callbacks already copied into
    //! a concurrent emit snapshot may still run after unregisterCallback returns.
    void emit(const PerformanceEvent& base)
    {
        std::vector<Entry> snapshot;
        {
            std::shared_lock<std::shared_mutex> lk(m_mtx);
            if (m_callbacks.empty()) return;
            snapshot = m_callbacks;
        }
        for (const auto& e : snapshot)
        {
            e.fn(&base, e.userData);
        }
    }

    //! Convenience: fills timestamps + identity then dispatches. Use this when the call
    //! site has no chained payload.
    void emit(PerformanceEventKind kind, const void* instanceHandle, const PluginID& pluginId, const char* eventName = nullptr)
    {
        PerformanceEvent ev{};
        fillTimestamps(ev);
        ev.pluginId = pluginId;
        ev.instanceHandle = instanceHandle;
        ev.eventKind = static_cast<uint32_t>(kind);
        ev.eventName = eventName;
        emit(ev);
    }

    //! Current tick on the telemetry clock: QueryPerformanceCounter on Windows, steady_clock
    //! nanoseconds elsewhere. A plugin that records its own start tick (e.g.
    //! GPTPerformanceData::qpcStartTicks) should source it here so it shares a domain with
    //! PerformanceEvent::qpcTicks and the (emit - start) subtraction is meaningful on every platform.
    static uint64_t nowTicks()
    {
#ifdef _WIN32
        LARGE_INTEGER counter{};
        QueryPerformanceCounter(&counter);
        return static_cast<uint64_t>(counter.QuadPart);
#else
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
#endif
    }

    //! Ticks-per-second for nowTicks(): QueryPerformanceFrequency on Windows, 1e9 (ns) elsewhere.
    //! seconds = ticks / frequency.
    static uint64_t tickFrequency()
    {
#ifdef _WIN32
        LARGE_INTEGER freq{};
        QueryPerformanceFrequency(&freq);
        return static_cast<uint64_t>(freq.QuadPart);
#else
        return 1'000'000'000ULL;
#endif
    }

    //! Fill qpcTicks / qpcFrequency on the supplied event. Call this once at the emit
    //! site after building the event + chained payload.
    static void fillTimestamps(PerformanceEvent& ev)
    {
        ev.qpcTicks = nowTicks();
        ev.qpcFrequency = tickFrequency();
    }

private:
    struct Entry
    {
        PerformanceCallbackHandle handle{};
        PFun_nvigiPerformanceCallback* fn{};
        void* userData{};
    };

    mutable std::shared_mutex m_mtx;
    std::vector<Entry> m_callbacks;
    std::atomic<uint64_t> m_nextHandle{ 1 };
};

} // namespace nvigi
