// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once

#include "nvigi_struct.h"

namespace nvigi
{

//! Common event kinds emitted by IPerformanceTelemetry.
//!
//! Plugins may define their own additional kinds; they must pick values that do not
//! collide with the ones reserved here.
enum class PerformanceEventKind : uint32_t
{
    eInstanceCreated   = 0,
    eInstanceDestroyed = 1,
    eInferenceBegin    = 2,
    eInferenceEnd      = 3,
    eFirstToken        = 4,
    eIntervalReport    = 5,
};

//! Base struct delivered to every PFun_nvigiPerformanceCallback invocation.
//!
//! Plugin-specific payload chains via BaseStructure.next; receivers use findStruct<T>()
//! to locate payloads of interest. Payload structs are declared by the owning plugin
//! in its own public header (e.g. GPTPerformanceData in <nvigi_gpt.h>), so 3rd-party
//! plugins can ship telemetry payloads without touching this file.
//!
//! The event pointer and all chained structures are valid ONLY for the duration of the
//! callback. Receivers MUST copy any data they want to retain.
//!
//! {B7E8C5A2-3F4D-4E6B-9C12-7A8B9D5E4F10}
struct alignas(8) PerformanceEvent {
    PerformanceEvent() {};
    NVIGI_UID(UID({ 0xb7e8c5a2, 0x3f4d, 0x4e6b,{ 0x9c, 0x12, 0x7a, 0x8b, 0x9d, 0x5e, 0x4f, 0x10 } }), kStructVersion1)

    uint64_t qpcTicks{};             // emit-time timestamp. Windows: raw QueryPerformanceCounter ticks.
                                     // Other platforms: steady_clock nanoseconds. Monotonic; for ordering
                                     // events and measuring intervals within a process.
    uint64_t qpcFrequency{};         // ticks per second: QueryPerformanceFrequency on Windows,
                                     // 1'000'000'000 (ns) elsewhere. seconds = qpcTicks / qpcFrequency.
    PluginID pluginId{};             // emitter
    const void* instanceHandle{};    // opaque InferenceInstance*, for correlation; null for non-instance events
    uint32_t eventKind{};            // PerformanceEventKind; plugins may define their own non-colliding values
    const char* eventName{};         // optional, plugin-defined, ASCII; valid only for the callback

    //! v2+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(PerformanceEvent)

using PFun_nvigiPerformanceCallback = void(const PerformanceEvent* event, void* userData);
using PerformanceCallbackHandle = uint64_t;

//! Shared interface, obtained per-plugin via nvigiGetInterface(pluginId, &iperf).
//!
//! Callback contract:
//!   * Invoked on whatever thread emitted the event (commonly an inference worker thread).
//!   * The receiver MUST return promptly.
//!   * Do NOT re-enter the emitting plugin from inside the callback.
//!   * The event pointer (and any chained payload) is valid only for the duration of the call.
//!
//! Thread-safety: registerCallback/unregisterCallback are safe to call from any thread,
//! including concurrently with emit.
//!
//! Important lifetime note: unregisterCallback prevents future emit snapshots from
//! including the callback, but it does not wait for callbacks already snapshotted by
//! a concurrent emit to finish. The callback function and userData must remain valid
//! until the caller has externally guaranteed no in-flight callback can still reference
//! them.
//!
//! {3F2A6B19-8E47-4D9C-A532-1B6F4C7E8D90}
struct alignas(8) IPerformanceTelemetry {
    IPerformanceTelemetry() {};
    NVIGI_UID(UID({ 0x3f2a6b19, 0x8e47, 0x4d9c,{ 0xa5, 0x32, 0x1b, 0x6f, 0x4c, 0x7e, 0x8d, 0x90 } }), kStructVersion1)

    Result(*registerCallback)(PFun_nvigiPerformanceCallback* cb, void* userData, PerformanceCallbackHandle* outHandle) {};
    Result(*unregisterCallback)(PerformanceCallbackHandle handle) {};

    //! v2+ members go here, remember to update the kStructVersionN in the above NVIGI_UID macro!
};

NVIGI_VALIDATE_STRUCT(IPerformanceTelemetry)

} // namespace nvigi
