# Release Notes

## 1.8.0 Release
NEW FEATURES AND BEHAVIOR/INTERFACE CHANGES:
- Support for Parakeet model in NVIGI ASR plugin
- Single Visual Studio solution for x64 and arm64 target platforms
- Native support for stable diffusion plugin and sample in Windows on ARM.
- Enabling GPT 6 Luna via the GPT cloud plugin.
- CUDA occupancy knobs in Vulkan graphics using the public extension
- (Preview) new, more robust model downloading script.

MAINTENANCE/BUG FIXES:
- Updates to whispercpp and llamacpp
- Fixed crash in multi-GPU scenarios
- Moving both x64 and arm64 builds to CUDA 13.4
- Fix to 3D sample UI to handle Chinese characters
>KNOWN ISSUES:
>- Windows on ARM: native ARM64 and x64-on-ARM emulation: SD sample Debug builds. The Stable Diffusion 3D sample may fail at CreateDXGIFactory2 when using D3D12 rendering in a Debug build on ARM64 systems, including x64 builds running under emulation. To work around this, change instanceParams.enableDebugRuntime = true; to instanceParams.enableDebugRuntime = false; in source/samples/nvigi.3d.sd/src/nvigi/SDContextRuntime.cpp, then rebuild. This disables DXGI debug support while retaining the Debug build configuration.
>- GPT Vulkan backend on Blackwell, Windows: Model loading may trigger a GPU context-switch timeout, Vulkan device loss, and application termination when using Vulkan rendering and Vulkan GPT inference together. Observed on N1X and x64 systems with 620+, and will be fixed in a future driver update.
>- GPT CUDA backend on Windows on ARM, native ARM64 and x64 emulation: Model loading may hang indefinitely when CUDA in Graphics (CiG) is enabled. Disabling CiG avoids the hang in our tests. This will be fixed with a future driver update.

## 1.7.0 Release
>NEW FEATURES AND BEHAVIOR/INTERFACE CHANGES:
>- RTX Spark Developer Preview: This release introduces support for the RTX Spark and Windows on ARM.  Information on building and running on the platform can be found in the [Building and Debugging](BuildingAndDebugging.md) document.  As this is a Developer Preview, some functionality may be limited and this will be noted in documentation, including this file.
>- The RTX Spark Developer Preview does not support CiG - the 3D Samples currently disable CiG on Spark, and application developers should not enable CiG in their applications on Spark. Updates to the Spark driver and NVIGI SDK will be released later to enable CiG. Enabling CiG on the initial release may lead to application crashes.
>- WoA: Windows on ARM is now a supported/tested platform for NVIGI.  The SDK and samples have been tested on both native ARM64 and x64-on-ARM emulation.
>-- We have added the ARM64 target build platform to NVIGI.  The addition of ARM64 as a platform means passing platform-related arguments for many scripts such as `setup.bat`.  The documentation has been updated accordingly, esp.
>- TTS Upgrades: NVIGI has replaced ASqFlow TTS with Chatterbox TTS - it is extremely powerful.  The new plugin is `nvigi.plugin.tts.chatterbox-ggml.[backend]` and its header is `nvigi_tts_chatterbox.h`
>- Stable Diffusion: On x64, we now support a new Stable Diffusion-based image generation plugin.  Along with the plugin, we have added a new 3D Sample that shows how Stable Diffusion can be used for texture generation and replacement in applications
>- Cloud GPT: Those using cloud GPT should note changes to supported endpoints in the samples and data tree
>- AI Pipeline: The AI Pipeline (AIP) plugin has been removed as it did not provide performance benefits over individual plugins and limited flexibility
>- Running Debug Builds: Debug builds depend on Debug DLLs that cannot be included with the release and must be obtained through Visual Studio and the Windows SDK.  See [Debug Build Dependencies](BuildingAndDebugging.md#debug-build-dependencies) for information on the steps required to enable Debug builds to run.
>KNOWN ISSUES:
>- Windows on ARM: native ARM64 and x64-on-ARM emulation: There is a known crash when using the Vulkan backend for GGML plugin with QWEN 3.5 (and possibly other models) along with a large prompt.  This reproduces in llama.cpp itself outside of NVIGI, and will be fixed with an upcoming driver update.
>- Windows on ARM: native ARM64 and x64-on-ARM emulation: There is a known hang in GPT CUDA on WoA when using embedded JSON with CiG.  This is being tracked, but applications using embedded JSON or custom loaders should disable CiG on WoA until this is resolved.
>- ASR on Ampere: Known crash when using CIG. Disable CIG for the time being. Fix to follow in next release.
>- The NVIGI 1.7.0 RTX Spark Developer Preview:
>-- Does NOT support building for the ARM64 target the **core libraries** or the **plugins themselves** from the full source posted to GitHub.
>-- DOES still support building the entire SDK (inc. core and plugins) x64 target from GitHub source
>-- DOES support building the samples provided with the binary releases from the source in the release packs for either platform.
>-- An upcoming full release for RTX Spark will add support for building the entire SDK including core libraries and the plugins themselves for ARM64 target from source.

## 1.6.0 Release
- As of 1.6.0, the 3D Sample has been modified to use one GPU inference API per launch, which better matches what apps use and has fewer cross-API stability issues.  The sample now supports a command-line argument to select which GPU inference backend to use (CUDA or the current rendering API, D3D12/Vulkan) for the GGML-based plugins.  The sample will default to the 3D APIs if no argument is provided.
- The 1.6.0 release replaces the ASqFlow (Riva Magpie-TTS-Flow) TTS plugin with the new **Chatterbox** TTS plugin, shipping the Turbo (English) and Multilingual (23-language) models on the CUDA, Vulkan and D3D12 backends. The ASqFlow plugin, its models and its programming guide have been removed.
- The Chatterbox GGML plugin and model namespace is `nvigi.plugin.tts.chatterbox-ggml`; backend DLLs append `.cuda`, `.vk` or `.d3d12`.

## 1.5.0 Release
- New code agent sample
- New modern C++ code samples
- New custom plugin creation tutorial
- Performance improvements
>KNOWN ISSUES:
>- The NVIGI core unit tests (`nvigi.tests.exe`) currently does not support AMD hardware; this will be fixed in a future release.
>- The NVIGI SDK's [Function Call sample](SamplesFcall.md) may hang at first inference when built from source while using older compiler components; this will be fixed in a future release.
>- In detailed testing of the [3D Sample](Samples3D.md) in Vulkan rendering with the ASR GGML Vulkan backend, we have found an intermittent crash in (only) the first inference on RTX4090.  When run in a Vulkan-based 3D application, we recommend using the GGML CUDA ASR backend, rather than the GGML VK ASR backend with this release.  We are currently investigating this issue.

## 1.4.0 Release
- New models supported: Nemotron Nano 9B v2, Qwen3 0.6B, Qwen3 4B, Qwen3 8B
- Performance improvements
- Documentation improvements

## 1.3.0 Release
- This release of NVIGI includes a significant upgrade to how the SDK pack is laid out and organized.  The Plugin SDK is now the top-level directory, and the existing 3D Sample has now been moved into the same directory tree and build solution as all of the command-line samples.  This simplifies the build, run and debugging workflow for the 3D sample, making it a first-class citizen of the SDK.

## 1.2.0 Release
- We are investigating a potential issue on some configurations where the 3D Sample can crash the first time a model is loaded. If you hit this problem, please reboot and rerun the sample.
- The models for the Riva Magpie Flow TTS plugins are shipped in the pack itself; we expect that in future releases, the models will be downloadable via the `download_data.bat` script.
- The previous ASquaredFlow TTS model has been updated and is now known as "Riva Magpie-TTS-Flow".  The plugin itself retains the original name to avoid problems for existing applications.  However, the new model must be used, as the ones shipped with the 1.1.1 release are no longer compatible with the updated plugin.
- This release adds Vulkan and D3D12 GGML backend plugins for ASR and GPT; they are experimental and not intended for production use.  They allow GPU GPT and ASR on general GPU architectures/vendors.
- This release adds Vulkan support to the 3D Sample via the `-vk` command-line option; it is experimental and not intended for production use.  It allows the sample to run on general GPU architectures/vendors.
- The D3D12 GGML plugins (ASR and GPT) are not currently rebuildable from source.  They are available precompiled in the `nvigi_pack` only.  Source builds required the DLLs to be copied from a binary pack.
- This release adds a GGML-based ASquaredFlow TTS plugin for running Riva Magpie-TTS-Flow on GGML.  This plugin required the renaming of the existing TRT-based ASquaredFlow plugin (was `nvigi.plugin.tts.asqflow.trt.dll`) to `nvigi.plugin.tts.asqflow-trt.dll`.  Note this when copying the DLLs, especially if a 1.1.1 release was in use prior to this release.  Delete any old `nvigi.plugin.tts.asqflow.trt.dll` files before copying the new DLLs.

## 1.1.1 Release
- This release is intended to add the AsqFlow TTS plugin.
- Currently, AsqFlow TTS plugin is not compatible with CiG on Blackwell architecture. This issue will be resolved in the next release.
