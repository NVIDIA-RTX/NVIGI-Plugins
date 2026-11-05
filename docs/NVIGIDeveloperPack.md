# Top-Level Items

## Models (A.K.A. Model Data)


### Getting Models

In order to avoid making the prebuilt binary release pack very large, the pack does not include any model data files.  Models for NVIGI fall into one of a few categories
- **Cloud models**; these consist only of a configuration JSON file.  These are shipped with this pack under `nvigi.models/<plugin name>/{model GUID}`
- **SDK Pack-included, public models**; these consist of a configuration JSON file and pre-downloaded model files, zipped into the `nvigi_pack` itself.  These are shipped in this pack under `nvigi.models/<plugin name>/{model GUID}`.  The model files are ready to use without any further download steps, but do make the pack larger.
- **Manually-downloadable, public models**; these consist of a configuration JSON file and a Windows batch file `download.bat`.  These are shipped in this pack under `nvigi.models/<plugin name>/{model GUID}`, and the `download.bat` can be double-clicked to use `curl` to download the model without any form of authentication.  In some cases, the batch file will also extract the required files from zip, if the downloaded file is a zipfile.  Depending upon the security settings on the local system, Windows may ask for confirmation when running the batch file.
- **Manually-downloadable, licensed models**; these consist of a configuration JSON file and a README file with information on how to download the model.  However, these models require authentication via an NVIDIA Developer Relations representative.

### Cloud Models

The following cloud model card is provided as an example of using the cloud plugin with an external, OpenAI-compatible service:

| Plugin | Model Name | GUID | URL |
| ------ | ---------- | ---- | --- |
| nvigi.plugin.gpt.cloud.rest | gpt-6-luna | 19414A39-25F7-2A2B-DDBA-29066581A669 | https://api.openai.com/v1/chat/completions |

> NOTE: This card is an untested example. It requires your own OpenAI API key, and the model name and supported request parameters may change on the provider's side.

### SDK Pack-included, Public Models

| Plugin | Model Name | GUID | Source |
| ------ | ---------- | ---- | ------ |
| nvigi.plugin.tts.chatterbox-ggml | Chatterbox Turbo (English) | 019BD494-0D97-7223-B9D5-C9286933B8B7 | Model in pack |
| | Chatterbox Multilingual (23 langs) | A60EB5CF-9551-4B86-865B-CDC3CDBE61C4 | Model in pack |

### Manually-Downloadable, Public Models

| Plugin | Model Name | GUID | Source |
| ------ | ---------- | ---- | ------ |
| nvigi.plugin.asr.ggml.* | Whisper Small | 5CAD3A03-1272-4D43-9F3D-655417526170 | [Model Page](https://huggingface.co/ggerganov/whisper.cpp) |
| nvigi.plugin.embed.ggml.* | E5 Large Unsupervised | 5D458A64-C62E-4A9C-9086-2ADBF6B241C7 | [Model Page](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nvigisdk/models/e5-large-unsupervised) |
| nvigi.plugin.gpt.ggml.* | Llama3.2 3b Instruct | 01F43B70-CE23-42CA-9606-74E80C5ED0B6 | [Model Page](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) |
| | Nemotron Mini 4B | 8E31808B-C182-4016-9ED8-64804FF5B40D | [Model Page](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ucs-ms/resources/nemotron-mini-4b-instruct) |
| | Nemotron Nano 9B v2 | 83B2E4EA-ED1B-4A42-9184-A5550F0ECDD2 | [Model Page](https://catalog.ngc.nvidia.com/orgs/nim/teams/nvidia/containers/nvidia-nemotron-nano-9b-v2) |
| | Qwen3 0.6B (Q4) | 545F7EC2-4C29-499B-8FC8-61720DF3C006 | [Model Page](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) |
| | Qwen3 4B (Q4) | 545F7EC2-4C29-499B-8FC8-61720DF3C040 | [Model Page](https://huggingface.co/Qwen/Qwen3-4B-GGUF) |
| | Qwen3 8B (Q4) | 545F7EC2-4C29-499B-8FC8-61720DF3C626 | [Model Page](https://huggingface.co/Qwen/Qwen3-8B-GGUF) |

### Manually-Downloadable, Licensed Models

To gain access to the following models, contact your NVIDIA Developer Relations representative.

| Plugin | Model Name | GUID | Source |
| ------ | ---------- | ---- | ------ |
| nvigi.plugin.gpt.ggml.* | Nemovision 4B Instruct FP16 | 0BAEDD5C-F2CA-49AA-9892-621C40030D12 | [Model Page](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ace/models/nemovision-4b-instruct) |
| | Nemovision 4B Instruct Q4 | 0BAEDD5C-F2CA-49AA-9892-621C40030D13 | [Model Page](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ace/models/nemovision-4b-instruct) |

## Important Documentation in the Developer Pack

The main documentation for using the pack includes:

- [Samples](SamplesBasic.md)
	- The best "starting" doc, as the sample is provided pre-compiled and ready-to-run.  It describes how to run, recompile, and debug in the sample, which shows both speech recognition and LLMs for text interaction.
- `nvigi_core`
	- Detailed documentation on the components of the NVIGI core library, including:
    - [Architecture Guide](nvigi_core/docs/Architecture)
		- Discusses the high-level architecture of the entire SDK, the data flow, etc
    - [GPU Scheduling For AI Guide](nvigi_core/docs/GpuSchedulingForAI)
		- A detailed document on how advanced applications can assist in causing GPU AI work to be best scheduled along with 3D work
    - [Multi-GPU Guide](nvigi_core/docs/RunningOnMultipleGPUs)
		- A detailed document on how advanced applications can select the GPUs to use for AI workloads, and how to run on multiple GPUs with supported plugins.
- [Plugin SDK Guide](Plugins.md)
	- The core documentation for getting started with the details of the AI plguins.  This describes how to run a set of much more minimal samples and how to run the samples in the debugger.
	- Detailed documentation on the components of the SDK plugins, including:
    - [ASR Whisper Plugins Programming Guide](ProgrammingGuideASRWhisper.md)
		- Detailed docs on how to program for the speech recognition plugins
    - [Embedding Plugin Programming Guide](ProgrammingGuideEmbed.md)
		- Detailed documentation on how to program for the Embedding plugins
    - [GPT Plugins Programming Guide](ProgrammingGuideGPT.md)
		- Detailed documentation on how to program for the GPT/LLM plugins
	- [TTS Chatterbox Plugin Programming Guide](ProgrammingGuideTTSChatterbox.md)
		- Detailed documentation on how to program for the Chatterbox TTS plugin (Turbo and Multilingual models)

## Contents of the Developer Pack

These instructions use the following path placeholder, which refers to a location that differs between a binary developer pack and a GitHub source tree:
- `<SDK_PLATFORM>`: the target CPU architecture.  See [Platform Support](BuildingAndDebugging.md#platform-support) for information on supported platforms.

The pack consists of:
- **AI Plugins:** `include` and `bin/<SDK_PLATFORM>/Release`
	- The headers (`include`) and DLLs (`bin/<SDK_PLATFORM>/Release`) that comprise the AI Plugin functionalities such as ASR, GPT, and Embedding.
- **Command-line Samples:** `source/samples` and `bin/<SDK_PLATFORM>/Release`
	- Basic, precompiled command-line samples(basic, fcall, rag, reload) that run a sequence of AI workloads
- **3D Sample:** `source/samples/nvigi.3d` and `bin/<SDK_PLATFORM>/Release`
	- A precompiled, runnable 3D+GUI sample that allows easy experimentation with components of the SDK, including speech input and text input to an LLM
- **Core:** `nvigi_core`
	- The NVIGI Core components, including the headers, libraries and DLLs that make up the main functionality of NVIGI and basic documentation on the core architecture
- **Models:** `data/nvigi.models`
	- AI model configuration files and model data for all supported plugins, organised into three categories as described above: cloud-configured models, SDK-included models (ready to use without additional downloads), and manually-downloadable models.  See the model tables above for the complete listing.
- **Data:** `data/nvigi.test`
	- Basic AI Test Data, including:
		- A WAV file for use as input to speech recognition in the command-line sample
- **Docs:** `docs`
	- Documentation for all of the above components, repackaged and linked from this top-level document.
