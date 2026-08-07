# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
import torch
import argparse
import sys
import os
import json
import base64
import numpy as np
import traceback
from pathlib import Path
from huggingface_hub import login as hf_login
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)
SUPPORTED_LANGUAGE_CODES = [
    'ar', 'da', 'de', 'el', 'en', 'es', 'fi', 'fr', 'he', 'hi', 'it', 'ja',
    'ko', 'ms', 'nl', 'no', 'pl', 'pt', 'ru', 'sv', 'sw', 'tr', 'zh'
]


# Set up argument parser
parser = argparse.ArgumentParser(
    description='Load ChatterboxTTS model and extract self.conds',
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog='''
Examples:
  # Extract built-in conditionals (turbo model, default)
  python get_voice_embeddings.py
  
  # Prepare conditionals from a custom audio file
  python get_voice_embeddings.py --wav path/to/audio.wav
  
  # Prepare conditionals for the base model
  python get_voice_embeddings.py --wav path/to/audio.wav --model-type base
  
  # Prepare conditionals for the multilingual model
  python get_voice_embeddings.py --wav path/to/audio.wav --model-type multilingual --default-language fr
  
  # Prepare conditionals with custom exaggeration
  python get_voice_embeddings.py --wav path/to/audio.wav --exaggeration 0.8
  
  # Use Hugging Face token for model download
  python get_voice_embeddings.py --wav audio.wav --hf-token YOUR_TOKEN
  
  # Or set HF_TOKEN environment variable
  set HF_TOKEN=YOUR_TOKEN
  python get_voice_embeddings.py --wav audio.wav
  
  # Dump embeddings to JSON file
  python get_voice_embeddings.py --wav audio.wav --dump-json embeddings.json
    '''
)
parser.add_argument(
    '--wav',
    type=str,
    help='Path to WAV file to prepare conditionals from'
)
parser.add_argument(
    '--model-type',
    type=str,
    choices=['turbo', 'base', 'multilingual'],
    default='turbo',
    help='Model type to generate embeddings for (default: turbo)'
)
parser.add_argument(
    '--default-language',
    type=str,
    choices=SUPPORTED_LANGUAGE_CODES,
    help='Preferred ISO language code to store in a multilingual speaker JSON'
)
parser.add_argument(
    '--exaggeration',
    type=float,
    default=0.5,
    help='Emotion exaggeration value (default: 0.5)'
)
parser.add_argument(
    '--dump-json',
    type=str,
    help='Path to save embeddings as JSON (e.g., embeddings.json)'
)
parser.add_argument(
    '--hf-token',
    type=str,
    help='Hugging Face token for model download (or set HF_TOKEN env var)'
)
parser.add_argument(
    '--debug',
    action='store_true',
    help='Re-raise the original Hugging Face / model-load exception with full traceback'
)

args = parser.parse_args()
if args.default_language and args.model_type != 'multilingual':
    parser.error('--default-language is only valid with --model-type multilingual')



def tensor_to_dict(tensor, preserve_dtype=False):
    """Convert a PyTorch tensor to a dictionary with shape, dtype, and base64-encoded data."""
    # Convert to numpy
    numpy_array = tensor.detach().cpu().numpy()
    
    # Get dtype string
    dtype_str = str(numpy_array.dtype)
    
    # Convert to float32 unless preserve_dtype is True
    if not preserve_dtype and numpy_array.dtype != np.float32:
        numpy_array = numpy_array.astype(np.float32)
        dtype_str = "float32"
    
    # Convert to bytes and encode to base64
    bytes_data = numpy_array.tobytes()
    base64_str = base64.b64encode(bytes_data).decode('utf-8')
    
    return {
        "shape": list(numpy_array.shape),
        "dtype": dtype_str,
        "bin_data": base64_str
    }

# Automatically detect the best available device.
#
# torch.cuda.is_available() only tells us "a CUDA driver and a CUDA-visible GPU
# exist" -- it returns True even when the installed torch wheel was built
# without kernels for the GPU's compute capability (e.g. RTX 50-series Blackwell
# sm_120 on a torch==2.6.0+cu124 wheel). The first real CUDA op would then
# crash with "CUDA error: no kernel image is available for execution on the
# device".
#
# Comparing the device's sm against torch.cuda.get_arch_list() is not enough on
# its own: CUDA cubins are forward-compatible *within the same major version*
# (e.g. an sm_86 cubin runs unchanged on sm_87 / sm_89), and PTX is JIT-
# compiled forward across many SMs. The accurate test is to actually run a
# trivial op and let the runtime decide; that mirrors exactly what the wheel
# does at first kernel launch.
#
# Background: torch >= 2.7 with the cu128 wheels is the first combination that
# ships sm_120 kernels. chatterbox-tts==0.1.7 hard-pins torch==2.6.0, so we
# can't simply bump the wheel here -- CPU fallback is the safe default and the
# warning text tells the user how to opt in to a Blackwell-capable build
# manually.
def select_device():
    if torch.cuda.is_available():
        try:
            # Tiny op that forces kernel selection + launch. If the wheel has
            # no compatible kernels for this GPU, this raises
            # `RuntimeError: CUDA error: no kernel image is available...`
            # which is exactly the failure mode we want to catch up-front.
            probe = torch.zeros(1, device="cuda") + 1
            torch.cuda.synchronize()
            del probe
            return "cuda"
        except RuntimeError as e:
            cap = torch.cuda.get_device_capability(0)
            sm = f"sm_{cap[0]}{cap[1]}"
            gpu_name = torch.cuda.get_device_name(0)
            arch_list = torch.cuda.get_arch_list()
            print()
            print("[device] WARNING: GPU is visible to CUDA but this torch build")
            print("         has no kernels for it. Falling back to CPU to avoid a")
            print("         'no kernel image is available' crash mid-inference.")
            print(f"         gpu     : {gpu_name} ({sm})")
            print(f"         torch   : {torch.__version__}")
            print(f"         arches  : {arch_list}")
            print(f"         error   : {type(e).__name__}: {e}")
            print(f"         fix     : install a torch wheel that includes {sm}.")
            print( "                   For RTX 50-series / Blackwell (sm_120), use the")
            print( "                   cu128 wheels with torch >= 2.7, e.g.:")
            print( "                     pip install --pre torch torchaudio \\")
            print( "                       --index-url https://download.pytorch.org/whl/nightly/cu128")
            print( "                   Note: chatterbox-tts==0.1.7 hard-pins torch==2.6.0,")
            print( "                   so install chatterbox-tts with --no-deps if you bump.")
            print( "         impact  : extraction will be roughly 10x slower on CPU")
            print( "                   (~10-14 s per WAV vs ~1-2 s on a supported GPU).")
            print()
            return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

device = select_device()
print(f"Using device: {device}")

# Handle Hugging Face authentication.
# Print the token source explicitly so CI / agents can see which credential
# is being used (and so a stale ~/.cache/huggingface/token can't masquerade
# as a successful auth when --hf-token / HF_TOKEN are missing).
if args.hf_token:
    hf_token = args.hf_token
    token_source = "--hf-token argument"
elif os.environ.get('HF_TOKEN'):
    hf_token = os.environ['HF_TOKEN']
    token_source = "HF_TOKEN environment variable"
elif os.environ.get('HUGGING_FACE_HUB_TOKEN'):
    hf_token = os.environ['HUGGING_FACE_HUB_TOKEN']
    token_source = "HUGGING_FACE_HUB_TOKEN environment variable"
else:
    hf_token = None
    cached_token_path = Path.home() / ".cache" / "huggingface" / "token"
    if cached_token_path.exists():
        token_source = (
            f"cached token at {cached_token_path} "
            "(WARNING: pass --hf-token or set HF_TOKEN to be explicit)"
        )
    else:
        token_source = "none (public-only access)"

print(f"[hf-token] source: {token_source}")
if hf_token:
    print("[hf-token] logging in to Hugging Face...")
    # hf_login() can fail with a 401 for a malformed/revoked token before we
    # ever reach from_pretrained(), so we mirror the actionable error handler
    # used for the model load itself rather than letting the raw
    # huggingface_hub traceback bubble up.
    try:
        hf_login(token=hf_token)
    except Exception as e:
        print()
        print("ERROR: Hugging Face login failed before any model download was attempted.")
        print(f"  reason  : {type(e).__name__}: {e}")
        print(f"  token   : {token_source}")
        print( "  fix     : verify the token is valid and not revoked at")
        print( "            https://huggingface.co/settings/tokens, then re-run")
        print( "            with --hf-token or set HF_TOKEN. Tokens must start")
        print( "            with 'hf_' and grant access to the chatterbox repo.")
        if args.debug:
            print()
            traceback.print_exc()
        else:
            print( "  (re-run with --debug for the full traceback)")
        sys.exit(2)

# Load the appropriate model based on --model-type. The from_pretrained()
# calls reach Hugging Face for the model weights on first use, so we wrap
# them in a single try/except that turns the deeply-nested huggingface_hub
# tracebacks into a one-line, actionable error.
try:
    if args.model_type == 'turbo':
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        print("Loading ChatterboxTTS Turbo model...")
        model = ChatterboxTurboTTS.from_pretrained(device=device)
    elif args.model_type == 'multilingual':
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        print("Loading ChatterboxTTS Multilingual model...")
        model = ChatterboxMultilingualTTS.from_pretrained(device=device)
    else:
        from chatterbox.tts import ChatterboxTTS
        print("Loading ChatterboxTTS Base model...")
        model = ChatterboxTTS.from_pretrained(device=device)
except (RepositoryNotFoundError, GatedRepoError, HfHubHTTPError) as e:
    print()
    print(f"ERROR: Hugging Face authentication or access failed.")
    print(f"  reason  : {type(e).__name__}: {e}")
    print(f"  token   : {token_source}")
    print(f"  fix     : run 'huggingface-cli login' or pass --hf-token / set HF_TOKEN")
    print(f"            with a token that has access to the chatterbox model repo.")
    print(f"            Get a token at https://huggingface.co/settings/tokens")
    if args.debug:
        print()
        traceback.print_exc()
    else:
        print(f"  (re-run with --debug for the full traceback)")
    sys.exit(2)

# Prepare conditionals from WAV file if provided
if args.wav:
    wav_path = Path(args.wav)
    if not wav_path.exists():
        print(f"Error: WAV file not found: {args.wav}")
        sys.exit(1)
    
    print(f"\nPreparing conditionals from {args.wav}...")
    print(f"Exaggeration: {args.exaggeration}")
    model.prepare_conditionals(str(wav_path), exaggeration=args.exaggeration)
    print("[OK] Custom conditionals prepared successfully!")

# Extract self.conds from the model
conds = model.conds

if conds is not None:
    print("\n" + "="*60)
    print("Successfully extracted self.conds!")
    print("="*60)
    print(f"Type: {type(conds)}")
    print(f"\nConditionals structure:")
    print(f"  - t3 (T3Cond): {type(conds.t3)}")
    print(f"  - gen (dict): {type(conds.gen)}")
    
    # Display T3 conditionals (raw)
    print(f"\n{'='*60}")
    print("T3 Conditionals (Raw):")
    print("="*60)
    if conds.t3.speaker_emb is not None:
        print(f"  - speaker_emb shape: {conds.t3.speaker_emb.shape}")
    if conds.t3.clap_emb is not None:
        print(f"  - clap_emb shape: {conds.t3.clap_emb.shape}")
    if conds.t3.cond_prompt_speech_tokens is not None:
        print(f"  - cond_prompt_speech_tokens shape: {conds.t3.cond_prompt_speech_tokens.shape}")
    if conds.t3.cond_prompt_speech_emb is not None:
        print(f"  - cond_prompt_speech_emb shape: {conds.t3.cond_prompt_speech_emb.shape}")
    if conds.t3.emotion_adv is not None:
        print(f"  - emotion_adv shape: {conds.t3.emotion_adv.shape}")
        print(f"  - emotion_adv value: {conds.t3.emotion_adv.item()}")
    
    # Pre-process T3 conditionals to get cond_emb
    print(f"\n{'='*60}")
    print("Pre-processing T3 Conditionals...")
    print("="*60)
    with torch.inference_mode():
        cond_emb = model.t3.prepare_conditioning(conds.t3)
    
    print(f"[OK] Successfully generated cond_emb!")
    print(f"  - cond_emb shape: {cond_emb.shape}")
    print(f"  - cond_emb dtype: {cond_emb.dtype}")
    print(f"  - cond_emb device: {cond_emb.device}")
    print(f"  - cond_emb mean: {cond_emb.mean().item():.6f}")
    print(f"  - cond_emb std: {cond_emb.std().item():.6f}")
    print(f"  - cond_emb min: {cond_emb.min().item():.6f}")
    print(f"  - cond_emb max: {cond_emb.max().item():.6f}")
    
    # Display S3Gen conditionals
    print(f"\n{'='*60}")
    print("S3Gen Conditionals (gen dict):")
    print("="*60)
    for key in conds.gen.keys():
        value = conds.gen[key]
        if torch.is_tensor(value):
            print(f"  - {key}: tensor with shape {value.shape}")
        else:
            print(f"  - {key}: {type(value).__name__}")
    
    # Save files if requested
    print(f"\n{'='*60}")
    
    if args.dump_json:
        save_path = Path(args.dump_json)
        
        # Prepare JSON data with embeddings in the specified structure.
        # The "model_type" tag is read by the C++ plugin to validate that a
        # speaker JSON is being used with the model that produced it. Mixing
        # turbo embeddings with a multilingual runtime (or vice versa) compiles
        # cleanly but produces silent / garbled audio.
        embeddings_data = {
            "model_type": args.model_type,
        }
        if args.default_language:
            embeddings_data["default_language"] = args.default_language

        
        # Add cond_emb
        embeddings_data["cond_emb"] = tensor_to_dict(cond_emb)
        
        # Add S3Gen conditionals if they exist
        if 'prompt_token' in conds.gen and conds.gen['prompt_token'] is not None:
            embeddings_data["prompt_token"] = tensor_to_dict(conds.gen['prompt_token'], preserve_dtype=True)
        
        if 'prompt_feat' in conds.gen and conds.gen['prompt_feat'] is not None:
            embeddings_data["prompt_feat"] = tensor_to_dict(conds.gen['prompt_feat'])
        
        if 'embedding' in conds.gen and conds.gen['embedding'] is not None:
            embeddings_data["embedding"] = tensor_to_dict(conds.gen['embedding'])
        
        # Save to JSON file
        with open(save_path, 'w') as f:
            json.dump(embeddings_data, f, indent=2)
        
        print(f"[OK] Saved embeddings to JSON: {save_path}")
        print(f"  Model type: {args.model_type}")
        if args.default_language:
            print(f"  Default language: {args.default_language}")
        print(f"  Exported vectors: {', '.join(embeddings_data.keys())}")
    else:
        print("Summary:")
        print("="*60)
        print("[OK] Extracted conditionals from model")
        print("[OK] Pre-processed T3 conditionals to cond_emb")
        print("\nTo save outputs, use:")
        print("  --dump-json <path>      : Dump embeddings to JSON file")
    
else:
    print("\nNo conditionals found in the model.")
    print("Run the script with --wav argument to prepare conditionals from an audio file:")
    print("  python get_voice_embeddings.py --wav path/to/audio.wav")

