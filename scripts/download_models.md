# `download_models.py` — Model Downloader Script

This file documents the download_models.py Python script and the JSON format of the `nvigi.model.config.json` files that it uses to download, extract and verify data files.

## Usage

```
python download_models.py <json_path>|<subtree_path>|<txt_path>
python download_models.py --clean <json_path>|<subtree_path>|<txt_path>
```

The input path can be:
- A single `.json` config file — used directly, regardless of its filename.
- A directory — walked recursively; every `nvigi.model.config.json` found anywhere under it
  (including directly inside it) is processed.
- Any other file (any extension other than `.json`) — treated as a list of paths, one per line
  (blank lines and lines starting with `#` are ignored). Each line can itself be any of the above
  forms, and relative paths are resolved relative to the list file's own directory. A missing
  entry in a list file is logged and skipped; the rest of the list still runs.

`--clean` deletes every file a config's `curl` entries could have produced (downloaded output,
`unzip` outputs, and their generated `_SHA256.txt` sidecars) instead of downloading, so the next
normal run starts fresh. See [Known limitation: `--clean` and whole-archive
unzip](#known-limitation-clean-and-whole-archive-unzip) and [Known limitation: whole-archive unzip
re-extracts every run](#known-limitation-whole-archive-unzip-re-extracts-every-run).

## Prerequisites
The download_models.py script downloads files using the `pycurl` library when it is installed.  If `pycurl` cannot be imported, it falls back to running the `curl` command-line executable, which must then be found on `PATH` (it ships with Windows 10+ and most Linux distributions).  The script exits with an error only if neither is available.  The script also requires the `py7zr` library if any of the models to be downloaded are compressed in `.7z` archives.  These dependencies are enumerated in the `scripts/download_models.requirements.txt` file and it may be used to install them via pip using the following command:
```
pip install -r scripts/download_models.requirements.txt
```

Note that installable versions of pycurl and py7zr may not be available for newer versions of Python.  If you have C++ build tools installed, the install may be able to build the libraries from source.  However, if you encounter errors during building or installation, you may want to use an earlier version of Python.  At this time, installable versions of the dependencies are available for Python 3.13 and earlier.

## Top-level structure

```json
{
  "name": "example-model",
  "model": { "...": "one block, or an array of blocks" }
}
```

- `model` (block or array of blocks) — a JSON doc with no `model` key, or where nothing under it
  eventually contains a `curl` block (see below), is not a downloadable model config: it's logged
  (`Skipping <path>: no downloadable model:file:curl definition found.`) and otherwise ignored.
  This is how docs-only configs, or ones using a hand-run `"command"` string instead of `"curl"`,
  are excluded without being treated as errors.
- Each `model` block has a `file` field (block or array of blocks).
- Each `file` block has a `curl` field (a single block — the thing actually processed).

So the minimum shape the script acts on is `model.file.curl` (or `model[].file.curl`,
`model.file[].curl`, `model[].file[].curl` — any combination of single block / array at the
`model` and `file` levels). Everything outside this path (`name`, `vram`, `notes`, `chat_template`,
etc.) is ignored by the script; put whatever else you need there.

Each resolved `curl` block is one independent unit of work — a config with multiple `model`/`file`
entries downloads them all, and a failure in one doesn't stop the others.

## The `curl` block

```json
"curl": {
  "URL": "https://example.com/model.gguf?download=true",
  "output": "model.gguf",
  "SHA256": "6c1a2b4116...",
  "options": ["-L"],
  "unzip": [ { "...": "see below" } ],
  "delete": ["model.zip"]
}
```

| Field | Required | Default | Notes |
|---|---|---|---|
| `URL` | **Yes** | — | Missing `URL` is a logged error and counts as 1 failed file (not silently ignored, unlike a missing `curl`/`file`/`model`). |
| `output` | No | Basename of `URL`, with any query string (e.g. `?download=true`) stripped | Filename relative to the directory containing this config's `nvigi.model.config.json`. |
| `SHA256` | No, but no validation can occur without one | — | An empty string (`""`) is treated the same as absent — this shows up in real configs. |
| `options` | No | — | See [curl options](#curl-options) below. |
| `unzip` | No | — | Block or array of blocks. See [`unzip`](#unzip) below. |
| `delete` | No | — | Array of filenames (relative to the config's directory) to delete once everything above has succeeded. Not tied to `unzip` — a `delete` with no `unzip` at all works too, e.g. for a config that downloads something solely as an intermediate step. |

### curl options

`options` may be a single string, or an array of strings — each entry can itself contain multiple
space-separated tokens (`"--retry 5"` works the same as separate `"--retry"`, `"5"` entries; both
are tokenized with `shlex`).

The script always applies `--fail --retry 3` first, then your `options` after — so your own flags
can override the defaults. Currently recognized flags:

| Flag | Effect |
|---|---|
| `-L` / `--location` | Follow HTTP redirects. |
| `--fail` | Applied by default; fail (and retry) on HTTP error status instead of saving the error page as if it were the file. |
| `--retry N` | Applied by default as `--retry 3`; put your own `--retry N` in `options` to change the retry count. |

Downloads happen in-process via `pycurl`/libcurl when `pycurl` is installed; otherwise the script
runs the `curl` executable from `PATH`. Either way these flags are interpreted by the script, not
passed through verbatim (in the fallback, retries are driven by the script rather than curl's own
`--retry`, so HTTP errors such as 404 are retried the same as with `pycurl`). An unrecognized flag
is logged as a warning and ignored rather than failing the download.

### `unzip`

Each entry describes one file to pull out of the archive downloaded by the enclosing `curl` block.
The archive's actual format (`.zip` vs `.7z`) is auto-detected by content, not by the `output`
filename — a config can name its download `out.zip` while the URL actually serves a `.7z` file
(this happens in practice) and it still works, as long as `py7zr` is installed for the `.7z` case.

```json
"unzip": [
  { "input": "{GUID}/model.gguf", "output": "model.gguf", "SHA256": "8d354123..." },
  { "input": "{GUID}/LICENSE.txt" },
  {}
]
```

| Field | Required | Default | Notes |
|---|---|---|---|
| `input` | No | — | The member's path inside the archive. **If omitted, this entry means "extract the entire archive, preserving every member's own name/path"** — there is no single output file in that case, so `output` and `SHA256` don't apply to it (see below). |
| `output` | No | Basename of `input` | Only meaningful when `input` is present. |
| `SHA256` | No | — | Only meaningful when `input` is present; same empty-string-means-absent rule as the top-level `SHA256`. |

**Whole-archive extraction** (`input` absent): there's no single file to validate, so this kind of
entry can't be skipped ahead of time the way a named output can — it always runs. Running it twice
is harmless (it just overwrites the same bytes), so if you genuinely need more than one such entry
for some reason, that's redundant but not an error.

### `delete`

A list of filenames (not paths — just the basename, relative to the config's directory) to remove
once the download and any `unzip` steps have all succeeded. The classic use is deleting the
downloaded archive after extracting what you need from it:

```json
"curl": {
  "output": "model.zip",
  "URL": "https://example.com/model.zip",
  "unzip": [ { "input": "model.gguf" } ],
  "delete": [ "model.zip" ]
}
```

A file listed in `delete` is **not** required to be present for the config to be considered
"already done" on a later run — only files that aren't in `delete` are checked.

## SHA256 validation and idempotency

For every output file (the top-level `curl` download, and each `unzip` entry that names a single
file):

- If the file already exists and its `SHA256` field matches (or the field is absent — presence
  alone is enough), it's left alone and logged as already valid; nothing is re-downloaded or
  re-extracted.
- If the file exists but its computed hash doesn't match the configured `SHA256`, it's deleted and
  re-created (re-downloaded or re-extracted), with a clear log line explaining why.
- If `SHA256` was **not** given in the config, once the file is (re-)created the script computes
  its hash and writes it to a sidecar file named `<file>_SHA256.txt` next to it.  The value in this
  file should be added to the JSON config so that later runs can validate the file.  The script NEVER
  modifies the config JSON directly. This is  also what `--clean` looks for and removes alongside
  the file itself.

When a `curl` block has an `unzip` list, the downloaded archive itself only needs to be
re-fetched if it's missing/invalid **and** at least one of its `unzip` outputs is missing/invalid;
if all the extracted outputs are already valid, the archive is never re-downloaded (and doesn't
need to still be present — see `delete` above).

## Edge cases

| Case | Behavior |
|---|---|
| JSON doesn't parse | Logged with file/line/column, that file is skipped, the rest of the run continues. |
| No `model` key, or nothing under it reaches a `curl` block | Logged (`Skipping ...: no downloadable model:file:curl definition found.`), not an error. |
| `curl` block has no `URL` | Logged as an error, counts as 1 failed file. |
| Unrecognized/extra JSON fields anywhere | Silently ignored. |
| Input path (top-level CLI argument) doesn't exist | Logged, script exits with code 1 immediately. |
| A path listed inside a list file doesn't exist | Logged, that one entry is skipped, the rest of the list still runs. |
| Archive isn't actually a zip or 7z (or is a `.7z` but `py7zr` isn't installed) | Logged as an error, counts as 1 failed file. |

## Exit code

`0` if every file across every processed config downloaded/validated/extracted successfully.
Otherwise, the exit code is the number of `curl` entries that failed (not the number of files
missing a `SHA256`, and not the number of configs — one config with three failing entries
contributes 3), **clamped to 125**. Exit codes 126 and above are reserved by the shell (126 =
"command not found"-style errors, 128+N = terminated by signal N, 255 = out of range), so a
failure count of 126 or more is reported as 125 instead — the true count is still shown in the
`Done: N failure(s) ...` log line, only the process exit code itself is capped.

## Known limitation: `--clean` and whole-archive unzip

`--clean` only knows about files a config names explicitly (`output`, or `unzip[].output` /
`unzip[].input`). A whole-archive `unzip` entry (no `input`) can produce an arbitrary set of files
whose names live only inside the archive itself — the config has no record of them — so those
files are **not** removed by `--clean`. If you need `--clean` to fully work for a model that
extracts an entire archive, list its files explicitly via individual `unzip` entries with `input`
instead of a single `{}` entry.

## Known limitation: whole-archive unzip re-extracts every run

A `curl` entry with a whole-archive `unzip` entry (`input` absent) never takes the "everything's
already valid, do nothing" fast path — that shortcut only applies to named outputs the script can
verify ahead of time, and a whole-archive extraction has none (see
[Whole-archive extraction](#unzip) above). So the archive is re-extracted on every run, even if
every other named output in the same `curl` entry is already valid.

On its own this is low severity: re-extraction is idempotent, it just overwrites the same bytes
and costs some local disk I/O. It's worse, though, if the archive itself is also listed in
`delete` (the common pattern — extract, then delete the zip): the archive won't exist on the next
run either, so the script has to re-download it from the network every time too, not just
re-extract it.

Where possible, avoid this case by directly specifying each file from the archive, along with its SHA256 value, so that they can be validated and both extraction of the file and re-downloading of the containing archive may be skipped when possible.

## Full example

```json
{
  "name": "nemotron-mini-4b-instruct",
  "model": {
    "file": {
      "curl": {
        "output": "out.zip",
        "URL": "https://developer.nvidia.com/downloads/assets/ace/model_zip/nemotron-mini-4b-instruct-AIM-GGUF.zip",
        "options": ["-L"],
        "unzip": [
          {
            "input": "{8E31808B-C182-4016-9ED8-64804FF5B40D}/nemotron-4-mini-4b-instruct_q4_0.gguf",
            "output": "nemotron-4-mini-4b-instruct_q4_0.gguf"
          },
          {
            "input": "{8E31808B-C182-4016-9ED8-64804FF5B40D}/NVIDIA Software and Model Evaluation License Agreement (2024.06.28).txt",
            "output": "NVIDIA Software and Model Evaluation License Agreement (2024.06.28).txt"
          }
        ],
        "delete": ["out.zip"]
      }
    }
  }
}
```

No `SHA256` fields are given anywhere in this example, so after the first successful run each
extracted file gets its own `<file>_SHA256.txt` sidecar, and `out.zip` is deleted once both
outputs are extracted and validated.
