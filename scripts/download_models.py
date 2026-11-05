#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Script to download, validate and unzip AI model files described by
`nvigi.model.config.json` files.

Usage:
    python download_models.py [--clean] <json_path>|<subtree_path>|<txt_path>

    --clean   Delete all downloaded/extracted files and generated
              _SHA256.txt sidecars for the resolved configs instead of
              downloading, so a subsequent run starts fresh.

See SCRIPT_SPEC_TEMPLATE.md at the repository root for the full spec.

Downloads are performed in-process via the `pycurl` package
(`pip install pycurl`) when available; otherwise the script falls back
to running the `curl` executable found on PATH. Optionally uses `py7zr` (`pip install py7zr`) to extract
`.7z` archives in addition to `.zip`.
"""

import argparse
import hashlib
import json
import logging
import os
import shlex
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

try:
    import pycurl
except ImportError:  # pragma: no cover
    pycurl = None

# Fallback used only when pycurl is unavailable: the `curl` executable
# (shipped with Windows 10+, macOS and most Linux distributions).
CURL_EXE = None if pycurl else shutil.which("curl")

if pycurl is None and CURL_EXE is None:  # pragma: no cover
    sys.stderr.write(
        "error: either the 'pycurl' package or a 'curl' executable on PATH is required.\n"
        "Install pycurl with: pip install pycurl\n"
    )
    sys.exit(1)

try:
    import py7zr
except ImportError:  # pragma: no cover
    py7zr = None


CONFIG_FILENAME = "nvigi.model.config.json"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("download_models")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def as_list(value):
    """Normalize a JSON value that may be a single block, an array of
    blocks, or absent, into a plain list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def compute_sha256(path: Path) -> str:
    """Compute the SHA256 hex digest of `path`, reading in chunks so
    large model files don't need to be loaded into memory at once."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sidecar_path(path: Path) -> Path:
    """The `<name>_SHA256.txt` path the script reads/writes alongside
    `path` when a config gives no `SHA256` to validate against."""
    return path.parent / (path.name + "_SHA256.txt")


def is_valid_output(path: Path, expected_sha256, what: str = "File"):
    """A file counts as already valid if it exists and either has no
    known SHA256 to check against, or its computed hash matches. Logs
    the outcome (already valid & skipped, or failed SHA256 and needs to
    be deleted/re-created) so the user can see what's happening; a
    missing file logs nothing here since the caller's own "Downloading"/
    "Extracting" message already explains that."""
    if not path.exists():
        return False
    if not expected_sha256:
        sidecar = sidecar_path(path)
        sidecar_value = None
        if sidecar.exists():
            # Sidecar contents are only used to enrich the log message
            # below - unreadable/non-UTF-8/non-regular-file sidecars
            # must not stop the file from being accepted on presence
            # alone, so this is best-effort.
            try:
                sidecar_value = sidecar.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError) as e:
                log.warning("Could not read %s: %s", sidecar, e)
        if sidecar_value:
            log.info(
                "%s %s already present (no SHA256 to verify) - found existing %s; "
                "add \"SHA256\": \"%s\" to the JSON to enable validation.",
                what, path, sidecar, sidecar_value,
            )
        else:
            log.info("%s %s already present (no SHA256 to verify), skipping.", what, path)
        return True
    computed = compute_sha256(path)
    if computed != expected_sha256:
        log.info(
            "%s %s failed SHA256 check (expected %s, got %s) - deleting and re-creating.",
            what, path, expected_sha256, computed,
        )
        return False
    log.info("%s %s already valid (SHA256 verified), skipping.", what, path)
    return True


def write_sha256_sidecar(path: Path, sha256_value: str):
    """Write the computed hash for `path` to a `<name>_SHA256.txt` file
    next to it, so future runs have a known-good hash to validate against
    even though the config itself didn't specify one."""
    sidecar_path(path).write_text(sha256_value, encoding="utf-8")


def validate_and_finalize(path: Path, expected_sha256, what: str) -> bool:
    """After (re)creating `path`, verify it against `expected_sha256`
    (if any) or write a sidecar hash file. Returns True on success."""
    computed = compute_sha256(path)
    if expected_sha256:
        if computed != expected_sha256:
            log.error(
                "SHA256 mismatch for %s (%s): expected %s, got %s",
                what, path, expected_sha256, computed,
            )
            return False
        return True
    write_sha256_sidecar(path, computed)
    log.info(
        "No SHA256 given for %s (%s); wrote %s - add \"SHA256\": \"%s\" to the JSON to enable validation.",
        what, path, sidecar_path(path), computed,
    )
    return True


# ---------------------------------------------------------------------------
# Step 0: pycurl-based download helper
# ---------------------------------------------------------------------------

# curl-style CLI flags applied by default, ahead of a config's own
# `curl.options`, exactly as if the caller had typed them on the CLI.
# Each entry is a single CLI-style token/argument-pair, same as a user
# would write in the config's `options` array (e.g. "--retry 3").
DEFAULT_OPTIONS = ["--fail", "--retry 3"]

# Boolean-ish flags that map directly to a pycurl setopt, applied to a
# fresh pycurl.Curl() handle on every attempt.
_SETOPT_HANDLERS = {
    "-L": lambda c: c.setopt(pycurl.FOLLOWLOCATION, 1),
    "--location": lambda c: c.setopt(pycurl.FOLLOWLOCATION, 1),
    "--fail": lambda c: c.setopt(pycurl.FAILONERROR, True),
} if pycurl else {}

# Flags understood by this script, whichever backend performs the download.
_SUPPORTED_FLAGS = ("-L", "--location", "--fail")


def parse_curl_options(options):
    """Merge `options` (a config's `curl.options`, string or array of
    CLI-style flags) after `DEFAULT_OPTIONS`, then split the result into
    a retry count (consumed from `--retry N`, which pycurl has no
    built-in equivalent for) and the ordered list of flags to be applied
    via `_SETOPT_HANDLERS` on each download attempt.

    The retry count follows curl's own semantics: N is the number of
    *retries after* the first attempt (so `--retry 3` means up to 4
    total attempts), not the total attempt count. Default is 0 retries
    (1 total attempt) when `--retry` isn't present at all.

    Each option may be written either as a single string ("--retry 5")
    or as separate list entries ("--retry", "5") — both are tokenized
    with shlex so multi-word flags work either way."""
    merged = []
    for opt in DEFAULT_OPTIONS + as_list(options):
        merged.extend(shlex.split(str(opt)))

    retry_count = 0
    setopt_flags = []
    i = 0
    while i < len(merged):
        opt = merged[i]
        if opt == "--retry":
            # Only consume the next token as the count if it doesn't look
            # like another flag - otherwise a malformed "--retry" with no
            # value would silently swallow (and drop) the following flag.
            if i + 1 < len(merged) and not merged[i + 1].startswith("-"):
                i += 1
                try:
                    retry_count = int(merged[i])
                except ValueError:
                    log.warning("curl option --retry has a non-numeric argument: %s", merged[i])
            else:
                log.warning("curl option --retry expects a numeric argument")
        elif opt in _SUPPORTED_FLAGS:
            setopt_flags.append(opt)
        else:
            log.warning("Ignoring unsupported curl option: %s", opt)
        i += 1

    return retry_count, setopt_flags


_PROGRESS_LOG_INTERVAL_SECONDS = 5

# Ignore transfers smaller than this: a redirect response's own (tiny)
# body would otherwise get logged as its own noisy "100%" line before
# the real download even starts.
_PROGRESS_MIN_TOTAL_BYTES = 1_000_000


def _make_progress_callback(label, state):
    """Return a pycurl XFERINFOFUNCTION that redraws a single progress
    line for `label` in place (via carriage return, no newline) at most
    once every few seconds, plus exactly one final 100% update — so a
    large download shows it's alive without scrolling the log with one
    line per update (pycurl calls this repeatedly even after the
    transfer is done). `state` is shared with the caller so it knows
    whether a line was printed and needs a trailing newline afterward."""

    def callback(download_total, downloaded, _upload_total, _uploaded):
        if download_total < _PROGRESS_MIN_TOTAL_BYTES:
            return 0

        done = downloaded >= download_total
        now = time.monotonic()
        if done:
            if state["done_printed"]:
                return 0
            state["done_printed"] = True
        elif now - state["last_printed"] < _PROGRESS_LOG_INTERVAL_SECONDS:
            return 0
        else:
            state["last_printed"] = now

        state["printed"] = True
        sys.stderr.write(
            f"\r  {label}: {downloaded * 100.0 / download_total:.0f}% "
            f"({downloaded / 1e6:.0f}/{download_total / 1e6:.0f} MB)"
        )
        sys.stderr.flush()
        return 0

    return callback


def curl_exe_download(url: str, output_path: Path, options):
    """Fallback for when pycurl isn't installed: download `url` to
    `output_path` by running the `curl` executable. Retries are driven
    from here (not via curl's own `--retry`, which skips HTTP errors like
    4xx) so behavior matches the pycurl path; curl's own progress meter
    is shown on stderr (note: `--silent` must not be passed, as it
    suppresses the progress bar)."""
    import subprocess

    retry_count, flags = parse_curl_options(options)
    total_attempts = retry_count + 1
    cmd = [CURL_EXE, "--show-error", "--progress-bar"] + flags + ["-o", str(output_path), url]

    log.info("Downloading %s -> %s (using %s)", url, output_path.name, CURL_EXE)

    last_error = None
    for attempt in range(1, total_attempts + 1):
        result = subprocess.run(cmd)
        if result.returncode == 0:
            return
        last_error = f"curl exited with code {result.returncode}"
        log.warning("Download attempt %d/%d failed for %s: %s", attempt, total_attempts, url, last_error)

    if output_path.exists():
        output_path.unlink()
    raise RuntimeError(f"Failed to download {url} after {total_attempts} attempts: {last_error}")


def curl_download(url: str, output_path: Path, options):
    """Download `url` to `output_path` using pycurl (or the `curl`
    executable if pycurl isn't installed), applying the script's default
    flags (`--fail --retry 3`) merged with any extra CLI-style flags from
    `options`, exactly like any other curl option."""
    if pycurl is None:
        return curl_exe_download(url, output_path, options)
    retry_count, setopt_flags = parse_curl_options(options)
    total_attempts = retry_count + 1  # curl semantics: N retries AFTER the first attempt

    log.info("Downloading %s -> %s", url, output_path.name)

    last_error = None
    for attempt in range(1, total_attempts + 1):
        progress_state = {"last_printed": 0.0, "done_printed": False, "printed": False}
        try:
            try:
                with open(output_path, "wb") as f:
                    c = pycurl.Curl()
                    try:
                        c.setopt(pycurl.URL, url)
                        c.setopt(pycurl.WRITEDATA, f)
                        c.setopt(pycurl.NOPROGRESS, False)
                        c.setopt(pycurl.XFERINFOFUNCTION, _make_progress_callback(output_path.name, progress_state))
                        for opt in setopt_flags:
                            _SETOPT_HANDLERS[opt](c)
                        c.perform()
                        status = c.getinfo(pycurl.RESPONSE_CODE)
                    finally:
                        c.close()
                if status and status >= 400:
                    raise pycurl.error(f"HTTP status {status}")
                return
            finally:
                # End the in-place progress line before any other log
                # output (a warning below, or the caller's next message).
                if progress_state["printed"]:
                    sys.stderr.write("\n")
                    sys.stderr.flush()
        except pycurl.error as e:
            last_error = e
            log.warning("Download attempt %d/%d failed for %s: %s", attempt, total_attempts, url, e)

    if output_path.exists():
        output_path.unlink()
    raise RuntimeError(f"Failed to download {url} after {total_attempts} attempts: {last_error}")


# ---------------------------------------------------------------------------
# Step 1: resolve the set of nvigi.model.config.json files to process
# ---------------------------------------------------------------------------

def collect_config_files(path: Path) -> list:
    """Resolve `path` to a list of nvigi.model.config.json files: a
    directory is walked recursively for every config it contains, a
    .json file is used as-is, and any other file (its extension doesn't
    matter — it just can't be .json) is treated as a list of paths (one
    per line, each resolved the same way, relative to that file's own
    directory)."""
    if not path.exists():
        raise FileNotFoundError(path)

    if path.is_dir():
        found = []
        for root, _dirs, files in os.walk(path):
            if CONFIG_FILENAME in files:
                found.append(Path(root) / CONFIG_FILENAME)
        return found

    if path.suffix.lower() != ".json":
        result = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            entry = Path(line)
            if not entry.is_absolute():
                entry = path.parent / entry
            try:
                result.extend(collect_config_files(entry))
            except FileNotFoundError:
                log.error("Path listed in %s does not exist: %s", path, entry)
        return result

    return [path]


# ---------------------------------------------------------------------------
# Step 2: JSON validity check
# ---------------------------------------------------------------------------

def is_downloadable_model(doc: dict) -> bool:
    """A config is worth processing only if it has at least one
    model:file:curl entry; configs without that pattern (e.g. docs-only
    or ones using a manual "command" string instead of "curl") are
    ignored rather than treated as errors."""
    for model in as_list(doc.get("model")):
        if not isinstance(model, dict):
            continue
        for file_entry in as_list(model.get("file")):
            if isinstance(file_entry, dict) and "curl" in file_entry:
                return True
    return False


def load_config_json(config_path: Path):
    """Parse `config_path` and return its dict if it's a downloadable
    model config, else None — logging why (malformed JSON, unreadable,
    or parsed fine but has no model:file:curl definition to act on)."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except json.JSONDecodeError as e:
        log.error("Malformed JSON in %s at line %d, column %d: %s", config_path, e.lineno, e.colno, e.msg)
        return None
    except OSError as e:
        log.error("Could not read %s: %s", config_path, e)
        return None

    if not isinstance(doc, dict) or not is_downloadable_model(doc):
        log.info("Skipping %s: no downloadable model:file:curl definition found.", config_path)
        return None
    return doc


def iter_curl_entries(doc: dict):
    """Yield each `curl` block in a config doc, flattening the
    model/file structure (either of which may be a single block or an
    array of blocks)."""
    for model in as_list(doc.get("model")):
        if not isinstance(model, dict):
            continue
        for file_entry in as_list(model.get("file")):
            if not isinstance(file_entry, dict):
                continue
            curl = file_entry.get("curl")
            if isinstance(curl, dict):
                yield curl


# ---------------------------------------------------------------------------
# Archive helpers: transparently support .zip (stdlib) and .7z (py7zr)
# ---------------------------------------------------------------------------

_7Z_SIGNATURE = b"7z\xbc\xaf\x27\x1c"


def unrecognized_archive_message(path: Path) -> str:
    """Error text for a file that isn't a usable archive. Without py7zr we
    can't fully validate a .7z, so say so (and whether the file's magic
    bytes look like one) instead of claiming it's not a zip or 7z at all."""
    if py7zr is not None:
        return f"{path} is not a recognized zip or 7z archive"
    try:
        with open(path, "rb") as f:
            looks_7z = f.read(len(_7Z_SIGNATURE)) == _7Z_SIGNATURE
    except OSError:
        looks_7z = False
    detail = "appears to be a .7z file" if looks_7z else "may be a .7z file"
    return (
        f"{path} is not a valid zip file, but {detail}; "
        "install py7zr (pip install py7zr) to check and/or decompress it"
    )


def is_archive(path: Path) -> bool:
    """Detect the archive format by content/signature rather than file
    extension, since a config may name its download `out.zip` while the
    URL actually serves a `.7z` file."""
    if zipfile.is_zipfile(path):
        return True
    if py7zr is not None and py7zr.is_7zfile(path):
        return True
    return False


def extract_member(archive_path: Path, member: str, dest_path: Path):
    """Extract a single `member` from `archive_path` to `dest_path`.
    Raises KeyError if the member isn't present, ValueError if the
    archive format isn't recognized/supported."""
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            with zf.open(member) as src, open(dest_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
        return

    if py7zr is not None and py7zr.is_7zfile(archive_path):
        with py7zr.SevenZipFile(archive_path, mode="r") as zf:
            if member not in zf.getnames():
                raise KeyError(member)
            with tempfile.TemporaryDirectory() as tmpdir:
                zf.extract(path=tmpdir, targets=[member])
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(Path(tmpdir) / member), str(dest_path))
        return

    raise ValueError(unrecognized_archive_message(archive_path))


def extract_all(archive_path: Path, dest_dir: Path):
    """Extract every member of `archive_path` into `dest_dir` (used when
    an `unzip` entry has no `input`, i.e. the whole archive is wanted).
    Raises ValueError if the archive format isn't recognized/supported."""
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(dest_dir)
        return

    if py7zr is not None and py7zr.is_7zfile(archive_path):
        with py7zr.SevenZipFile(archive_path, mode="r") as zf:
            zf.extractall(path=dest_dir)
        return

    raise ValueError(unrecognized_archive_message(archive_path))


# ---------------------------------------------------------------------------
# Step 3: process a single curl entry
# ---------------------------------------------------------------------------

def url_basename(url: str) -> str:
    """Derive an output filename from a URL when `curl.output` is not
    given, stripping any query string (e.g. HuggingFace's `?download=true`)."""
    name = url.split("?", 1)[0]
    return name.rsplit("/", 1)[-1]


def resolve_unzip_outputs(curl: dict, base_dir: Path, output_path: Path):
    """Return (entry, output_path, expected_sha256) for each `unzip` block
    entry. An entry with `input` extracts to a single named file
    (`output`, or the basename of `input` if `output` is absent).
    An entry with `input` entirely absent means "extract the whole
    archive, preserving each member's own name" (per spec) — there's no
    single output file to name or validate a SHA256 against, so
    `output_path` is None. An `input` that's present but empty is
    treated as a config error (warned and skipped) rather than silently
    falling back to whole-archive extraction."""
    result = []
    for entry in as_list(curl.get("unzip")):
        if not isinstance(entry, dict):
            continue
        member = entry.get("input")
        if "input" in entry and not member:
            log.warning("unzip entry in %s has an empty 'input' value; ignoring it: %s", base_dir, entry)
            continue
        if member:
            name = entry.get("output") or Path(member).name
            result.append((entry, base_dir / name, entry.get("SHA256") or None))
        else:
            result.append((entry, None, None))
    return result


def process_curl_entry(curl: dict, base_dir: Path) -> bool:
    """Ensure one `curl` block's file(s) are present and valid: skip
    entirely if the expected output(s) already exist and validate;
    otherwise (re)download (reusing an already-valid zip if present),
    (re)extract any `unzip` entries, and delete anything listed in
    `delete` once everything else has succeeded.
    Returns None on success, or a string describing why it failed
    (counts as 1 failed file)."""
    url = curl.get("URL")
    if not url:
        reason = "curl entry is missing required 'URL' field"
        log.error("%s in %s", reason, base_dir)
        return reason

    output_name = curl.get("output") or url_basename(url)
    output_path = base_dir / output_name
    log.info("Checking %s ...", output_path)
    sha_expected = curl.get("SHA256") or None
    unzip_entries = as_list(curl.get("unzip"))
    delete_list = as_list(curl.get("delete"))
    options = curl.get("options")

    unzip_outputs = resolve_unzip_outputs(curl, base_dir, output_path)

    # Determine the set of expected final outputs, minus anything that
    # is expected to be deleted after a successful run. Whole-archive
    # unzip entries (no single output path) have nothing to check ahead
    # of time, so they're excluded here — they always run below.
    if unzip_entries:
        expected = [(p, sha, None) for _entry, p, sha in unzip_outputs if p is not None]
    else:
        expected = [(output_path, sha_expected, None)]

    required = [e for e in expected if e[0].name not in delete_list]
    has_whole_archive_unzip = any(p is None for _entry, p, _sha in unzip_outputs)

    # A whole-archive unzip entry can't be verified ahead of time, so it
    # always needs to run below — never short-circuit past it.
    if required and not has_whole_archive_unzip and all(is_valid_output(p, sha, "Output") for p, sha, _ in required):
        return None

    # Need to (re)download and/or (re)extract.
    zip_ready = unzip_entries and is_valid_output(output_path, sha_expected, "Archive")

    if not zip_ready:
        if output_path.exists():
            output_path.unlink()
        try:
            curl_download(url, output_path, options)
        except Exception as e:
            log.error("Failed to download %s -> %s: %s", url, output_path, e)
            return str(e)

        if not validate_and_finalize(output_path, sha_expected, "download"):
            return f"SHA256 mismatch for downloaded {output_path.name}"

    if unzip_entries:
        if not is_archive(output_path):
            reason = unrecognized_archive_message(output_path)
            log.error("%s", reason)
            return reason

        reasons = []
        for entry, entry_output, entry_sha in unzip_outputs:
            member = entry.get("input")

            if entry_output is None:
                # Whole-archive extraction: no single file to validate, and
                # nothing to skip ahead of time — just (re)run it.
                log.info("Extracting entire archive %s -> %s", output_path, base_dir)
                try:
                    extract_all(output_path, base_dir)
                except (KeyError, ValueError) as e:
                    log.error("Failed to extract %s: %s", output_path, e)
                    reasons.append(f"failed to extract {output_path.name}: {e}")
                continue

            if is_valid_output(entry_output, entry_sha, "Unzip output"):
                continue

            log.info("Extracting %s -> %s", member, entry_output)
            try:
                extract_member(output_path, member, entry_output)
            except (KeyError, ValueError) as e:
                log.error("Failed to extract %s from %s: %s", member, output_path, e)
                reasons.append(f"failed to extract {member} from {output_path.name}: {e}")
                continue

            if not validate_and_finalize(entry_output, entry_sha, "unzip"):
                reasons.append(f"SHA256 mismatch for extracted {entry_output.name}")

        if reasons:
            return "; ".join(reasons)

    # `delete` isn't tied to unzip specifically — any future post-download
    # operation that produces temporary files should still get cleaned up
    # here once everything above has succeeded.
    for name in delete_list:
        target = base_dir / name
        if target.exists():
            log.info("Deleting %s", target)
            target.unlink()

    return None


def process_config_file(config_path: Path) -> list:
    """Returns one (model name, config path, reason) tuple per failed curl
    entry in this config file (empty list if everything succeeded)."""
    doc = load_config_json(config_path)
    if doc is None:
        return []

    base_dir = config_path.parent
    name = doc.get("name") or base_dir.name
    failures = []
    for curl in iter_curl_entries(doc):
        try:
            reason = process_curl_entry(curl, base_dir)
        except Exception as e:
            log.error("Unexpected error processing entry in %s: %s", config_path, e)
            reason = f"unexpected error: {e}"
        if reason:
            failures.append((name, config_path, reason))

    return failures


# ---------------------------------------------------------------------------
# --clean: remove downloaded/extracted files and generated _SHA256.txt sidecars
# ---------------------------------------------------------------------------

def clean_curl_entry(curl: dict, base_dir: Path) -> int:
    """Delete every file this curl entry could have produced (the
    downloaded output, any unzip outputs, and their _SHA256.txt
    sidecars). Returns the number of files removed.

    Known limitation: a whole-archive unzip entry (no `input`) has no
    named output to track, so its extracted files are NOT cleaned up
    here — a config only gets full --clean support if every file it
    produces is named via `output`, either at the top level or per
    `unzip` entry."""
    url = curl.get("URL")
    output_name = curl.get("output") or (url_basename(url) if url else None)
    if not output_name:
        return 0
    output_path = base_dir / output_name

    targets = [output_path] + [p for _entry, p, _sha in resolve_unzip_outputs(curl, base_dir, output_path) if p is not None]

    removed = 0
    for path in targets:
        sidecar = sidecar_path(path)
        for p in (path, sidecar):
            if p.exists():
                log.info("Removing %s", p)
                p.unlink()
                removed += 1
    return removed


def clean_config_file(config_path: Path) -> int:
    """Returns the number of files removed for this config file."""
    doc = load_config_json(config_path)
    if doc is None:
        return 0

    base_dir = config_path.parent
    removed = 0
    for curl in iter_curl_entries(doc):
        try:
            removed += clean_curl_entry(curl, base_dir)
        except Exception as e:
            log.error("Unexpected error cleaning entry in %s: %s", config_path, e)

    return removed


# ---------------------------------------------------------------------------
# Step 4: main
# ---------------------------------------------------------------------------

def main():
    """CLI entry point: resolve the input path to config files, then
    either clean (--clean) or process them, exiting with the failed/
    removed file count (0 = full success)."""
    parser = argparse.ArgumentParser(
        description="Download, validate and unzip AI model files described by nvigi.model.config.json files.",
    )
    parser.add_argument(
        "path",
        help="A JSON config file, a folder/subtree containing nvigi.model.config.json files, "
             "or a text file listing any of the above (one per line).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete all downloaded/extracted files and generated _SHA256.txt sidecars for the "
             "resolved configs instead of downloading, so a subsequent run starts fresh.",
    )
    args = parser.parse_args()

    input_path = Path(args.path)
    try:
        config_files = collect_config_files(input_path)
    except FileNotFoundError:
        log.error("Path does not exist: %s", input_path)
        sys.exit(1)
    except (OSError, UnicodeDecodeError) as e:
        log.error("Failed to resolve config files from %s: %s", input_path, e)
        sys.exit(1)

    log.info("Found %d config file(s) to process.", len(config_files))

    if args.clean:
        total_removed = 0
        for config_path in config_files:
            total_removed += clean_config_file(config_path)
        log.info("Done: removed %d file(s).", total_removed)
        sys.exit(0)

    failures = []
    for i, config_path in enumerate(config_files, start=1):
        log.info("[%d/%d] %s", i, len(config_files), config_path)
        failures.extend(process_config_file(config_path))
    total_failures = len(failures)

    if total_failures:
        log.info("Done: %d failure(s) across %d config file(s).", total_failures, len(config_files))
        log.info("Failed models:")
        for name, config_path, reason in failures:
            log.info("  - %s (%s): %s", name, config_path, reason)
    else:
        log.info("Done: all files verified/downloaded successfully (%d config file(s)).", len(config_files))

    # Exit codes >= 126 are reserved by the shell (126/127/128+N/255); clamp
    # so a large failure count can't collide with those. The true count is
    # still in the "Done: ..." log line above.
    sys.exit(min(total_failures, 125))


if __name__ == "__main__":
    main()
