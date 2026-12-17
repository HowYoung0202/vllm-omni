# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Render and backfill the measured tables inside the recipe fill blocks."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .campaign import CampaignError, load_campaign
from .environment import ENV_KEYS as PUBLIC_ENV_KEYS
from .summarize import summary_is_current, summary_is_success, summary_matches_campaign

PLACEHOLDER = "_Not measured yet: this table is filled by the measurement run._"
_MARKER_RE = re.compile(r"^<!-- fill:(begin|end) ([a-z0-9-]+) -->$")


class RecipeError(ValueError):
    """Raised when fill markers in a recipe are missing, duplicated or nested."""


def block_ids_for(campaign: Mapping[str, Any]) -> list[str]:
    return ["software-env", "measured-env", f"{campaign['task']}-latency", "peak-hbm"]


def load_summaries(
    results_root: str | Path,
    machine: str,
    run_kind: str = "latency",
    *,
    campaign: Mapping[str, Any] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    root = Path(results_root) / machine / "summaries" / run_kind
    latest: dict[tuple[str, str], tuple[str, int, dict[str, Any]]] = {}
    if not root.is_dir():
        return {}
    for index, path in enumerate(sorted(root.rglob("*.json"))):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("run_kind") not in (None, run_kind):
            continue
        profile = data.get("profile")
        workload = data.get("workload")
        if not isinstance(profile, str) or not isinstance(workload, str):
            continue
        if campaign is not None and not summary_matches_campaign(
            data, campaign, profile=profile, workload=workload, run_kind=run_kind
        ):
            continue
        key = (profile, workload)
        stamp = str(data.get("timestamp") or "")
        previous = latest.get(key)
        if previous is None or (stamp, index) >= (previous[0], previous[1]):
            latest[key] = (stamp, index, data)
    return {key: item[2] for key, item in latest.items()}


def load_environment(results_root: str | Path, machine: str) -> dict[str, Any]:
    path = Path(results_root) / machine / "environment.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _parse_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def parse_recipe_blocks(text: str, required_ids: Sequence[str]) -> dict[str, tuple[int, int]]:
    """Validate markers and return {block_id: (begin_line_index, end_line_index)}."""
    lines = _parse_lines(text)
    blocks: dict[str, tuple[int, int]] = {}
    open_id: str | None = None
    open_line = -1
    for index, line in enumerate(lines):
        match = _MARKER_RE.match(line.rstrip("\r\n"))
        if match is None:
            continue
        kind, block_id = match.groups()
        if kind == "begin":
            if open_id is not None:
                raise RecipeError(f"nested fill:begin at line {index + 1} for '{block_id}' inside '{open_id}'")
            if block_id in blocks:
                raise RecipeError(f"duplicate fill block '{block_id}' at line {index + 1}")
            open_id = block_id
            open_line = index
        else:
            if open_id is None:
                raise RecipeError(f"fill:end '{block_id}' at line {index + 1} has no matching begin")
            if block_id != open_id:
                raise RecipeError(
                    f"fill:end '{block_id}' at line {index + 1} does not match begin '{open_id}' "
                    f"at line {open_line + 1}"
                )
            blocks[block_id] = (open_line, index)
            open_id = None
    if open_id is not None:
        raise RecipeError(f"unclosed fill block '{open_id}' opened at line {open_line + 1}")
    required = list(required_ids)
    for block_id in blocks:
        if block_id not in required:
            raise RecipeError(f"unexpected fill block '{block_id}'; expected {required}")
    missing = [block_id for block_id in required if block_id not in blocks]
    if missing:
        raise RecipeError(f"missing fill block(s): {missing}; expected {required}")
    return blocks


def extract_blocks(text: str, required_ids: Sequence[str]) -> dict[str, str]:
    blocks = parse_recipe_blocks(text, required_ids)
    lines = _parse_lines(text)
    return {block_id: "".join(lines[begin + 1 : end]) for block_id, (begin, end) in blocks.items()}


def replace_recipe_blocks(text: str, replacements: Mapping[str, str], required_ids: Sequence[str]) -> str:
    blocks = parse_recipe_blocks(text, required_ids)
    missing = [block_id for block_id in required_ids if block_id not in replacements]
    if missing:
        raise RecipeError(f"no replacement content for block(s): {missing}")
    extra = [block_id for block_id in replacements if block_id not in blocks]
    if extra:
        raise RecipeError(f"replacement content for unknown block(s): {extra}")
    for block_id, content in replacements.items():
        if "<!-- fill:" in content:
            raise RecipeError(f"replacement for '{block_id}' must not contain fill markers")
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = _parse_lines(text)
    by_begin = {begin: block_id for block_id, (begin, _end) in blocks.items()}
    output: list[str] = []
    index = 0
    while index < len(lines):
        if index in by_begin:
            block_id = by_begin[index]
            begin, end = blocks[block_id]
            output.append(lines[begin])
            content_lines = replacements[block_id].splitlines()
            for content_line in content_lines:
                output.append(content_line + newline)
            output.append(lines[end])
            index = end + 1
            continue
        output.append(lines[index])
        index += 1
    return "".join(output)


def _nc(value: Any) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "not collected"
    return str(value)


def _image_parts(env: Mapping[str, Any]) -> tuple[Any, Any]:
    image = env.get("image")
    image = image if isinstance(image, Mapping) else {}
    tag = image.get("tag") or env.get("image_tag")
    digest = image.get("digest") or env.get("image_digest")
    return tag, digest


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[tuple[str, bool]]]) -> str:
    out = ["<table>", "<thead>", "<tr>"]
    for header in headers:
        out.append(f"<th>{html.escape(str(header), quote=False)}</th>")
    out.extend(["</tr>", "</thead>", "<tbody>"])
    for row in rows:
        cells = []
        for text, right in row:
            escaped = html.escape(str(text), quote=False)
            if right:
                cells.append(f'<td align="right">{escaped}</td>')
            else:
                cells.append(f"<td>{escaped}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.extend(["</tbody>", "</table>"])
    return "\n".join(out)


def render_software_env(env: Mapping[str, Any]) -> str:
    tag, digest = _image_parts(env)
    if tag is None and digest is None:
        image_value = "not collected"
    else:
        image_value = f"{_nc(tag)} ({_nc(digest)})"
    vllm_version = env.get("vllm") or env.get("vllm_version")
    vllm_ascend_version = env.get("vllm_ascend") or env.get("vllm_ascend_version")
    if vllm_version is None and vllm_ascend_version is None:
        vllm_value = "not collected"
    else:
        vllm_value = f"vLLM {_nc(vllm_version)}; vLLM-Ascend {_nc(vllm_ascend_version)}"
    omni_version = env.get("vllm_omni_version")
    omni_commit = env.get("vllm_omni_commit") or env.get("vllm_omni_git_sha")
    if omni_version is None and omni_commit is None:
        omni_value = "not collected"
    elif omni_version is not None and omni_commit is not None:
        omni_value = f"{omni_version} ({omni_commit})"
    else:
        omni_value = _nc(omni_version if omni_version is not None else omni_commit)
    runtime_parts = [
        ("CANN", env.get("cann_version") or env.get("cann")),
        ("torch_npu", env.get("torch_npu")),
        ("PyTorch", env.get("torch") or env.get("pytorch")),
    ]
    if all(value is None for _label, value in runtime_parts):
        runtime_value = "not collected"
    else:
        rendered: list[str] = []
        for label, value in runtime_parts:
            if value is None:
                rendered.append(f"{label} not collected")
                continue
            text = str(value)
            rendered.append(text if text.lower().startswith(label.lower()) else f"{label} {text}")
        runtime_value = "; ".join(rendered)
    env_vars = env.get("env")
    public_vars: dict[str, Any] = {}
    if isinstance(env_vars, Mapping):
        for key, value in env_vars.items():
            if str(key) in PUBLIC_ENV_KEYS and value is not None:
                public_vars[str(key)] = value
    if public_vars:
        env_value = "; ".join(f"{key}={_nc(value)}" for key, value in sorted(public_vars.items()))
    else:
        env_value = "not collected"
    rows = [
        [("Image", False), (image_value, False)],
        [("OS", False), (_nc(env.get("os")), False)],
        [("vLLM / vLLM-Ascend", False), (vllm_value, False)],
        [("vLLM-Omni", False), (omni_value, False)],
        [("Runtime", False), (runtime_value, False)],
        [("Driver", False), (_nc(env.get("driver_version")), False)],
        [("Environment", False), (env_value, False)],
    ]
    return _html_table(["Item", "Value"], rows)


def render_measured_env(env: Mapping[str, Any], *, measured_at: str | None = None) -> str:
    tag, digest = _image_parts(env)
    measured_value = measured_at if measured_at is not None else env.get("measured_at")
    row = [
        (_nc(env.get("hardware")), False),
        (_nc(tag), False),
        (_nc(digest), False),
        (_nc(env.get("vllm_omni_tag")), False),
        (_nc(env.get("vllm_omni_commit")), False),
        (_nc(env.get("cann_version") or env.get("cann")), False),
        (_nc(env.get("torch_npu")), False),
        (_nc(measured_value), False),
    ]
    return _html_table(
        ["Hardware", "Image", "digest", "vllm-omni tag", "commit", "CANN", "torch_npu", "Measured at"],
        [row],
    )


def _missing_reason(summary: Mapping[str, Any] | None, *, field: str = "latency") -> str:
    if summary is None:
        return "memory not measured" if field == "memory" else "not measured"
    if not summary_is_success(summary):
        error = str(summary.get("error") or "failed")
        return "OOM" if "oom" in error.lower() else error
    if field == "latency":
        return "missing latency" if not isinstance(summary.get("median_s"), (int, float)) else "not measured"
    memory = summary.get("memory")
    if not isinstance(memory, Mapping) or not isinstance(memory.get("peak_hbm_per_die_gb"), (int, float)):
        return "memory not collected"
    return "not measured"


def _fmt_latency(value: Any) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "—"
    return f"{float(value):.2f} s"


def _fmt_hbm(value: Any) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "—"
    return f"{float(value):.1f} GB"


def _format_image_counts(counts: Sequence[int]) -> str:
    values = sorted({int(count) for count in counts})
    if not values:
        return ""
    parts: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        parts.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    parts.append(str(start) if start == previous else f"{start}-{previous}")
    return f"{', '.join(parts)} img"


def _missing_note(
    missing: Sequence[tuple[str, Mapping[str, Any], str]],
    *,
    task: str,
    profile_order: Sequence[str],
) -> list[str]:
    if not missing:
        return []
    groups: dict[tuple[int, int, str], list[tuple[str, int | None]]] = {}
    for profile, workload, reason in missing:
        key = (int(workload["width"]), int(workload["height"]), reason)
        count = int(workload["condition_images"]) if task == "edit" else None
        groups.setdefault(key, []).append((str(profile).upper(), count))
    profile_rank = {str(profile).upper(): index for index, profile in enumerate(profile_order)}
    parts: list[str] = []
    needs_single_card_note = False
    for (width, height, reason), cells in groups.items():
        profiles: list[str] = []
        counts: list[int] = []
        for profile, count in cells:
            if profile not in profiles:
                profiles.append(profile)
            if count is not None:
                counts.append(count)
        profiles.sort(key=lambda profile: profile_rank.get(profile, len(profile_rank)))
        resolution = f"{width}x{height}"
        counts_suffix = f" ({_format_image_counts(counts)})" if counts else ""
        parts.append(f"{'/'.join(profiles)} × {resolution}{counts_suffix} — {reason}")
        if task == "edit" and resolution == "2048x2048" and reason == "OOM":
            needs_single_card_note = True
    note = "; ".join(parts)
    if needs_single_card_note:
        note += " (2048x2048 cannot run on a single card; SP does not shard weights)"
    return [f"<p>Missing cells: {html.escape(note + '.', quote=False)}</p>"]


def render_latency_table(
    campaign: Mapping[str, Any],
    summaries: Mapping[tuple[str, str], Mapping[str, Any]],
) -> str:
    task = campaign["task"]
    model_name = str(campaign["model"]["display_name"])
    steps = str(int(campaign["generation"]["steps"]))
    profiles = list(campaign["profiles"].keys())
    headers = ["Model", "Workload", "Steps", *[p.upper() for p in profiles]]
    rows: list[list[tuple[str, bool]]] = []
    missing: list[tuple[str, Mapping[str, Any], str]] = []
    for workload in campaign["workloads"]:
        name = str(workload["name"])
        if task == "t2i":
            label = f"{workload['width']}x{workload['height']}"
        else:
            label = f"{workload['width']}x{workload['height']}, {workload['condition_images']} img"
        row: list[tuple[str, bool]] = [
            (model_name, False),
            (label, False),
            (steps, True),
        ]
        for profile in profiles:
            summary = summaries.get((profile, name))
            if summary is not None and not summary_matches_campaign(
                summary, campaign, profile=profile, workload=name, run_kind="latency"
            ):
                summary = None
            median = summary.get("median_s") if summary is not None else None
            if (
                summary is not None
                and summary_is_success(summary)
                and isinstance(median, (int, float))
                and not isinstance(median, bool)
            ):
                row.append((_fmt_latency(median), True))
            else:
                row.append(("—", True))
                reason = _missing_reason(summary, field="latency")
                missing.append((str(profile), workload, reason))
        rows.append(row)
    lines = _html_table(headers, rows).splitlines()
    lines.extend(_missing_note(missing, task=str(task), profile_order=[str(p) for p in profiles]))
    return "\n".join(lines)


def render_peak_hbm_table(
    campaign: Mapping[str, Any],
    summaries: Mapping[tuple[str, str], Mapping[str, Any]],
) -> str:
    model_name = str(campaign["model"]["display_name"])
    task_label = str(campaign["task_label"])
    headers = ["Model", "Task", "Parallelism", "Resolution", "NPU dies", "Peak HBM/die"]
    wmap = {str(w["name"]): w for w in campaign["workloads"]}
    rows: list[list[tuple[str, bool]]] = []
    missing: list[tuple[str, Mapping[str, Any], str]] = []
    for name in campaign["memory_table"]:
        workload = wmap.get(str(name))
        if workload is None:
            continue
        if campaign["task"] == "edit":
            resolution = f"{workload['width']}x{workload['height']}, {workload['condition_images']} img"
        else:
            resolution = f"{workload['width']}x{workload['height']}"
        for profile in campaign["profiles"]:
            profile_cfg = campaign["profiles"][profile]
            summary = summaries.get((profile, str(name)))
            if summary is not None and not summary_matches_campaign(
                summary, campaign, profile=profile, workload=str(name), run_kind="memory"
            ):
                summary = None
            memory = summary.get("memory") if isinstance(summary, Mapping) else None
            peak = memory.get("peak_hbm_per_die_gb") if isinstance(memory, Mapping) else None
            if summary_is_success(summary) and isinstance(peak, (int, float)):
                peak_text = _fmt_hbm(peak)
            else:
                peak_text = "—"
                reason = _missing_reason(summary, field="memory")
                missing.append((str(profile), workload, reason))
            row: list[tuple[str, bool]] = [
                (model_name, False),
                (task_label, False),
                (profile.upper(), False),
                (resolution, False),
                (str(int(profile_cfg["device_count"])), True),
                (peak_text, True),
            ]
            rows.append(row)
    lines = _html_table(headers, rows).splitlines()
    lines.extend(
        _missing_note(
            missing,
            task=str(campaign["task"]),
            profile_order=[str(profile) for profile in campaign["profiles"]],
        )
    )
    return "\n".join(lines)


def latest_measurement_timestamp(
    campaign: Mapping[str, Any],
    latency_summaries: Mapping[tuple[str, str], Mapping[str, Any]],
    memory_summaries: Mapping[tuple[str, str], Mapping[str, Any]],
) -> str | None:
    stamps: list[str] = []
    for run_kind, summaries in (("latency", latency_summaries), ("memory", memory_summaries)):
        for (profile, workload), summary in summaries.items():
            if not summary_is_current(
                summary, campaign, profile=str(profile), workload=str(workload), run_kind=run_kind
            ):
                continue
            stamp = summary.get("timestamp")
            if isinstance(stamp, str) and stamp.strip():
                stamps.append(stamp.strip())
    return max(stamps) if stamps else None


def build_replacements(
    campaign: Mapping[str, Any],
    env: Mapping[str, Any],
    latency_summaries: Mapping[tuple[str, str], Mapping[str, Any]],
    memory_summaries: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, str]:
    measured_at = latest_measurement_timestamp(campaign, latency_summaries, memory_summaries)
    return {
        "software-env": render_software_env(env),
        "measured-env": render_measured_env(env, measured_at=measured_at),
        f"{campaign['task']}-latency": render_latency_table(campaign, latency_summaries),
        "peak-hbm": render_peak_hbm_table(campaign, memory_summaries),
    }


def check_recipe(
    recipe_text: str,
    campaign: Mapping[str, Any],
    results_root: str | Path,
    machine: str,
) -> tuple[dict[str, str], list[str]]:
    """Validate markers and report which blocks have no measured data yet."""
    required = block_ids_for(campaign)
    extract_blocks(recipe_text, required)
    env = load_environment(results_root, machine)
    latency_summaries = load_summaries(results_root, machine, "latency", campaign=campaign)
    memory_summaries = load_summaries(results_root, machine, "memory", campaign=campaign)
    latency_has_data = any(
        summary_is_current(
            latency_summaries.get((profile, str(workload["name"]))),
            campaign,
            profile=profile,
            workload=str(workload["name"]),
            run_kind="latency",
        )
        for profile in campaign["profiles"]
        for workload in campaign["workloads"]
    )
    peak_has_data = False
    for profile in campaign["profiles"]:
        for name in campaign["memory_table"]:
            summary = memory_summaries.get((profile, str(name)))
            if not summary_is_current(summary, campaign, profile=profile, workload=str(name), run_kind="memory"):
                continue
            memory = summary.get("memory") if isinstance(summary, Mapping) else None
            if isinstance(memory, Mapping) and isinstance(memory.get("peak_hbm_per_die_gb"), (int, float)):
                peak_has_data = True
                break
        if peak_has_data:
            break
    status: dict[str, str] = {}
    for block_id in required:
        if block_id in {"software-env", "measured-env"}:
            has_data = bool(env)
        elif block_id == f"{campaign['task']}-latency":
            has_data = latency_has_data
        else:
            has_data = peak_has_data
        status[block_id] = "data available" if has_data else "no data"
    return status, required


def default_recipe_path(campaign: Mapping[str, Any], campaign_dir: str | Path) -> Path:
    from .campaign import repo_root_from_campaign_dir

    return repo_root_from_campaign_dir(campaign_dir) / campaign["recipe"]


def fill_recipe_file(
    *,
    recipe_path: str | Path,
    campaign: Mapping[str, Any],
    results_root: str | Path,
    machine: str,
    check: bool = False,
) -> int:
    path = Path(recipe_path)
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RecipeError(f"{path}: recipe must be UTF-8: {exc}") from exc
    required = block_ids_for(campaign)
    if check:
        status, required = check_recipe(text, campaign, results_root, machine)
        print(f"recipe: {path}")
        print(f"markers: OK ({', '.join(required)})")
        for block_id in required:
            print(f"{block_id}: {status[block_id]}")
        return 0
    env = load_environment(results_root, machine)
    latency_summaries = load_summaries(results_root, machine, "latency", campaign=campaign)
    memory_summaries = load_summaries(results_root, machine, "memory", campaign=campaign)
    replacements = build_replacements(campaign, env, latency_summaries, memory_summaries)
    new_text = replace_recipe_blocks(text, replacements, required)
    path.write_bytes(new_text.encode("utf-8"))
    missing_cells = new_text.count('<td align="right">—</td>')
    print(f"wrote {path} ({len(required)} blocks filled, {missing_cells} missing numeric cell(s))")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default=None)
    parser.add_argument("--recipe", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--machine", default="a3")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    scripts_dir = Path(__file__).resolve().parent.parent
    campaign_dir = scripts_dir.parent
    campaign_path = Path(args.campaign) if args.campaign else campaign_dir / "campaign.json"
    try:
        campaign = load_campaign(campaign_path)
        if args.recipe:
            recipe_path = Path(args.recipe)
        elif args.campaign:
            from .campaign import repo_root_from_campaign_dir

            recipe_path = repo_root_from_campaign_dir(campaign_dir) / campaign["recipe"]
        else:
            recipe_path = default_recipe_path(campaign, campaign_dir)
        results_root = Path(args.results_dir) if args.results_dir else campaign_dir / campaign["results_dir"]
        return fill_recipe_file(
            recipe_path=recipe_path,
            campaign=campaign,
            results_root=results_root,
            machine=args.machine,
            check=args.check,
        )
    except (CampaignError, RecipeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
