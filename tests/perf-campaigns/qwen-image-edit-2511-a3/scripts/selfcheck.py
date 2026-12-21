#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local stdlib self-check for campaign parsing, launch planning, summaries and recipe fill."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
import re
import runpy
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
CAMPAIGN_DIR = SCRIPTS_DIR.parent
REPO_ROOT = CAMPAIGN_DIR.parents[2]
TESTS_DIR = CAMPAIGN_DIR.parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib import environment as environment_lib  # noqa: E402
from lib import setup_env as setup_env_lib  # noqa: E402
from lib.campaign import (  # noqa: E402
    PROFILE_ORDER,
    CampaignError,
    campaign_digest,
    config_campaign_rel,
    load_campaign,
    resolve_profile_devices,
    resolve_request_timeout,
    resolve_run_timeout,
    resolve_server_start_timeout,
    run_counts,
    validate_campaign,
)
from lib.configs import (  # noqa: E402
    build_config,
    build_memory_config,
    dumps_config,
    generation_extra_body,
    resolve_model_ref,
    select_workloads,
    test_name_for,
)
from lib.environment import (  # noqa: E402
    InputVerificationError,
    collect_cann_version,
    image_manifest_url,
    omitted_env_key_names,
    parse_direct_url_commit,
    parse_docker_content_digest,
    parse_driver_version,
    parse_image_reference,
    parse_version_file_commit,
    public_env_values,
    resolve_model_snapshot,
    resolve_registry_image_digest,
    resolve_vllm_omni_runtime,
    verify_inputs,
)
from lib.evidence import EvidenceError, build_evidence  # noqa: E402
from lib.plan import (  # noqa: E402
    latency_phase_plans,
    latency_summary_path,
    memory_run_plans,
    memory_summary_path,
    timeout_values,
)
from lib.recipe import (  # noqa: E402
    RecipeError,
    block_ids_for,
    build_replacements,
    check_recipe,
    extract_blocks,
    fill_recipe_file,
    load_environment,
    load_summaries,
    parse_recipe_blocks,
    render_latency_table,
    render_peak_hbm_table,
    render_software_env,
    replace_recipe_blocks,
)
from lib.setup_env import (  # noqa: E402
    EXIT_ERROR,
    EXIT_INSTALL,
    EXIT_SKIP,
    decide_setup_action,
    read_setup_state,
    runtime_version_status,
    runtime_version_warning,
    select_runtime_version,
    write_setup_state,
)
from lib.summarize import (  # noqa: E402
    build_failed_summary,
    classify_failure,
    parse_npu_hbm_used_mb,
    record_to_summary,
    refresh_failures,
    select_latest_record,
    summarize_memory,
    summarize_run,
    summary_is_success,
)


def _npu_line(phy_id: int, used_mb: int) -> str:
    return (
        f"| 0     {phy_id}                   | 0000:00:00.0  | 0           0    / 0          {used_mb}/ 65536         |"
    )


def _sample_env() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "slug": load_campaign(CAMPAIGN_DIR / "campaign.json")["slug"],
        "machine": "a3",
        "installed_by_setup": False,
        "collected_at": "2026-12-16T00:00:00Z",
        "hardware": "Atlas 800I A3",
        "os": "Linux test",
        "python": "3.11.9",
        "image": {
            "tag": "quay.io/ascend/vllm-omni:v0.34.0-a3",
            "digest": "sha256:" + "a" * 64,
            "repo_digests": ["quay.io/ascend/vllm-omni@sha256:" + "a" * 64],
        },
        "cann_version": "CANN 9.3.0",
        "torch_npu": "2.10.0.post7",
        "torch": "2.10.0+cpu",
        "vllm": "0.10.0",
        "vllm_ascend": "0.34.0",
        "triton_ascend": "3.2.0",
        "vllm_omni_version": "0.34.0",
        "vllm_omni_commit": "0" * 40,
        "vllm_omni_tag": "v0.34.0",
        "campaign_checkout_commit": "f" * 40,
        "runner_vllm_omni": {
            "file": "/workspace/vllm_omni/__init__.py",
            "checkout_commit": "f" * 40,
        },
        "driver_version": "25.5.0",
        "env": {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        },
        "env_omitted_keys": [],
        "inputs_verified": [{"path": "prompts/x", "sha256_expected": "0" * 64, "sha256_actual": "0" * 64, "ok": True}],
        "model_snapshot": {"found": True, "revision_verified": True},
    }


def _success_summary(
    campaign: dict[str, Any],
    profile: str,
    workload: dict[str, Any],
    median: float,
    peak_gb: float,
    *,
    run_kind: str = "latency",
) -> dict[str, Any]:
    devices = [str(i) for i in range(int(campaign["profiles"][profile]["device_count"]))]
    memory: dict[str, Any] | None = None
    if run_kind == "memory":
        per_die = {
            device: {"peak_gb": peak_gb, "mean_gb": peak_gb - 1.0, "peak_mb": peak_gb * 1024, "samples": 3}
            for device in devices
        }
        memory = {
            "unit": "GB",
            "mb_per_gb": 1024.0,
            "devices": devices,
            "per_die": per_die,
            "peak_hbm_per_die_gb": peak_gb,
            "mean_hbm_per_die_gb": peak_gb - 1.0,
            "complete": True,
        }
    generation = campaign["generation"]
    num_prompts = int(campaign["memory_run"]["num_prompts"]) if run_kind == "memory" else int(workload["num_prompts"])
    warmup = (
        int(campaign["memory_run"]["warmup_requests"]) if run_kind == "memory" else int(workload["warmup_requests"])
    )
    return {
        "schema_version": 1,
        "slug": campaign["slug"],
        "machine": "a3",
        "profile": profile,
        "workload": workload["name"],
        "run_kind": run_kind,
        "run_id": "test-run",
        "task": campaign["task"],
        "model_id": campaign["model"]["hf_id"],
        "model_revision": campaign["model"]["revision"],
        "campaign_digest": campaign_digest(campaign, profile=profile, workload=workload["name"], run_kind=run_kind),
        "git_sha": "1" * 40,
        "timestamp": "2026-12-16T00:00:00Z",
        "steps": generation["steps"],
        "true_cfg_scale": generation["true_cfg_scale"],
        "guidance_scale": generation.get("guidance_scale"),
        "negative_prompt": generation.get("negative_prompt"),
        "width": workload["width"],
        "height": workload["height"],
        "condition_images": workload["condition_images"],
        "num_prompts": num_prompts,
        "warmup_requests": warmup,
        "max_concurrency": workload["max_concurrency"],
        "status": "success",
        "error": None,
        "median_s": median,
        "mean_s": median + 0.1,
        "p95_s": median + 0.5,
        "p99_s": median + 0.7,
        "throughput_qps": 1.0 / median,
        "completed": num_prompts,
        "failed": 0,
        "request_errors": [],
        "memory": memory,
        "artifacts": {},
    }


def _write_summary(root: Path, summary: dict[str, Any]) -> Path:
    path = (
        root / "a3" / "summaries" / str(summary["run_kind"]) / str(summary["profile"]) / f"{summary['workload']}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path


def _failed_summary(
    campaign: dict[str, Any], profile: str, workload: dict[str, Any], *, run_kind: str, reason: str
) -> dict[str, Any]:
    return build_failed_summary(
        campaign,
        machine="a3",
        profile=profile,
        git_sha="1" * 40,
        workload=workload,
        reason=reason,
        artifacts={},
        timestamp="2026-12-16T00:00:00Z",
        memory=None,
        run_kind=run_kind,
    )


def _make_results_root(
    tmp: Path,
    campaign: dict[str, Any],
    *,
    missing_latency: tuple[str, str] | None = None,
    failed_latency: tuple[str, str] | None = None,
    missing_memory: tuple[str, str] | None = None,
    failed_memory: tuple[str, str] | None = None,
    fail_reason: str = "OOM",
    include_env: bool = True,
) -> Path:
    results_root = tmp / "results"
    machine_dir = results_root / "a3"
    machine_dir.mkdir(parents=True, exist_ok=True)
    if include_env:
        (machine_dir / "environment.json").write_text(json.dumps(_sample_env(), indent=2) + "\n", encoding="utf-8")
    profiles = [p for p in PROFILE_ORDER if p in campaign["profiles"]]
    workloads = campaign["workloads"]
    for p_index, profile in enumerate(profiles):
        for w_index, workload in enumerate(workloads):
            key = (profile, workload["name"])
            if key == missing_latency:
                continue
            if key == failed_latency:
                summary = _failed_summary(campaign, profile, workload, run_kind="latency", reason=fail_reason)
            else:
                summary = _success_summary(
                    campaign,
                    profile,
                    workload,
                    median=5.0 + p_index + w_index * 0.5,
                    peak_gb=20.0,
                    run_kind="latency",
                )
            _write_summary(results_root, summary)
        for m_index, memory_name in enumerate(campaign["memory_table"]):
            workload = next(w for w in workloads if w["name"] == memory_name)
            key = (profile, memory_name)
            if key == missing_memory:
                continue
            if key == failed_memory:
                summary = _failed_summary(campaign, profile, workload, run_kind="memory", reason=fail_reason)
            else:
                summary = _success_summary(
                    campaign,
                    profile,
                    workload,
                    median=20.0 + p_index + m_index * 0.5,
                    peak_gb=20.0 + p_index + m_index * 0.1,
                    run_kind="memory",
                )
            _write_summary(results_root, summary)
    return results_root


def _recipe_template(task: str) -> str:
    placeholder = "_Not measured yet: this table is filled by the measurement run._"
    return (
        "# Title\n\nintro sentinel\n\n"
        "<!-- fill:begin software-env -->\n"
        f"{placeholder}\n"
        "<!-- fill:end software-env -->\n\n"
        f"<!-- fill:begin {task}-latency -->\n"
        f"{placeholder}\n"
        f"<!-- fill:end {task}-latency -->\n\n"
        "<!-- fill:begin peak-hbm -->\n"
        f"{placeholder}\n"
        "<!-- fill:end peak-hbm -->\n\n"
        "footer sentinel\n"
    )


class CampaignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")

    def test_campaign_valid_and_inputs_verified(self) -> None:
        self.assertEqual(self.campaign["slug"], CAMPAIGN_DIR.name)
        self.assertIn(self.campaign["task"], {"t2i", "edit"})
        self.assertEqual(
            self.campaign["endpoint"],
            "/v1/images/generations" if self.campaign["task"] == "t2i" else "/v1/images/edits",
        )
        for profile in PROFILE_ORDER:
            self.assertIn(profile, self.campaign["profiles"])
            self.assertIs(self.campaign["profiles"][profile]["serve_args"]["vae-use-tiling"], True)
        self.assertEqual(self.campaign["generation"]["negative_prompt"], " ")
        self.assertEqual(self.campaign["generation"]["warmup_num_inference_steps"], 2)
        self.assertEqual(self.campaign["max_samples_per_cell"], 1)
        self.assertEqual(self.campaign["sample_workloads"], [w["name"] for w in self.campaign["workloads"]])
        self.assertEqual(self.campaign["timeouts"]["run_s"], 28800)
        for workload in self.campaign["workloads"]:
            self.assertIsInstance(workload.get("label"), str)
            self.assertTrue(workload["label"].strip())
        self.assertTrue(all(int(w["num_prompts"]) == 5 for w in self.campaign["workloads"]))
        self.assertEqual(self.campaign["memory_run"]["num_prompts"], 1)
        self.assertEqual(self.campaign["memory_run"]["warmup_requests"], 1)
        self.assertTrue(self.campaign["memory_table"])
        self.assertTrue(
            all(name.endswith("_3img") for name in self.campaign["memory_table"])
            if self.campaign["task"] == "edit"
            else True
        )
        records = verify_inputs(CAMPAIGN_DIR, self.campaign)
        self.assertTrue(records)
        self.assertTrue(all(record["ok"] for record in records))
        for workload in self.campaign["workloads"]:
            dataset = CAMPAIGN_DIR / self.campaign["prompts_dir"] / workload["dataset"]
            self.assertTrue(dataset.is_file(), dataset)
            lines = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(lines)
            for row in lines:
                self.assertTrue(str(row.get("prompt", "")).strip())
                if self.campaign["task"] == "edit":
                    paths = row.get("image_paths") or []
                    self.assertEqual(len(paths), workload["condition_images"])
                    for rel in paths:
                        self.assertTrue((TESTS_DIR / rel).is_file(), rel)
                        self.assertTrue(rel.startswith(config_campaign_rel(self.campaign) + "/inputs/assets/"))
        if self.campaign["task"] == "t2i":
            rows = [
                json.loads(line)
                for line in (CAMPAIGN_DIR / "inputs/prompts/t2i.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([row["seed"] for row in rows], list(range(42, 62)))
        for i in (1, 2, 3):
            data = (CAMPAIGN_DIR / f"inputs/assets/ref{i}.png").read_bytes()
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            width, height = struct.unpack(">II", data[16:24])
            self.assertEqual((width, height), (1024, 1024))

    def test_campaign_invalid_fields_rejected(self) -> None:
        mutations: list[tuple[str, Any]] = []

        def mutate(name: str, func: Any) -> None:
            data = copy.deepcopy(self.campaign)
            func(data)
            mutations.append((name, data))

        mutate("missing model.hf_id", lambda d: d["model"].pop("hf_id"))
        mutate("bad revision", lambda d: d["model"].__setitem__("revision", "main"))
        mutate("missing endpoint", lambda d: d.pop("endpoint"))
        mutate("wrong endpoint", lambda d: d.__setitem__("endpoint", "/v1/chat/completions"))
        mutate("missing generation.steps", lambda d: d["generation"].pop("steps"))
        mutate("negative prompt non-string", lambda d: d["generation"].__setitem__("negative_prompt", True))
        mutate(
            "bad warmup_num_inference_steps bool",
            lambda d: d["generation"].__setitem__("warmup_num_inference_steps", True),
        )
        mutate(
            "bad warmup_num_inference_steps zero",
            lambda d: d["generation"].__setitem__("warmup_num_inference_steps", 0),
        )
        mutate("bad max_samples_per_cell bool", lambda d: d.__setitem__("max_samples_per_cell", True))
        mutate("bad max_samples_per_cell zero", lambda d: d.__setitem__("max_samples_per_cell", 0))
        mutate("empty workload label", lambda d: d["workloads"][0].__setitem__("label", " "))
        mutate("non-string workload label", lambda d: d["workloads"][0].__setitem__("label", 1))
        mutate("empty workloads", lambda d: d.__setitem__("workloads", []))
        mutate("workload missing width", lambda d: d["workloads"][0].pop("width"))
        mutate("duplicate workload", lambda d: d["workloads"].append(copy.deepcopy(d["workloads"][0])))
        mutate("bad profile args", lambda d: d["profiles"]["tp2"]["serve_args"].pop("tensor-parallel-size"))
        mutate("profile devices mismatch", lambda d: d["profiles"]["sp4"].__setitem__("devices", ["0"]))
        mutate("unknown memory table workload", lambda d: d.__setitem__("memory_table", ["nope"]))
        mutate("unknown memory table", lambda d: d.__setitem__("memory_table", ["nope"]))
        mutate("smoke profile not tp1", lambda d: d["smoke"].__setitem__("profile", "sp4"))
        mutate("missing memory_run", lambda d: d.pop("memory_run"))
        mutate("bad memory_run prompts", lambda d: d["memory_run"].__setitem__("num_prompts", 0))
        mutate("missing timeouts", lambda d: d.pop("timeouts"))
        mutate("bad server timeout", lambda d: d["timeouts"].__setitem__("server_start_s", 0))
        mutate("bad request timeout", lambda d: d["timeouts"].__setitem__("request_s", -1))
        mutate("fractional server timeout", lambda d: d["timeouts"].__setitem__("server_start_s", 1.5))
        mutate("fractional request timeout", lambda d: d["timeouts"].__setitem__("request_s", 1.5))
        mutate("missing run timeout", lambda d: d["timeouts"].pop("run_s"))
        mutate("bad run timeout", lambda d: d["timeouts"].__setitem__("run_s", 0))
        mutate(
            "fractional override timeout",
            lambda d: (
                d["timeouts"]["request_s_overrides"].__setitem__("t2i_2048x2048", 1.5)
                if "t2i_2048x2048" in d["timeouts"]["request_s_overrides"]
                else d["timeouts"]["request_s_overrides"].__setitem__("edit_2048x2048_3img", 1.5)
            ),
        )
        mutate("relative model.local_path", lambda d: d["model"].__setitem__("local_path", "relative/models/path"))
        mutate(
            "timeout override unknown workload",
            lambda d: d["timeouts"]["request_s_overrides"].__setitem__("unknown", 10),
        )
        mutate(
            "unknown profile",
            lambda d: d["profiles"].__setitem__(
                "sp8",
                {
                    "device_count": 8,
                    "devices": [str(i) for i in range(8)],
                    "serve_args": {"num-gpus": 8, "ulysses-degree": 8, "ulysses-mode": "strict"},
                },
            ),
        )
        for name, data in mutations:
            with self.subTest(name=name):
                with self.assertRaises(CampaignError):
                    validate_campaign(data)

    def test_plan_b_optional_fields_and_negative_prompt(self) -> None:
        for value in (None, " ", "explicit negative"):
            with self.subTest(negative_prompt=value):
                data = copy.deepcopy(self.campaign)
                data["generation"]["negative_prompt"] = value
                validated = validate_campaign(data)
                self.assertEqual(validated["generation"]["negative_prompt"], value)
        invalid_negative: list[Any] = [True, 1, 1.5, [], {}]
        for invalid_value in invalid_negative:
            with self.subTest(invalid_negative_prompt=invalid_value):
                data = copy.deepcopy(self.campaign)
                data["generation"]["negative_prompt"] = invalid_value
                with self.assertRaises(CampaignError):
                    validate_campaign(data)

        omitted_warmup = copy.deepcopy(self.campaign)
        omitted_warmup["generation"].pop("warmup_num_inference_steps", None)
        validate_campaign(omitted_warmup)
        invalid_warmup: list[Any] = [0, -1, True, 1.5, "2", None]
        for invalid_value in invalid_warmup:
            with self.subTest(invalid_warmup=invalid_value):
                data = copy.deepcopy(self.campaign)
                data["generation"]["warmup_num_inference_steps"] = invalid_value
                with self.assertRaises(CampaignError):
                    validate_campaign(data)

        for allowed_samples in (None, 1, 3):
            with self.subTest(max_samples_per_cell=allowed_samples):
                data = copy.deepcopy(self.campaign)
                if allowed_samples is None:
                    data.pop("max_samples_per_cell", None)
                else:
                    data["max_samples_per_cell"] = allowed_samples
                validate_campaign(data)
        invalid_samples: list[Any] = [0, -1, True, 1.5, "1"]
        for invalid_value in invalid_samples:
            with self.subTest(invalid_max_samples=invalid_value):
                data = copy.deepcopy(self.campaign)
                data["max_samples_per_cell"] = invalid_value
                with self.assertRaises(CampaignError):
                    validate_campaign(data)

    def test_profiles_accept_optional_vae_use_tiling_bool(self) -> None:
        for bool_value in (True, False):
            data = copy.deepcopy(self.campaign)
            for profile in data["profiles"].values():
                profile["serve_args"]["vae-use-tiling"] = bool_value
            validated = validate_campaign(data)
            for profile in validated["profiles"].values():
                self.assertIs(profile["serve_args"]["vae-use-tiling"], bool_value)
        invalid_values: list[Any] = ["true", 1, None, []]
        for invalid_value in invalid_values:
            with self.subTest(invalid_value=invalid_value):
                data = copy.deepcopy(self.campaign)
                data["profiles"]["tp1"]["serve_args"]["vae-use-tiling"] = invalid_value
                with self.assertRaises(CampaignError):
                    validate_campaign(data)
        unknown = copy.deepcopy(self.campaign)
        unknown["profiles"]["tp1"]["serve_args"]["unknown-flag"] = True
        with self.assertRaises(CampaignError):
            validate_campaign(unknown)

    def test_model_local_path_accepts_posix_absolute(self) -> None:
        for local_path in ("/root/.cache/models/Qwen-Image-Edit-2511", str(Path.cwd() / "models")):
            with self.subTest(local_path=local_path):
                data = copy.deepcopy(self.campaign)
                data["model"]["local_path"] = local_path
                validated = validate_campaign(data)
                self.assertEqual(validated["model"]["local_path"], local_path)
        relative = copy.deepcopy(self.campaign)
        relative["model"]["local_path"] = "relative/models/path"
        with self.assertRaises(CampaignError):
            validate_campaign(relative)

    def test_resolve_devices_timeouts_and_counts(self) -> None:
        self.assertEqual(resolve_profile_devices(self.campaign, "tp1", {}), ["0"])
        env = {"DEVICES": "4,5,6,7"}
        self.assertEqual(resolve_profile_devices(self.campaign, "tp1", env), ["4"])
        self.assertEqual(resolve_profile_devices(self.campaign, "tp2", env), ["4", "5"])
        self.assertEqual(resolve_profile_devices(self.campaign, "sp2", env), ["4", "5"])
        self.assertEqual(resolve_profile_devices(self.campaign, "sp4", env), ["4", "5", "6", "7"])
        self.assertEqual(resolve_profile_devices(self.campaign, "tp1", {"DEVICES_TP1": "9"}), ["9"])
        with self.assertRaises(CampaignError):
            resolve_profile_devices(self.campaign, "sp4", {"DEVICES": "4,5"})
        with self.assertRaises(CampaignError):
            resolve_profile_devices(self.campaign, "tp1", {"DEVICES": "x"})
        self.assertEqual(resolve_server_start_timeout(self.campaign), 1800.0)
        self.assertEqual(resolve_run_timeout(self.campaign), 28800.0)
        self.assertEqual(resolve_request_timeout(self.campaign, [self.campaign["workloads"][0]["name"]]), 900.0)
        override_name = "t2i_2048x2048" if self.campaign["task"] == "t2i" else "edit_2048x2048_3img"
        self.assertEqual(resolve_request_timeout(self.campaign, [override_name]), 1800.0)
        self.assertEqual(timeout_values(self.campaign, [override_name]), (1800.0, 1800.0, 28800.0))
        counts = run_counts(self.campaign)
        if self.campaign["task"] == "t2i":
            self.assertEqual((counts["workloads"], counts["runs"]), (8, 32))
            self.assertEqual(counts["memory_table"], ["t2i_1328x1328", "t2i_2048x2048"])
        else:
            self.assertEqual((counts["workloads"], counts["runs"]), (6, 24))
            self.assertEqual(counts["memory_table"], ["edit_1024x1024_3img", "edit_2048x2048_3img"])
        self.assertEqual(counts["latency_service_starts"], 4)
        self.assertEqual(counts["memory_runs"], 8)
        self.assertEqual(counts["memory_service_starts"], 8)
        self.assertEqual(counts["total_service_starts"], 12)
        self.assertEqual(counts["measured_requests_per_profile"], 40 if self.campaign["task"] == "t2i" else 30)
        self.assertEqual(counts["memory_measured_requests_per_run"], 1)

    def test_campaign_digest_scope_per_run_kind(self) -> None:
        workload = self.campaign["workloads"][0]
        base_latency = campaign_digest(self.campaign, profile="tp1", workload=workload["name"], run_kind="latency")
        base_memory = campaign_digest(self.campaign, profile="tp1", workload=workload["name"], run_kind="memory")
        self.assertNotEqual(base_latency, base_memory)

        changed = copy.deepcopy(self.campaign)
        changed["memory_run"]["num_prompts"] += 1
        self.assertEqual(
            campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="latency"),
            base_latency,
        )
        self.assertNotEqual(
            campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="memory"),
            base_memory,
        )

        changed = copy.deepcopy(self.campaign)
        changed["memory_run"]["warmup_requests"] += 1
        self.assertEqual(
            campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="latency"),
            base_latency,
        )
        self.assertNotEqual(
            campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="memory"),
            base_memory,
        )

        changed = copy.deepcopy(self.campaign)
        changed["workloads"][0]["num_prompts"] += 1
        self.assertNotEqual(
            campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="latency"),
            base_latency,
        )
        self.assertEqual(
            campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="memory"),
            base_memory,
        )

        for mutator in (
            lambda d: d["generation"].__setitem__("steps", int(d["generation"]["steps"]) + 1),
            lambda d: d["generation"].__setitem__("negative_prompt", "explicit"),
            lambda d: d["generation"].__setitem__("warmup_num_inference_steps", 5),
            lambda d: d["model"].__setitem__("local_path", str(Path(tempfile.gettempdir()) / "local-ckpt")),
            lambda d: d["image"].__setitem__("tag", "quay.io/ascend/vllm-omni:other-tag"),
            lambda d: d["profiles"]["tp1"].__setitem__("device_count", 2),
        ):
            changed = copy.deepcopy(self.campaign)
            mutator(changed)
            self.assertNotEqual(
                campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="latency"),
                base_latency,
            )
            self.assertNotEqual(
                campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="memory"),
                base_memory,
            )
        # profile serve_args changes via an unvalidated copy must also invalidate both digests.
        changed = copy.deepcopy(self.campaign)
        changed["profiles"]["tp1"]["serve_args"]["num-gpus"] = 2
        self.assertNotEqual(
            campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="latency"),
            base_latency,
        )
        self.assertNotEqual(
            campaign_digest(changed, profile="tp1", workload=workload["name"], run_kind="memory"),
            base_memory,
        )


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")
        self.profiles = [p for p in PROFILE_ORDER if p in self.campaign["profiles"]]

    def test_profile_configs(self) -> None:
        variants: list[tuple[str, dict[str, Any]]] = [("committed", self.campaign)]
        if str(self.campaign["model"].get("local_path") or "").strip():
            cleared = copy.deepcopy(self.campaign)
            cleared["model"]["local_path"] = ""
            variants.append(("local_path_cleared", cleared))
        else:
            local = copy.deepcopy(self.campaign)
            local["model"]["local_path"] = f"/root/.cache/models/{self.campaign['model']['hf_id']}"
            variants.append(("local_path_set", local))
        for variant_name, campaign in variants:
            project_rel = config_campaign_rel(campaign)
            runner_task = "t2i" if campaign["task"] == "t2i" else "i2i"
            local_path = str(campaign["model"].get("local_path") or "").strip()
            for profile in self.profiles:
                with self.subTest(variant=variant_name, profile=profile):
                    config = build_config(campaign, profile, "a3")
                    self.assertEqual(len(config), 1)
                    case = config[0]
                    self.assertEqual(case["test_name"], test_name_for(campaign, profile))
                    self.assertEqual(case["server_type"], "vllm-omni")
                    self.assertEqual(case["benchmark_endpoint"], campaign["endpoint"])
                    expected_model = local_path or campaign["model"]["hf_id"]
                    self.assertEqual(case["server_params"]["model"], resolve_model_ref(campaign))
                    self.assertEqual(case["server_params"]["model"], expected_model)
                    serve_args = case["server_params"]["serve_args"]
                    for key, value in campaign["profiles"][profile]["serve_args"].items():
                        self.assertEqual(serve_args[key], value)
                    self.assertIs(serve_args["enforce-eager"], True)
                    self.assertIs(serve_args["trust-remote-code"], True)
                    if local_path:
                        self.assertNotIn("revision", serve_args)
                    else:
                        self.assertEqual(serve_args["revision"], campaign["model"]["revision"])
                    mark = case["mark"]
                    self.assertEqual(mark[0]["hardware_marks"]["res"], {"npu": "A3"})
                    self.assertEqual(
                        mark[0]["hardware_marks"]["num_cards"],
                        campaign["profiles"][profile]["device_count"],
                    )
                    self.assertEqual(mark[1:], ["full_model", "diffusion"])
                    params = case["benchmark_params"]
                    self.assertEqual([p["name"] for p in params], [w["name"] for w in campaign["workloads"]])
                    extra = generation_extra_body(campaign)
                    self.assertEqual(extra["true_cfg_scale"], 4.0)
                    self.assertEqual(extra["negative_prompt"], " ")
                    if campaign["task"] == "edit":
                        self.assertEqual(extra["guidance_scale"], 1.0)
                    else:
                        self.assertNotIn("guidance_scale", extra)
                    for param, workload in zip(params, campaign["workloads"]):
                        self.assertEqual(param["dataset"], "custom")
                        self.assertEqual(param["task"], runner_task)
                        self.assertEqual(
                            param["dataset-path"],
                            f"{project_rel}/inputs/prompts/{workload['dataset']}",
                        )
                        self.assertTrue((TESTS_DIR / param["dataset-path"]).is_file())
                        self.assertFalse(Path(param["dataset-path"]).is_absolute())
                        self.assertFalse(param["dataset-path"].startswith("tests/"))
                        self.assertEqual(param["num-prompts"], 5)
                        self.assertEqual(param["max-concurrency"], workload["max_concurrency"])
                        self.assertEqual(param["warmup-requests"], workload["warmup_requests"])
                        self.assertEqual(
                            param["warmup-num-inference-steps"],
                            int(campaign["generation"].get("warmup_num_inference_steps", 2)),
                        )
                        self.assertEqual(param["warmup-num-inference-steps"], 2)
                        self.assertEqual(param["width"], workload["width"])
                        self.assertEqual(param["height"], workload["height"])
                        self.assertEqual(param["num-inference-steps"], campaign["generation"]["steps"])
                        self.assertEqual(param["seed"], campaign["generation"]["seed"])
                        self.assertEqual(param["extra-body"], extra)
                        self.assertEqual("save-dir" in param, workload["name"] in campaign["sample_workloads"])
                        if "save-dir" in param:
                            self.assertTrue(param["save-dir"].startswith(f"{project_rel}/results/a3/samples/"))
                            self.assertFalse(param["save-dir"].startswith("tests/"))
        first = self.campaign["workloads"][0]["name"]
        config = build_config(self.campaign, self.profiles[0], "a3", only=[first])
        self.assertEqual([p["name"] for p in config[0]["benchmark_params"]], [first])
        with self.assertRaises(CampaignError):
            build_config(self.campaign, self.profiles[0], "a3", only=["missing-workload"])
        with self.assertRaises(CampaignError):
            select_workloads(self.campaign, only=["nope"])
        default_warmup = copy.deepcopy(self.campaign)
        default_warmup["generation"].pop("warmup_num_inference_steps", None)
        default_param = build_config(default_warmup, self.profiles[0], "a3")[0]["benchmark_params"][0]
        self.assertEqual(default_param["warmup-num-inference-steps"], 2)
        custom_warmup = copy.deepcopy(self.campaign)
        custom_warmup["generation"]["warmup_num_inference_steps"] = 5
        custom_param = build_config(custom_warmup, self.profiles[0], "a3")[0]["benchmark_params"][0]
        self.assertEqual(custom_param["warmup-num-inference-steps"], 5)

    def test_memory_configs(self) -> None:
        for profile in self.profiles:
            for name in self.campaign["memory_table"]:
                with self.subTest(profile=profile, workload=name):
                    config = build_memory_config(self.campaign, profile, "a3", name)
                    self.assertEqual(len(config), 1)
                    case = config[0]
                    self.assertIn(f"_memory_{name}", case["test_name"])
                    self.assertEqual(len(case["benchmark_params"]), 1)
                    param = case["benchmark_params"][0]
                    self.assertEqual(param["name"], name)
                    self.assertEqual(param["num-prompts"], 1)
                    self.assertEqual(param["warmup-requests"], 1)
                    self.assertEqual(param["warmup-num-inference-steps"], 2)
                    self.assertEqual(param["extra-body"]["negative_prompt"], " ")
                    self.assertNotIn("save-dir", param)
        bad_name = next(w["name"] for w in self.campaign["workloads"] if w["name"] not in self.campaign["memory_table"])
        with self.assertRaises(CampaignError):
            build_memory_config(self.campaign, self.profiles[0], "a3", bad_name)
        with self.assertRaises(CampaignError):
            build_config(
                self.campaign,
                self.profiles[0],
                "a3",
                only=list(self.campaign["memory_table"]),
                run_kind="memory",
            )

    def test_deterministic_and_cli(self) -> None:
        profile = self.profiles[0]
        first_text = dumps_config(build_config(self.campaign, profile, "a3"))
        second_text = dumps_config(build_config(self.campaign, profile, "a3"))
        self.assertEqual(first_text, second_text)
        memory_text = dumps_config(build_memory_config(self.campaign, profile, "a3", self.campaign["memory_table"][0]))
        self.assertEqual(
            memory_text,
            dumps_config(build_memory_config(self.campaign, profile, "a3", self.campaign["memory_table"][0])),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tp1.json"
            out2 = Path(tmp) / "tp1_again.json"
            for target in (out, out2):
                subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS_DIR / "make_config.py"),
                        "--machine",
                        "a3",
                        "--profile",
                        profile,
                        "--out",
                        str(target),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            self.assertEqual(out.read_bytes(), out2.read_bytes())
            self.assertEqual(out.read_text(encoding="utf-8"), first_text)
            mem_out = Path(tmp) / "memory.json"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "make_config.py"),
                    "--machine",
                    "a3",
                    "--profile",
                    profile,
                    "--only",
                    self.campaign["memory_table"][0],
                    "--run-kind",
                    "memory",
                    "--out",
                    str(mem_out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(mem_out.read_text(encoding="utf-8"), memory_text)

    def test_smoke_config(self) -> None:
        config = build_config(self.campaign, "tp1", "a3", smoke=True)
        self.assertEqual(len(config), 1)
        case = config[0]
        self.assertTrue(case["test_name"].endswith("_smoke"))
        self.assertEqual(len(case["benchmark_params"]), 1)
        param = case["benchmark_params"][0]
        self.assertEqual(param["num-prompts"], 1)
        self.assertEqual(param["warmup-requests"], 1)
        self.assertEqual(param["warmup-num-inference-steps"], 2)
        self.assertEqual(param["extra-body"]["negative_prompt"], " ")
        self.assertEqual(param["max-concurrency"], 1)
        with self.assertRaises(CampaignError):
            build_config(self.campaign, "tp2", "a3", smoke=True)

    def test_timeout_hook_patches_aiohttp(self) -> None:
        hook_path = SCRIPTS_DIR / "lib" / "timeout_hook" / "sitecustomize.py"
        self.assertTrue(hook_path.is_file())

        class FakeClientTimeout:
            def __init__(self, total: float | None = None) -> None:
                self.total = total

        class FakeClientSession:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.kwargs = kwargs

            async def _request(self, *args: Any, **kwargs: Any) -> Any:
                raise asyncio.TimeoutError

        fake_aiohttp = types.ModuleType("aiohttp")
        fake_aiohttp.ClientTimeout = FakeClientTimeout  # type: ignore[attr-defined]
        fake_aiohttp.ClientSession = FakeClientSession  # type: ignore[attr-defined]
        with (
            mock.patch.dict(sys.modules, {"aiohttp": fake_aiohttp}),
            mock.patch.dict("os.environ", {"DIFFUSION_REQUEST_TIMEOUT": "12.5"}),
        ):
            runpy.run_path(str(hook_path), run_name="_timeout_hook_test")
            session = FakeClientSession()
            timeout = session.kwargs["timeout"]
            self.assertEqual(timeout.total, 12.5)

            async def call_request() -> str:
                try:
                    await session._request()
                except TimeoutError as exc:
                    return str(exc)
                return ""

            self.assertIn("request timed out after 12.5s", asyncio.run(call_request()))


class PlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")
        self.profiles = [p for p in PROFILE_ORDER if p in self.campaign["profiles"]]

    def test_latency_resume_plans(self) -> None:
        workloads = self.campaign["workloads"]
        with tempfile.TemporaryDirectory() as tmp:
            results_root = Path(tmp) / "results"
            plans = latency_phase_plans(self.campaign, self.profiles, results_root=results_root, machine="a3")
            self.assertEqual([plan.profile for plan in plans], self.profiles)
            self.assertTrue(all(not plan.resumed for plan in plans))
            self.assertTrue(all(len(plan.pending_workloads) == len(workloads) for plan in plans))
            # Mark one profile complete and one workload on another profile successful.
            for workload in workloads:
                _write_summary(
                    results_root,
                    _success_summary(self.campaign, self.profiles[0], workload, 5.0, 20.0, run_kind="latency"),
                )
            _write_summary(
                results_root,
                _success_summary(self.campaign, self.profiles[1], workloads[0], 6.0, 20.0, run_kind="latency"),
            )
            plans = latency_phase_plans(self.campaign, self.profiles, results_root=results_root, machine="a3")
            self.assertNotIn(self.profiles[0], [plan.profile for plan in plans])
            partial = next(plan for plan in plans if plan.profile == self.profiles[1])
            self.assertTrue(partial.resumed)
            self.assertNotIn(workloads[0]["name"], partial.pending_workloads)
            self.assertEqual(partial.pending_workloads, tuple(w["name"] for w in workloads[1:]))
            # A failed summary stays pending until replaced.
            _write_summary(
                results_root,
                _failed_summary(self.campaign, self.profiles[1], workloads[1], run_kind="latency", reason="timeout"),
            )
            partial = next(
                plan
                for plan in latency_phase_plans(self.campaign, self.profiles, results_root=results_root, machine="a3")
                if plan.profile == self.profiles[1]
            )
            self.assertIn(workloads[1]["name"], partial.pending_workloads)
            # --only restricts pending work; --force resets success skipping.
            only_plan = latency_phase_plans(
                self.campaign,
                [self.profiles[0]],
                only=[workloads[0]["name"]],
                results_root=results_root,
                machine="a3",
            )
            self.assertEqual(only_plan, [])
            forced = latency_phase_plans(
                self.campaign,
                [self.profiles[0]],
                only=[workloads[0]["name"]],
                force=True,
                results_root=results_root,
                machine="a3",
            )
            self.assertEqual(forced[0].pending_workloads, (workloads[0]["name"],))
            # A changed campaign (different digest) invalidates an old success summary.
            changed = copy.deepcopy(self.campaign)
            changed["generation"]["steps"] += 1
            stale_plans = latency_phase_plans(
                changed,
                [self.profiles[0]],
                results_root=results_root,
                machine="a3",
            )
            self.assertEqual(stale_plans[0].pending_workloads, tuple(w["name"] for w in workloads))
            self.assertEqual(
                latency_summary_path(results_root, "a3", self.profiles[0], workloads[0]["name"]),
                results_root / "a3" / "summaries" / "latency" / self.profiles[0] / f"{workloads[0]['name']}.json",
            )

    def test_memory_resume_plans(self) -> None:
        memory_names = self.campaign["memory_table"]
        with tempfile.TemporaryDirectory() as tmp:
            results_root = Path(tmp) / "results"
            plans = memory_run_plans(self.campaign, self.profiles, results_root=results_root, machine="a3")
            self.assertEqual(len(plans), len(self.profiles) * len(memory_names))
            first_profile = self.profiles[0]
            first_workload = next(w for w in self.campaign["workloads"] if w["name"] == memory_names[0])
            _write_summary(
                results_root,
                _success_summary(self.campaign, first_profile, first_workload, 20.0, 30.0, run_kind="memory"),
            )
            plans = memory_run_plans(self.campaign, self.profiles, results_root=results_root, machine="a3")
            self.assertEqual(len(plans), len(self.profiles) * len(memory_names) - 1)
            self.assertNotIn((first_profile, memory_names[0]), [(p.profile, p.workload) for p in plans])
            second_workload = next(w for w in self.campaign["workloads"] if w["name"] == memory_names[-1])
            _write_summary(
                results_root,
                _failed_summary(self.campaign, first_profile, second_workload, run_kind="memory", reason="OOM"),
            )
            plans = memory_run_plans(self.campaign, self.profiles, results_root=results_root, machine="a3")
            self.assertIn((first_profile, memory_names[-1]), [(p.profile, p.workload) for p in plans])
            only_plans = memory_run_plans(
                self.campaign,
                [first_profile],
                only=[memory_names[0]],
                force=True,
                results_root=results_root,
                machine="a3",
            )
            self.assertEqual([(p.profile, p.workload) for p in only_plans], [(first_profile, memory_names[0])])
            # Changing memory_run invalidates old memory summaries (digest mismatch -> pending).
            changed = copy.deepcopy(self.campaign)
            changed["memory_run"]["num_prompts"] += 1
            stale_plans = memory_run_plans(
                changed,
                [first_profile],
                only=[memory_names[0]],
                results_root=results_root,
                machine="a3",
            )
            self.assertEqual([(p.profile, p.workload) for p in stale_plans], [(first_profile, memory_names[0])])
            self.assertEqual(
                memory_summary_path(results_root, "a3", first_profile, memory_names[0]),
                results_root / "a3" / "summaries" / "memory" / first_profile / f"{memory_names[0]}.json",
            )


class SummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")

    def test_npu_parser_and_memory(self) -> None:
        text = "\n".join(
            [
                _npu_line(0, 10240),
                _npu_line(1, 20480),
                _npu_line(0, 20480),
                _npu_line(1, 20480),
            ]
        )
        parsed = parse_npu_hbm_used_mb(text)
        self.assertEqual(parsed["0"], [10240, 20480])
        self.assertEqual(parsed["1"], [20480, 20480])
        memory = summarize_memory([text], ["0", "1"])
        assert memory is not None
        self.assertTrue(memory["complete"])
        self.assertEqual(memory["per_die"]["0"]["peak_gb"], 20.0)
        self.assertEqual(memory["per_die"]["0"]["mean_gb"], 15.0)
        self.assertEqual(memory["per_die"]["1"]["peak_gb"], 20.0)
        self.assertEqual(memory["peak_hbm_per_die_gb"], 20.0)
        partial = summarize_memory([text], ["0", "1", "2"])
        assert partial is not None
        self.assertFalse(partial["complete"])
        self.assertIsNone(partial["peak_hbm_per_die_gb"])
        self.assertIsNone(summarize_memory(["no rows"], ["0"]))

    def test_classify_failure(self) -> None:
        self.assertEqual(classify_failure(["RuntimeError: CUDA out of memory"]), "OOM")
        self.assertEqual(classify_failure([], "TimeoutError: request timed out"), "timeout")
        self.assertEqual(classify_failure(["request timed out after 900s"]), "timeout")
        self.assertEqual(classify_failure(["HTTP 500: Internal Server Error"]), "HTTP 500: Internal Server Error")
        self.assertEqual(classify_failure([], "all good"), "no successful result")

    def test_record_to_summary_and_latest(self) -> None:
        profile = "tp1"
        workload = self.campaign["workloads"][0]
        param = build_config(self.campaign, profile, "a3")[0]["benchmark_params"][0]
        record: dict[str, Any] = {
            "timestamp": "20261216-000001",
            "test_name": test_name_for(self.campaign, profile),
            "benchmark_params": dict(param, name=workload["name"]),
            "result": {
                "completed_requests": workload["num_prompts"],
                "failed_requests": 0,
                "latency_median": 12.345,
                "latency_mean": 12.4,
                "latency_p95": 13.0,
                "latency_p99": 14.0,
                "throughput_qps": 0.08,
                "request_errors": [],
            },
            "_raw_file": "raw.json",
        }
        memory = summarize_memory([_npu_line(0, 40960)], ["0"])
        summary = record_to_summary(
            self.campaign,
            machine="a3",
            profile=profile,
            git_sha="2" * 40,
            record=record,
            memory=None,
            artifacts={"raw_file": "raw.json"},
            run_kind="latency",
        )
        self.assertTrue(summary_is_success(summary))
        self.assertEqual(summary["run_kind"], "latency")
        self.assertEqual(
            summary["campaign_digest"],
            campaign_digest(self.campaign, profile=profile, workload=workload["name"], run_kind="latency"),
        )
        self.assertIsNone(summary["memory"])
        self.assertEqual(summary["median_s"], 12.345)
        self.assertEqual(summary["p95_s"], 13.0)
        self.assertEqual(summary["p99_s"], 14.0)
        self.assertEqual(summary["completed"], workload["num_prompts"])
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["width"], workload["width"])
        self.assertEqual(summary["condition_images"], workload["condition_images"])
        self.assertEqual(summary["model_revision"], self.campaign["model"]["revision"])
        memory_summary = record_to_summary(
            self.campaign,
            machine="a3",
            profile=profile,
            git_sha="2" * 40,
            record=record,
            memory=memory,
            artifacts={},
            run_kind="memory",
        )
        self.assertEqual(memory_summary["run_kind"], "memory")
        self.assertEqual(memory_summary["memory"]["per_die"]["0"]["peak_gb"], 40.0)
        missing_memory_summary = record_to_summary(
            self.campaign,
            machine="a3",
            profile=profile,
            git_sha="2" * 40,
            record=record,
            memory=None,
            artifacts={},
            run_kind="memory",
        )
        self.assertFalse(summary_is_success(missing_memory_summary))
        self.assertEqual(missing_memory_summary["error"], "memory samples missing")
        self.assertIsNone(missing_memory_summary["memory"])
        failed_record: dict[str, Any] = copy.deepcopy(record)
        failed_record["result"]["failed_requests"] = 1
        failed_record["result"]["completed_requests"] = 0
        failed_record["result"]["request_errors"] = [{"request_id": "r0", "error": "OOM"}]
        failed = record_to_summary(
            self.campaign,
            machine="a3",
            profile=profile,
            git_sha="2" * 40,
            record=failed_record,
            memory=None,
            artifacts={},
        )
        self.assertFalse(summary_is_success(failed))
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error"], "OOM")
        older = dict(record, timestamp="20261216-000000")
        newer = dict(record, timestamp="20261216-000002")
        other = dict(record, timestamp="20261216-000009", benchmark_params=dict(param, name="other"))
        latest = select_latest_record([newer, older, other], workload["name"])
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest["timestamp"], "20261216-000002")

    def test_summarize_run_missing_record_and_kind_filter(self) -> None:
        workload = self.campaign["workloads"][0]
        memory_workload = next(w for w in self.campaign["workloads"] if w["name"] == self.campaign["memory_table"][0])
        latency_config = build_config(self.campaign, "tp1", "a3", only=[workload["name"]])
        memory_config = build_memory_config(self.campaign, "tp1", "a3", memory_workload["name"])
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cfg_path = tmpdir / "config.json"
            cfg_path.write_text(dumps_config(latency_config), encoding="utf-8")
            raw_dir = tmpdir / "raw"
            raw_dir.mkdir()
            # A record with another test_name (e.g. a memory run of the same workload) must be ignored.
            wrong_record = {
                "timestamp": "20261216-000000",
                "test_name": memory_config[0]["test_name"],
                "benchmark_params": memory_config[0]["benchmark_params"][0],
                "result": {"completed_requests": 2, "failed_requests": 0, "latency_median": 1.0},
            }
            (raw_dir / "diffusion_result_other.json").write_text(json.dumps([wrong_record]), encoding="utf-8")
            log_file = tmpdir / "run.log"
            log_file.write_text("TimeoutError: benchmark timed out\n", encoding="utf-8")
            summaries_dir = tmpdir / "summaries"
            failures_file = tmpdir / "failures.json"
            result = summarize_run(
                campaign=self.campaign,
                machine="a3",
                profile="tp1",
                raw_dir=raw_dir,
                config_path=cfg_path,
                summaries_dir=summaries_dir,
                devices=["0"],
                git_sha="3" * 40,
                run_timestamp="20261216-000001",
                exit_code=1,
                log_file=str(log_file),
                failures_file=failures_file,
                run_kind="latency",
            )
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["run_kind"], "latency")
            self.assertEqual(result[0]["status"], "failed")
            self.assertEqual(result[0]["error"], "timeout")
            self.assertTrue((summaries_dir / "latency" / "tp1" / f"{workload['name']}.json").is_file())
            payload = json.loads(failures_file.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["failures"]), 1)
            self.assertEqual(payload["failures"][0]["run_kind"], "latency")
            self.assertEqual(
                len(refresh_failures(summaries_dir, failures_file, campaign=self.campaign, machine="a3")), 1
            )

    def test_summarize_run_ignores_old_raw_and_memory_needs_during_samples(self) -> None:
        workload = self.campaign["workloads"][0]
        memory_workload = next(w for w in self.campaign["workloads"] if w["name"] == self.campaign["memory_table"][0])
        latency_config = build_config(self.campaign, "tp1", "a3", only=[workload["name"]])
        memory_config = build_memory_config(self.campaign, "tp1", "a3", memory_workload["name"])
        old_record = {
            "timestamp": "20261215-000000",
            "test_name": latency_config[0]["test_name"],
            "benchmark_params": dict(latency_config[0]["benchmark_params"][0], name=workload["name"]),
            "result": {
                "completed_requests": workload["num_prompts"],
                "failed_requests": 0,
                "latency_median": 1.0,
            },
        }
        memory_record = {
            "timestamp": "20261216-000001",
            "test_name": memory_config[0]["test_name"],
            "benchmark_params": memory_config[0]["benchmark_params"][0],
            "result": {
                "completed_requests": int(memory_config[0]["benchmark_params"][0]["num-prompts"]),
                "failed_requests": 0,
                "latency_median": 2.0,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            old_raw = tmpdir / "raw" / "old-run"
            old_raw.mkdir(parents=True)
            (old_raw / "diffusion_result_old.json").write_text(json.dumps([old_record]), encoding="utf-8")
            new_raw = tmpdir / "raw" / "new-run"
            new_raw.mkdir(parents=True)
            latency_cfg = tmpdir / "latency.json"
            latency_cfg.write_text(dumps_config(latency_config), encoding="utf-8")
            log_file = tmpdir / "run.log"
            log_file.write_text("TimeoutError: benchmark timed out\n", encoding="utf-8")
            summaries_dir = tmpdir / "summaries"
            failures_file = tmpdir / "failures.json"
            result = summarize_run(
                campaign=self.campaign,
                machine="a3",
                profile="tp1",
                raw_dir=new_raw,
                config_path=latency_cfg,
                summaries_dir=summaries_dir,
                devices=["0"],
                git_sha="3" * 40,
                run_timestamp="20261216-000001",
                exit_code=1,
                log_file=str(log_file),
                failures_file=failures_file,
                run_kind="latency",
                run_id="new-latency-run",
            )
            self.assertEqual(result[0]["status"], "failed")
            self.assertEqual(result[0]["error"], "timeout")
            self.assertEqual(result[0]["run_id"], "new-latency-run")
            self.assertFalse(result[0]["artifacts"]["raw_file"])
            self.assertNotEqual(result[0]["median_s"], 1.0)

            # Memory run has a fresh success raw record but no during-run samples:
            # before/after single snapshots must not be used to fabricate a peak.
            memory_raw = tmpdir / "raw" / "new-memory-run"
            memory_raw.mkdir(parents=True)
            (memory_raw / "diffusion_result_memory.json").write_text(json.dumps([memory_record]), encoding="utf-8")
            memory_cfg = tmpdir / "memory.json"
            memory_cfg.write_text(dumps_config(memory_config), encoding="utf-8")
            samples = tmpdir / "npu_samples.txt"
            samples.write_text("no rows here\n", encoding="utf-8")
            before = tmpdir / "npu_before.txt"
            after = tmpdir / "npu_after.txt"
            before.write_text(_npu_line(0, 40960) + "\n", encoding="utf-8")
            after.write_text(_npu_line(0, 40960) + "\n", encoding="utf-8")
            memory_result = summarize_run(
                campaign=self.campaign,
                machine="a3",
                profile="tp1",
                raw_dir=memory_raw,
                config_path=memory_cfg,
                summaries_dir=summaries_dir,
                devices=["0"],
                git_sha="3" * 40,
                run_timestamp="20261216-000002",
                exit_code=0,
                npu_samples=str(samples),
                npu_before=str(before),
                npu_after=str(after),
                run_kind="memory",
                run_id="new-memory-run",
            )
            self.assertEqual(memory_result[0]["status"], "failed")
            self.assertEqual(memory_result[0]["error"], "memory samples missing")
            self.assertIsNone(memory_result[0]["memory"])
            self.assertFalse(summary_is_success(memory_result[0]))

    def test_refresh_failures_filters_to_current_campaign(self) -> None:
        workload = self.campaign["workloads"][0]
        with tempfile.TemporaryDirectory() as tmp:
            summaries_dir = Path(tmp) / "summaries"
            stale = _failed_summary(
                self.campaign,
                "tp1",
                dict(workload, name="removed_workload"),
                run_kind="latency",
                reason="old failure",
            )
            current = _failed_summary(self.campaign, "tp1", workload, run_kind="latency", reason="current failure")
            stale_path = summaries_dir / "latency" / "tp1" / "removed_workload.json"
            stale_path.parent.mkdir(parents=True)
            stale_path.write_text(json.dumps(stale), encoding="utf-8")
            current_path = summaries_dir / "latency" / "tp1" / f"{workload['name']}.json"
            current_path.write_text(json.dumps(current), encoding="utf-8")
            changed = copy.deepcopy(self.campaign)
            changed["generation"]["steps"] += 1
            stale_digest = _failed_summary(changed, "tp2", workload, run_kind="latency", reason="old digest")
            stale_digest_path = summaries_dir / "latency" / "tp2" / f"{workload['name']}.json"
            stale_digest_path.parent.mkdir(parents=True)
            stale_digest_path.write_text(json.dumps(stale_digest), encoding="utf-8")
            missing_digest = json.loads(json.dumps(current))
            missing_digest["profile"] = "sp2"
            missing_digest.pop("campaign_digest", None)
            missing_digest_path = summaries_dir / "latency" / "sp2" / f"{workload['name']}.json"
            missing_digest_path.parent.mkdir(parents=True)
            missing_digest_path.write_text(json.dumps(missing_digest), encoding="utf-8")
            failures_file = Path(tmp) / "failures.json"
            filtered = refresh_failures(summaries_dir, failures_file, campaign=self.campaign, machine="a3")
            self.assertEqual(
                [(item["profile"], item["workload"]) for item in filtered],
                [("tp1", workload["name"])],
            )
            unfiltered = refresh_failures(summaries_dir, failures_file, machine="a3")
            self.assertEqual(len(unfiltered), 4)


class RecipeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")
        self.required = block_ids_for(self.campaign)
        self.template_text = _recipe_template(self.campaign["task"])

    def _write_recipe(self, tmpdir: Path, name: str = "recipe.md") -> Path:
        path = tmpdir / name
        path.write_text(self.template_text, encoding="utf-8", newline="\n")
        return path

    def _assert_no_html(self, text: str) -> None:
        for tag in ("<table", "</table>", "<tr", "</tr>", "<td", "</td>", "<p>", "</p>"):
            self.assertNotIn(tag, text)

    def test_rendered_tables_missing_and_failed_cells(self) -> None:
        workloads = self.campaign["workloads"]
        missing_latency = ("tp2", str(workloads[0]["name"]))
        failed_latency = ("sp2", str(workloads[1]["name"]))
        missing_memory = ("tp2", str(self.campaign["memory_table"][0]))
        failed_memory = ("sp2", str(self.campaign["memory_table"][1]))
        with tempfile.TemporaryDirectory() as tmp:
            results_root = _make_results_root(
                Path(tmp),
                self.campaign,
                missing_latency=missing_latency,
                failed_latency=failed_latency,
                missing_memory=missing_memory,
                failed_memory=failed_memory,
                fail_reason="incomplete: 0/10 requests completed (OOM)",
            )
            env = load_environment(results_root, "a3")
            latency_summaries = load_summaries(results_root, "a3", "latency", campaign=self.campaign)
            memory_summaries = load_summaries(results_root, "a3", "memory", campaign=self.campaign)
            replacements = build_replacements(self.campaign, env, latency_summaries, memory_summaries)
            self.assertEqual(set(replacements), set(self.required))
            self.assertEqual(
                set(self.required),
                {"software-env", f"{self.campaign['task']}-latency", "peak-hbm"},
            )
            self.assertNotIn("measured-env", replacements)
            for text in replacements.values():
                self._assert_no_html(text)

            software = replacements["software-env"]
            self.assertTrue(software.startswith("| Item | Value |\n"))
            expected_rows = {
                "Hardware": "Atlas 800I A3",
                "Image": "quay.io/ascend/vllm-omni:v0.34.0-a3 (sha256:" + "a" * 64 + ")",
                "OS": "Linux test",
                "Python": "3.11.9",
                "vLLM / vLLM-Ascend": "vLLM 0.10.0; vLLM-Ascend 0.34.0",
                "vLLM-Omni": "0.34.0; tag v0.34.0; commit " + "0" * 40,
                "Runtime": "CANN 9.3.0; torch_npu 2.10.0.post7; PyTorch 2.10.0+cpu; triton_ascend 3.2.0",
                "Driver": "25.5.0",
                "Environment": "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True; VLLM_WORKER_MULTIPROC_METHOD=spawn",
                "Measured at": "2026-12-16T00:00:00Z",
            }
            for key, value in expected_rows.items():
                self.assertIn(f"| {key} | {value} |", software)

            latency = replacements[f"{self.campaign['task']}-latency"]
            profiles = list(self.campaign["profiles"].keys())
            expected_header = (
                "| "
                + " | ".join(["Model", "Workload", "Steps", *[profile.upper() for profile in profiles], "SP4 vs TP1"])
                + " |"
            )
            self.assertEqual(latency.splitlines()[0], expected_header)
            self.assertIn("---:", latency.splitlines()[1])
            self.assertIn(" s |", latency)
            self.assertIn("| \u2014 |", latency)
            self.assertIn("Missing cells:", latency)
            self.assertIn("OOM", latency)
            self.assertIn("not measured", latency)
            self.assertEqual(len([line for line in latency.splitlines() if line.startswith("| ")]), len(workloads) + 2)
            self.assertIn(f"| {workloads[0]['label']} |", latency)
            tp1_median = latency_summaries[("tp1", workloads[0]["name"])]["median_s"]
            sp4_median = latency_summaries[("sp4", workloads[0]["name"])]["median_s"]
            self.assertIn(f"| {tp1_median / sp4_median:.2f}x |", latency)

            peak = replacements["peak-hbm"]
            self.assertEqual(
                peak.splitlines()[0],
                "| Model | Task | Parallelism | Resolution | NPU dies | Peak HBM/die |",
            )
            self.assertIn(" GB |", peak)
            self.assertIn("Missing cells:", peak)
            self.assertIn("memory not measured", peak)
            peak_rows = len(self.campaign["memory_table"]) * len(self.campaign["profiles"])
            self.assertEqual(len([line for line in peak.splitlines() if line.startswith("| ")]), peak_rows + 2)
            workload_map = {str(w["name"]): w for w in workloads}
            memory0 = workload_map[str(self.campaign["memory_table"][0])]
            memory1 = workload_map[str(self.campaign["memory_table"][1])]
            self.assertIn(f"| {memory0['label']} |", peak)
            self.assertIn(f"| {memory1['label']} |", peak)

            latency_note = next(line for line in latency.splitlines() if line.startswith("Missing cells:"))
            peak_note = next(line for line in peak.splitlines() if line.startswith("Missing cells:"))
            first_latency = workloads[0]
            second_latency = workloads[1]
            if self.campaign["task"] == "edit":
                self.assertEqual(
                    latency_note,
                    "Missing cells: "
                    f"TP2 \u00d7 {first_latency['width']}x{first_latency['height']} "
                    f"({first_latency['condition_images']} img) \u2014 not measured; "
                    f"SP2 \u00d7 {second_latency['width']}x{second_latency['height']} "
                    f"({second_latency['condition_images']} img) \u2014 OOM.",
                )
                self.assertEqual(
                    peak_note,
                    "Missing cells: "
                    f"TP2 \u00d7 {memory0['width']}x{memory0['height']} "
                    f"({memory0['condition_images']} img) \u2014 memory not measured; "
                    f"SP2 \u00d7 {memory1['width']}x{memory1['height']} "
                    f"({memory1['condition_images']} img) \u2014 OOM.",
                )
            else:
                self.assertEqual(
                    latency_note,
                    "Missing cells: "
                    f"TP2 \u00d7 {first_latency['width']}x{first_latency['height']} \u2014 not measured; "
                    f"SP2 \u00d7 {second_latency['width']}x{second_latency['height']} \u2014 OOM.",
                )
                self.assertEqual(
                    peak_note,
                    "Missing cells: "
                    f"TP2 \u00d7 {memory0['width']}x{memory0['height']} \u2014 memory not measured; "
                    f"SP2 \u00d7 {memory1['width']}x{memory1['height']} \u2014 OOM.",
                )
            self.assertNotIn("cannot run on a single card", latency)
            self.assertNotIn("cannot run on a single card", peak)
            self.assertNotIn("incomplete:", latency)
            self.assertNotIn("incomplete:", peak)

    def test_missing_cell_notes_grouping_and_task_specifics(self) -> None:
        def make_campaign(task: str, counts: tuple[int, ...]) -> dict[str, Any]:
            campaign = copy.deepcopy(self.campaign)
            campaign["task"] = task
            base = copy.deepcopy(campaign["workloads"][0])
            workloads: list[dict[str, Any]] = []
            for count in counts:
                workload = copy.deepcopy(base)
                name = f"{task}_2048x2048_{count}img" if task == "edit" else f"{task}_2048x2048"
                workload.update(
                    {
                        "name": name,
                        "width": 2048,
                        "height": 2048,
                        "condition_images": count if task == "edit" else 0,
                    }
                )
                workloads.append(workload)
            campaign["workloads"] = workloads
            campaign["memory_table"] = [workloads[-1]["name"]] if task == "edit" else [workloads[0]["name"]]
            return campaign

        edit_campaign = make_campaign("edit", (1, 2, 3))
        edit_latency_summaries: dict[tuple[str, str], dict[str, Any]] = {}
        for profile in edit_campaign["profiles"]:
            for workload in edit_campaign["workloads"]:
                if profile == "tp2":
                    summary = _success_summary(edit_campaign, profile, workload, median=1.0, peak_gb=1.0)
                else:
                    summary = _failed_summary(
                        edit_campaign,
                        profile,
                        workload,
                        run_kind="latency",
                        reason="incomplete: 0/10 requests completed (oom)",
                    )
                edit_latency_summaries[(profile, workload["name"])] = summary
        latency_notes = [
            line
            for line in render_latency_table(edit_campaign, edit_latency_summaries).splitlines()
            if line.startswith("Missing cells:")
        ]
        self.assertEqual(
            latency_notes,
            ["Missing cells: TP1/SP2/SP4 \u00d7 2048x2048 (1-3 img) \u2014 OOM."],
        )

        edit_memory_summaries: dict[tuple[str, str], dict[str, Any]] = {}
        memory_workload = edit_campaign["workloads"][-1]
        for profile in edit_campaign["profiles"]:
            if profile == "tp2":
                summary = _success_summary(
                    edit_campaign, profile, memory_workload, median=1.0, peak_gb=1.0, run_kind="memory"
                )
            else:
                summary = _failed_summary(
                    edit_campaign,
                    profile,
                    memory_workload,
                    run_kind="memory",
                    reason="incomplete: 0/2 requests completed (OOM)",
                )
            edit_memory_summaries[(profile, memory_workload["name"])] = summary
        peak_notes = [
            line
            for line in render_peak_hbm_table(edit_campaign, edit_memory_summaries).splitlines()
            if line.startswith("Missing cells:")
        ]
        self.assertEqual(
            peak_notes,
            ["Missing cells: TP1/SP2/SP4 \u00d7 2048x2048 (3 img) \u2014 OOM."],
        )

        non_oom_campaign = make_campaign("edit", (1,))
        non_oom_summaries: dict[tuple[str, str], dict[str, Any]] = {}
        non_oom_workload = non_oom_campaign["workloads"][0]
        for profile in non_oom_campaign["profiles"]:
            if profile == "tp1":
                summary = _failed_summary(
                    non_oom_campaign,
                    profile,
                    non_oom_workload,
                    run_kind="latency",
                    reason="RuntimeError: shape mismatch",
                )
            else:
                summary = _success_summary(non_oom_campaign, profile, non_oom_workload, median=1.0, peak_gb=1.0)
            non_oom_summaries[(profile, non_oom_workload["name"])] = summary
        non_oom_notes = [
            line
            for line in render_latency_table(non_oom_campaign, non_oom_summaries).splitlines()
            if line.startswith("Missing cells:")
        ]
        self.assertEqual(
            non_oom_notes,
            ["Missing cells: TP1 \u00d7 2048x2048 (1 img) \u2014 RuntimeError: shape mismatch."],
        )

        t2i_campaign = make_campaign("t2i", (0,))
        t2i_summaries: dict[tuple[str, str], dict[str, Any]] = {}
        t2i_workload = t2i_campaign["workloads"][0]
        for profile in t2i_campaign["profiles"]:
            if profile == "tp2":
                summary = _success_summary(t2i_campaign, profile, t2i_workload, median=1.0, peak_gb=1.0)
            else:
                summary = _failed_summary(
                    t2i_campaign,
                    profile,
                    t2i_workload,
                    run_kind="latency",
                    reason="incomplete: 0/10 requests completed (OOM)",
                )
            t2i_summaries[(profile, t2i_workload["name"])] = summary
        t2i_notes = [
            line
            for line in render_latency_table(t2i_campaign, t2i_summaries).splitlines()
            if line.startswith("Missing cells:")
        ]
        self.assertEqual(t2i_notes, ["Missing cells: TP1/SP2/SP4 \u00d7 2048x2048 \u2014 OOM."])
        self.assertNotIn("single card", t2i_notes[0])
        self.assertNotIn("img", t2i_notes[0])

        untiled_campaign = make_campaign("edit", (1,))
        untiled_campaign["profiles"]["tp1"]["serve_args"]["vae-use-tiling"] = False
        untiled_summaries: dict[tuple[str, str], dict[str, Any]] = {}
        untiled_workload = untiled_campaign["workloads"][0]
        for profile in untiled_campaign["profiles"]:
            if profile == "tp1":
                summary = _failed_summary(
                    untiled_campaign,
                    profile,
                    untiled_workload,
                    run_kind="latency",
                    reason="incomplete: 0/10 requests completed (OOM)",
                )
            else:
                summary = _success_summary(untiled_campaign, profile, untiled_workload, median=1.0, peak_gb=1.0)
            untiled_summaries[(profile, untiled_workload["name"])] = summary
        untiled_notes = [
            line
            for line in render_latency_table(untiled_campaign, untiled_summaries).splitlines()
            if line.startswith("Missing cells:")
        ]
        self.assertEqual(
            untiled_notes,
            ["Missing cells: TP1 \u00d7 2048x2048 (1 img) \u2014 OOM (default untiled VAE)."],
        )

        untiled_sp_campaign = make_campaign("edit", (1,))
        untiled_sp_campaign["profiles"]["sp2"]["serve_args"]["vae-use-tiling"] = False
        untiled_sp_summaries: dict[tuple[str, str], dict[str, Any]] = {}
        untiled_sp_workload = untiled_sp_campaign["workloads"][0]
        for profile in untiled_sp_campaign["profiles"]:
            if profile == "sp2":
                summary = _failed_summary(
                    untiled_sp_campaign,
                    profile,
                    untiled_sp_workload,
                    run_kind="latency",
                    reason="incomplete: 0/10 requests completed (OOM)",
                )
            else:
                summary = _success_summary(untiled_sp_campaign, profile, untiled_sp_workload, median=1.0, peak_gb=1.0)
            untiled_sp_summaries[(profile, untiled_sp_workload["name"])] = summary
        untiled_sp_notes = [
            line
            for line in render_latency_table(untiled_sp_campaign, untiled_sp_summaries).splitlines()
            if line.startswith("Missing cells:")
        ]
        self.assertEqual(
            untiled_sp_notes,
            [
                "Missing cells: SP2 \u00d7 2048x2048 (1 img) \u2014 OOM "
                "(SP does not shard weights; default untiled VAE)."
            ],
        )

    def test_software_env_not_collected(self) -> None:
        software = render_software_env({})
        self.assertIn("not collected", software)
        self.assertNotIn("<table>", software)
        self.assertIn("| Measured at | not collected |", software)
        timed = render_software_env({}, measured_at="20261217-132120")
        self.assertIn("| Measured at | 20261217-132120 UTC |", timed)
        timed_z = render_software_env({}, measured_at="2026-12-16T00:00:00Z")
        self.assertIn("| Measured at | 2026-12-16T00:00:00Z |", timed_z)
        without_triton = render_software_env({"triton_ascend": ""})
        self.assertNotIn("triton_ascend", without_triton)
        with_triton = render_software_env({"python": "3.11.9", "triton_ascend": "3.2.0"})
        self.assertIn("| Python | 3.11.9 |", with_triton)
        self.assertIn("triton_ascend 3.2.0", with_triton)

    def test_public_env_whitelist_and_measured_at(self) -> None:
        env_values = {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "HF_ENDPOINT": "https://hf-mirror.com",
            "HF_HOME": "/secret/hf-home",
            "HF_HUB_CACHE": "/secret/hf-cache",
            "HUGGINGFACE_HUB_CACHE": "/secret/hf-cache2",
            "REPO_DIR": "/secret/repo",
            "MACHINE": "secret-machine",
            "ASCEND_RT_VISIBLE_DEVICES": "4",
        }
        self.assertEqual(
            public_env_values(env_values),
            {
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            },
        )
        omitted = omitted_env_key_names(env_values)
        self.assertIn("HF_ENDPOINT", omitted)
        self.assertIn("REPO_DIR", omitted)
        self.assertIn("MACHINE", omitted)
        self.assertNotIn("/secret/repo", omitted)
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            results_root = _make_results_root(tmpdir, self.campaign)
            env = _sample_env()
            env["collected_at"] = "1999-01-01T00:00:00Z"
            env["env"] = env_values
            env["env_omitted_keys"] = omitted
            (results_root / "a3" / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
            recipe = self._write_recipe(tmpdir)
            rc = fill_recipe_file(
                recipe_path=recipe,
                campaign=self.campaign,
                results_root=results_root,
                machine="a3",
                check=False,
            )
            self.assertEqual(rc, 0)
            text = recipe.read_text(encoding="utf-8")
            for forbidden in ("hf-mirror", "HF_ENDPOINT", "HF_HOME", "REPO_DIR", "MACHINE", "/secret/", "1999-01-01"):
                self.assertNotIn(forbidden, text)
            self.assertIn("VLLM_WORKER_MULTIPROC_METHOD=spawn", text)
            self.assertIn("PYTORCH_NPU_ALLOC_CONF=expandable_segments:True", text)
            self.assertIn("2026-12-16T00:00:00Z", text)
            self.assertNotIn("1999-01-01T00:00:00Z", render_software_env({"collected_at": "1999-01-01T00:00:00Z"}))

    def test_digest_mismatch_not_used_by_fill_or_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            results_root = _make_results_root(tmpdir, self.campaign)
            changed = copy.deepcopy(self.campaign)
            changed["generation"]["steps"] += 1
            env = load_environment(results_root, "a3")
            latency_summaries = load_summaries(results_root, "a3", "latency", campaign=changed)
            memory_summaries = load_summaries(results_root, "a3", "memory", campaign=changed)
            self.assertEqual(latency_summaries, {})
            self.assertEqual(memory_summaries, {})
            recipe = self._write_recipe(tmpdir)
            rc = fill_recipe_file(
                recipe_path=recipe,
                campaign=changed,
                results_root=results_root,
                machine="a3",
                check=False,
            )
            self.assertEqual(rc, 0)
            text = recipe.read_text(encoding="utf-8")
            replacements = build_replacements(changed, env, latency_summaries, memory_summaries)
            latency = replacements[f"{changed['task']}-latency"]
            peak = replacements["peak-hbm"]
            self.assertNotIn(" s |", latency)
            self.assertNotIn(" GB |", peak)
            self.assertIn("| \u2014 |", latency)
            self.assertIn("| \u2014 |", peak)
            self.assertIn("not measured", latency)
            self.assertIn("memory not measured", peak)
            self.assertIn("Missing cells:", text)
            self.assertNotIn("<p>Missing cells:", text)
            with redirect_stdout(io.StringIO()):
                status, _blocks = check_recipe(self.template_text, changed, results_root, "a3")
            self.assertEqual(status["software-env"], "data available")
            self.assertEqual(status[f"{changed['task']}-latency"], "no data")
            self.assertEqual(status["peak-hbm"], "no data")

    def test_latency_table_uses_campaign_profiles(self) -> None:
        reduced = copy.deepcopy(self.campaign)
        reduced["profiles"] = {
            profile: reduced["profiles"][profile] for profile in ("sp4", "tp2", "tp1") if profile in reduced["profiles"]
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            results_root = _make_results_root(tmpdir, reduced)
            env = load_environment(results_root, "a3")
            latency_summaries = load_summaries(results_root, "a3", "latency", campaign=reduced)
            memory_summaries = load_summaries(results_root, "a3", "memory", campaign=reduced)
            replacements = build_replacements(reduced, env, latency_summaries, memory_summaries)
            latency = replacements[f"{reduced['task']}-latency"]
            peak = replacements["peak-hbm"]
            header = latency.splitlines()[0]
            expected_order = [profile.upper() for profile in reduced["profiles"]]
            positions = [header.index(f"| {profile} |") for profile in expected_order]
            self.assertEqual(positions, sorted(positions))
            self.assertIn("SP4 vs TP1", header)
            for profile in PROFILE_ORDER:
                if profile in reduced["profiles"]:
                    self.assertIn(f"| {profile.upper()} |", header)
                    self.assertIn(f"| {profile.upper()} |", peak)
                else:
                    self.assertNotIn(f"| {profile.upper()} |", header)
                    self.assertNotIn(f"{profile.upper()} \u00d7", latency)
                    self.assertNotIn(f"| {profile.upper()} |", peak)

        no_sp4 = copy.deepcopy(self.campaign)
        no_sp4["profiles"] = {
            profile: no_sp4["profiles"][profile] for profile in ("tp1", "tp2", "sp2") if profile in no_sp4["profiles"]
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            results_root = _make_results_root(tmpdir, no_sp4)
            replacements = build_replacements(
                no_sp4,
                load_environment(results_root, "a3"),
                load_summaries(results_root, "a3", "latency", campaign=no_sp4),
                load_summaries(results_root, "a3", "memory", campaign=no_sp4),
            )
            self.assertNotIn("SP4 vs TP1", replacements[f"{no_sp4['task']}-latency"].splitlines()[0])

    def test_fill_idempotent_preserves_outside_and_crlf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            results_root = _make_results_root(
                tmpdir,
                self.campaign,
                missing_latency=("tp1", self.campaign["workloads"][-1]["name"]),
                failed_latency=("sp4", self.campaign["workloads"][0]["name"]),
                missing_memory=("sp2", self.campaign["memory_table"][0]),
                failed_memory=("tp2", self.campaign["memory_table"][-1]),
                fail_reason="timeout",
            )
            recipe = self._write_recipe(tmpdir)
            original = recipe.read_text(encoding="utf-8")
            fill_recipe_file(
                recipe_path=recipe, campaign=self.campaign, results_root=results_root, machine="a3", check=False
            )
            first = recipe.read_bytes()
            first_text = first.decode("utf-8")
            self.assertTrue(first_text.startswith("# Title\n\nintro sentinel\n\n"))
            self.assertTrue(first_text.endswith("\nfooter sentinel\n"))
            for block_id in self.required:
                self.assertEqual(first_text.count(f"<!-- fill:begin {block_id} -->"), 1)
                self.assertEqual(first_text.count(f"<!-- fill:end {block_id} -->"), 1)
            self.assertIn("\n\nMissing cells:", first_text)
            self.assertIn("timeout", first_text)
            self.assertNotIn("<p>Missing cells:", first_text)
            fill_recipe_file(
                recipe_path=recipe, campaign=self.campaign, results_root=results_root, machine="a3", check=False
            )
            self.assertEqual(recipe.read_bytes(), first)
            crlf = original.replace("\n", "\r\n")
            crlf_text = replace_recipe_blocks(
                crlf,
                build_replacements(
                    self.campaign,
                    load_environment(results_root, "a3"),
                    load_summaries(results_root, "a3", "latency", campaign=self.campaign),
                    load_summaries(results_root, "a3", "memory", campaign=self.campaign),
                ),
                self.required,
            )
            self.assertNotIn("\n", crlf_text.replace("\r\n", ""))
            self.assertEqual(crlf_text.count("<!-- fill:begin"), len(self.required))

    def test_check_mode_empty_results_and_missing_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            recipe = self._write_recipe(tmpdir)
            original = recipe.read_bytes()
            empty_results = tmpdir / "results"
            empty_results.mkdir()
            out = io.StringIO()
            with redirect_stdout(out):
                rc = fill_recipe_file(
                    recipe_path=recipe, campaign=self.campaign, results_root=empty_results, machine="a3", check=True
                )
            self.assertEqual(rc, 0)
            output = out.getvalue()
            self.assertIn("markers: OK", output)
            for block_id in self.required:
                self.assertIn(f"{block_id}: no data", output)
            self.assertEqual(recipe.read_bytes(), original)
            broken = tmpdir / "broken.md"
            broken.write_text(
                recipe.read_text(encoding="utf-8").replace(f"<!-- fill:end {self.required[-1]} -->\n", ""),
                encoding="utf-8",
            )
            process = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "fill_recipe.py"),
                    "--recipe",
                    str(broken),
                    "--results-dir",
                    str(empty_results),
                    "--machine",
                    "a3",
                    "--check",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("ERROR:", process.stderr)
            with self.assertRaises(RecipeError):
                parse_recipe_blocks(broken.read_text(encoding="utf-8"), self.required)
            with self.assertRaises(RecipeError):
                parse_recipe_blocks(
                    recipe.read_text(encoding="utf-8") + f"\n<!-- fill:begin {self.required[0]} -->\n",
                    self.required,
                )
            results_root = _make_results_root(tmpdir, self.campaign)
            with redirect_stdout(io.StringIO()):
                status, blocks = check_recipe(recipe.read_text(encoding="utf-8"), self.campaign, results_root, "a3")
            self.assertEqual(set(blocks), set(self.required))
            self.assertTrue(all(value == "data available" for value in status.values()))
            self.assertEqual(set(extract_blocks(recipe.read_text(encoding="utf-8"), self.required)), set(self.required))


class EnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")

    def test_verify_inputs_rejects_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            (tmpdir / "assets").mkdir()
            (tmpdir / "prompts").mkdir()
            (tmpdir / "assets/ref1.png").write_bytes(b"abc")
            (tmpdir / "prompts/t2i.jsonl").write_text("{}\n", encoding="utf-8")
            good = hashlib.sha256(b"abc").hexdigest()
            bad = "0" * 64
            sums = tmpdir / "assets/SHA256SUMS.txt"
            sums.write_text(f"{good}  assets/ref1.png\n{bad}  prompts/t2i.jsonl\n", encoding="utf-8")
            fake = copy.deepcopy(self.campaign)
            fake["inputs_dir"] = "."
            fake["assets_dir"] = "assets"
            with self.assertRaises(InputVerificationError):
                verify_inputs(tmpdir, fake)
            sums.write_text(f"{good}  assets/ref1.png\n", encoding="utf-8")
            records = verify_inputs(tmpdir, fake)
            self.assertEqual(len(records), 1)
            self.assertTrue(records[0]["ok"])

    def test_resolve_snapshot_and_driver(self) -> None:
        revision = self.campaign["model"]["revision"]
        repo_dir = "models--" + self.campaign["model"]["hf_id"].replace("/", "--")
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            snapshot = cache / repo_dir / "snapshots" / revision
            snapshot.mkdir(parents=True)
            hf_campaign = copy.deepcopy(self.campaign)
            hf_campaign["model"]["local_path"] = ""
            found = resolve_model_snapshot(hf_campaign, {"HF_HUB_CACHE": str(cache)})
            self.assertEqual(found["source"], "hf_cache")
            self.assertTrue(found["found"])
            self.assertTrue(found["revision_verified"])
            self.assertEqual(Path(found["snapshot_dir"]), snapshot.resolve())
            missing = resolve_model_snapshot(hf_campaign, {"HF_HUB_CACHE": str(cache / "none")})
            self.assertEqual(missing["source"], "hf_cache")
            self.assertFalse(missing["found"])
            self.assertFalse(missing["revision_verified"])
            local_campaign = copy.deepcopy(self.campaign)
            local_campaign["model"]["local_path"] = str(snapshot)
            local_result = resolve_model_snapshot(local_campaign, {})
            self.assertEqual(local_result["source"], "local_path")
            self.assertTrue(local_result["found"])
            self.assertTrue(local_result["revision_verified"])
            missing_local_campaign = copy.deepcopy(local_campaign)
            missing_local_campaign["model"]["local_path"] = str(cache / "missing-local")
            missing_local = resolve_model_snapshot(missing_local_campaign, {})
            self.assertEqual(missing_local["source"], "local_path")
            self.assertFalse(missing_local["found"])
            self.assertFalse(missing_local["revision_verified"])
        self.assertEqual(parse_driver_version("Version=25.5.0\nInnerversion=x\n"), "25.5.0")
        self.assertIsNone(parse_driver_version(""))

    def test_resolve_vllm_omni_runtime_sources(self) -> None:
        self.assertEqual(
            parse_direct_url_commit('{"vcs_info": {"commit_id": "' + "b" * 40 + '"}}'),
            "b" * 40,
        )
        self.assertIsNone(parse_direct_url_commit("not-json"))
        self.assertEqual(
            parse_version_file_commit('__version__ = "0.34.0.dev3+gdeadbeef"\n'),
            "deadbeef",
        )
        self.assertIsNone(parse_version_file_commit("__version__ = '0.34.0'\n"))
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            module_dir = repo / "vllm_omni"
            module_dir.mkdir(parents=True)
            module_file = module_dir / "__init__.py"
            module_file.write_text("", encoding="utf-8")
            (repo / ".git").mkdir()
            calls: list[list[str]] = []

            def fake_git(cmd: list[str], **kwargs: Any) -> str | None:
                calls.append(list(cmd))
                if cmd[:2] == ["git", "-C"] and cmd[-2:] == ["rev-parse", "HEAD"]:
                    return "a" * 40
                if "describe" in cmd and "--exact-match" in cmd:
                    return "v0.34.0"
                return None

            with mock.patch.object(environment_lib, "_sh", side_effect=fake_git):
                resolved = resolve_vllm_omni_runtime(
                    {
                        "metadata_version": "0.34.0",
                        "module_version": "dev",
                        "module_file": str(module_file),
                        "direct_url_text": '{"vcs_info": {"commit_id": "' + "b" * 40 + '"}}',
                    }
                )
            self.assertEqual(resolved, {"version": "0.34.0", "commit": "a" * 40, "tag": "v0.34.0"})
            self.assertTrue(any("describe" in cmd and "--exact-match" in cmd for cmd in calls))
            self.assertFalse(any("--abbrev=0" in cmd for cmd in calls))

            with mock.patch.object(environment_lib, "_nearest_git_root", return_value=None):
                direct_url_only = resolve_vllm_omni_runtime(
                    {
                        "module_version": "0.34.0+npu",
                        "module_file": str(module_file),
                        "direct_url_text": '{"vcs_info": {"commit_id": "' + "c" * 40 + '"}}',
                    }
                )
            self.assertEqual(
                direct_url_only,
                {"version": "0.34.0+npu", "commit": "c" * 40, "tag": "untagged"},
            )

            with mock.patch.object(environment_lib, "_nearest_git_root", return_value=repo):
                calls.clear()

                def no_exact_tag(cmd: list[str], **kwargs: Any) -> str | None:
                    calls.append(list(cmd))
                    if cmd[:2] == ["git", "-C"] and cmd[-2:] == ["rev-parse", "HEAD"]:
                        return "d" * 40
                    if "describe" in cmd:
                        return None
                    return None

                with mock.patch.object(environment_lib, "_sh", side_effect=no_exact_tag):
                    untagged = resolve_vllm_omni_runtime(
                        {
                            "metadata_version": "0.34.0",
                            "module_file": str(module_file),
                        }
                    )
            self.assertEqual(untagged, {"version": "0.34.0", "commit": "d" * 40, "tag": "untagged"})
            self.assertFalse(any("--abbrev=0" in cmd for cmd in calls))

            version_file_only = resolve_vllm_omni_runtime(
                {
                    "module_version": "0.34.0.dev3",
                    "version_file_text": '__version__ = "0.34.0.dev3+gdeadbeef"\n',
                }
            )
            self.assertEqual(
                version_file_only,
                {"version": "0.34.0.dev3", "commit": "deadbeef", "tag": "untagged"},
            )
            self.assertEqual(
                resolve_vllm_omni_runtime({}),
                {"version": None, "commit": "not determined", "tag": "untagged"},
            )

    def test_collect_environment_public_env_and_runtime_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            campaign_dir = tmpdir / "tests" / "perf-campaigns" / self.campaign["slug"]
            campaign_dir.mkdir(parents=True)
            campaign_path = campaign_dir / "campaign.json"
            shutil.copyfile(CAMPAIGN_DIR / "campaign.json", campaign_path)
            repo_dir = tmpdir / "repo"
            repo_dir.mkdir()
            write_setup_state(campaign_dir / "results" / "a3" / "setup_env.json", True)
            environ = {
                "PYTHON_BIN": sys.executable,
                "HF_ENDPOINT": "https://hf-mirror.com",
                "HF_HOME": str(tmpdir / "hf-home"),
                "HF_HUB_CACHE": str(tmpdir / "hf-cache"),
                "HUGGINGFACE_HUB_CACHE": str(tmpdir / "hf-cache2"),
                "REPO_DIR": "/secret/repo",
                "MACHINE": "secret-machine",
                "ASCEND_RT_VISIBLE_DEVICES": "4",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            }

            probe_cwds: list[Any] = []

            def fake_git(cmd: list[str], **kwargs: Any) -> str | None:
                if cmd[:2] == ["git", "-C"] and cmd[-2:] == ["rev-parse", "HEAD"]:
                    return "e" * 40
                if cmd[:2] == ["git", "-C"] and cmd[-2:] == ["--abbrev-ref", "HEAD"]:
                    return "feature-branch"
                if len(cmd) >= 2 and cmd[1] == "-c":
                    probe_cwds.append(kwargs.get("cwd"))
                    return str(repo_dir / "vllm_omni" / "__init__.py")
                return None

            with (
                mock.patch.object(environment_lib, "verify_inputs", return_value=[]),
                mock.patch.object(
                    environment_lib,
                    "collect_versions",
                    return_value={
                        "python": "3.11.9",
                        "torch_npu": "2.10.0.post7",
                        "torch": "2.10.0+cpu",
                        "vllm": "0.34.0",
                        "vllm_ascend": "0.34.0",
                        "triton_ascend": "3.2.0",
                    },
                ),
                mock.patch.object(
                    environment_lib,
                    "collect_vllm_omni_runtime",
                    return_value={"version": "0.34.0", "commit": "1" * 40, "tag": "v0.34.0"},
                ),
                mock.patch.object(
                    environment_lib,
                    "_collect_image",
                    return_value={
                        "tag": "quay.io/ascend/vllm-omni:v0.34.0-a3",
                        "digest": "sha256:" + "a" * 64,
                        "repo_digests": [],
                        "repo_tags": [],
                        "id": None,
                    },
                ),
                mock.patch.object(environment_lib, "_os_label", return_value="Linux test"),
                mock.patch.object(environment_lib, "_read_text", return_value=None),
                mock.patch.object(environment_lib, "_sh", side_effect=fake_git),
            ):
                environment = environment_lib.collect_environment(
                    campaign_path=campaign_path,
                    repo_dir=repo_dir,
                    machine="a3",
                    environ=environ,
                )
            self.assertEqual(
                environment["env"],
                {
                    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
                },
            )
            self.assertIn("HF_ENDPOINT", environment["env_omitted_keys"])
            self.assertIn("REPO_DIR", environment["env_omitted_keys"])
            self.assertIn("MACHINE", environment["env_omitted_keys"])
            self.assertEqual(environment["vllm_omni_version"], "0.34.0")
            self.assertEqual(environment["vllm_omni_commit"], "1" * 40)
            self.assertEqual(environment["vllm_omni_tag"], "v0.34.0")
            self.assertEqual(environment["python"], "3.11.9")
            self.assertEqual(environment["triton_ascend"], "3.2.0")
            self.assertEqual(environment["campaign_checkout_commit"], "e" * 40)
            self.assertIs(environment["installed_by_setup"], True)
            self.assertEqual(
                environment["runner_vllm_omni"],
                {
                    "file": str(repo_dir / "vllm_omni" / "__init__.py"),
                    "checkout_commit": "e" * 40,
                },
            )
            self.assertTrue(probe_cwds)
            self.assertEqual(Path(str(probe_cwds[-1])), repo_dir.resolve())
            raw = (campaign_dir / "results" / "a3" / "environment.json").read_text(encoding="utf-8")
            for forbidden in ("hf-mirror", "/secret/repo", "secret-machine"):
                self.assertNotIn(forbidden, raw)

    def test_setup_env_decision_and_state(self) -> None:
        skip_probe = {
            "importable": True,
            "version": "0.34.0",
            "file": "/opt/vllm-omni/vllm_omni/__init__.py",
            "error": None,
        }
        skip_decision = decide_setup_action(skip_probe)
        self.assertEqual(skip_decision["action"], "skip")
        self.assertFalse(skip_decision["install"])
        self.assertEqual(skip_decision["exit_code"], EXIT_SKIP)
        self.assertEqual(skip_decision["version"], "0.34.0")
        self.assertEqual(skip_decision["file"], "/opt/vllm-omni/vllm_omni/__init__.py")
        self.assertEqual(skip_decision["version_status"], "exact")
        self.assertIsNone(skip_decision["warning"])
        self.assertEqual(decide_setup_action(dict(skip_probe, version="v0.34.0"))["action"], "skip")

        # Shared version selection: metadata wins over module __version__.
        self.assertEqual(select_runtime_version({"metadata_version": "0.34.0", "module_version": "dev"}), "0.34.0")
        self.assertEqual(
            select_runtime_version({"metadata_version": None, "module_version": "0.34.0+npu"}), "0.34.0+npu"
        )
        self.assertIsNone(select_runtime_version({}))
        self.assertEqual(runtime_version_status("0.34.0"), "exact")
        self.assertEqual(runtime_version_status("v0.34.0"), "exact")
        self.assertEqual(runtime_version_status("0.34.0+npu"), "variant")
        self.assertEqual(runtime_version_status("v0.34.0.post2"), "variant")
        self.assertEqual(runtime_version_status("0.34.0.post2+npu"), "variant")
        self.assertEqual(runtime_version_status("0.34.1.dev3"), "rejected")
        self.assertEqual(runtime_version_status("dev"), "rejected")
        self.assertEqual(runtime_version_status(None), "rejected")
        self.assertIsNone(runtime_version_warning("0.34.0"))
        variant_warning = runtime_version_warning("0.34.0+npu")
        self.assertIsNotNone(variant_warning)
        assert variant_warning is not None
        self.assertIn("WARNING", variant_warning)
        self.assertIn("0.34.0+npu", variant_warning)

        variant_probe = dict(skip_probe, version="0.34.0+npu")
        variant_decision = decide_setup_action(variant_probe)
        self.assertEqual(variant_decision["action"], "skip")
        self.assertEqual(variant_decision["version_status"], "variant")
        self.assertIn("WARNING", str(variant_decision["warning"]))

        install_probe = {
            "importable": False,
            "version": None,
            "file": None,
            "error": "ModuleNotFoundError: No module named 'vllm_omni'",
        }
        install_decision = decide_setup_action(install_probe)
        self.assertEqual(install_decision["action"], "install")
        self.assertTrue(install_decision["install"])
        self.assertEqual(install_decision["exit_code"], EXIT_INSTALL)

        mismatch = decide_setup_action(dict(skip_probe, version="dev"))
        self.assertEqual(mismatch["action"], "error")
        self.assertFalse(mismatch["install"])
        self.assertEqual(mismatch["exit_code"], EXIT_ERROR)
        probe_failed = decide_setup_action({"importable": False, "probe_failed": True, "error": "failed"})
        self.assertEqual(probe_failed["action"], "error")
        self.assertFalse(probe_failed["install"])
        self.assertEqual(probe_failed["exit_code"], EXIT_ERROR)

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            state_file = tmpdir / "results" / "a3" / "setup_env.json"
            self.assertFalse(read_setup_state(state_file))
            self.assertEqual(
                setup_env_lib.main(["state", "--state-file", str(state_file), "--installed", "true"]),
                0,
            )
            self.assertTrue(read_setup_state(state_file))
            write_setup_state(state_file, False)
            self.assertFalse(read_setup_state(state_file))

            # Skip path: no install triggered, state reset to false, raw version recorded.
            with mock.patch.object(setup_env_lib, "probe_runtime_vllm_omni", return_value=skip_probe):
                with redirect_stdout(io.StringIO()) as out:
                    rc = setup_env_lib.main(["check", "--probe-cwd", str(tmpdir), "--state-file", str(state_file)])
            self.assertEqual(rc, EXIT_SKIP)
            self.assertFalse(read_setup_state(state_file))
            self.assertNotIn("WARNING", out.getvalue())
            self.assertIn("vllm_omni.__version__: 0.34.0", out.getvalue())
            self.assertIn("vllm_omni.__file__: /opt/vllm-omni/vllm_omni/__init__.py", out.getvalue())
            state = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(state["runtime_version"], "0.34.0")
            self.assertEqual(state["version_status"], "exact")

            # Accepted variant skips install, records the raw version and warns.
            with mock.patch.object(setup_env_lib, "probe_runtime_vllm_omni", return_value=variant_probe):
                with redirect_stdout(io.StringIO()) as out:
                    rc = setup_env_lib.main(["check", "--probe-cwd", str(tmpdir), "--state-file", str(state_file)])
            self.assertEqual(rc, EXIT_SKIP)
            self.assertFalse(read_setup_state(state_file))
            self.assertIn("WARNING", out.getvalue())
            self.assertIn("vllm_omni.__version__: 0.34.0+npu", out.getvalue())
            state = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(state["runtime_version"], "0.34.0+npu")
            self.assertEqual(state["version_status"], "variant")

            # Only a non-importable runtime package requests the editable install.
            with mock.patch.object(setup_env_lib, "probe_runtime_vllm_omni", return_value=install_probe):
                with redirect_stdout(io.StringIO()) as out:
                    rc = setup_env_lib.main(["check", "--probe-cwd", str(tmpdir), "--state-file", str(state_file)])
            self.assertEqual(rc, EXIT_INSTALL)
            self.assertFalse(read_setup_state(state_file))
            self.assertIn("setup action: install", out.getvalue())

            with mock.patch.object(
                setup_env_lib, "probe_runtime_vllm_omni", return_value=dict(skip_probe, version="dev")
            ):
                with redirect_stdout(io.StringIO()):
                    rc = setup_env_lib.main(["check", "--probe-cwd", str(tmpdir)])
            self.assertEqual(rc, EXIT_ERROR)

            # `probe` exits nonzero for unimportable or rejected versions, zero for accepted variants.
            with mock.patch.object(setup_env_lib, "probe_runtime_vllm_omni", return_value=install_probe):
                with redirect_stdout(io.StringIO()):
                    self.assertNotEqual(setup_env_lib.main(["probe", "--probe-cwd", str(tmpdir)]), 0)
            with mock.patch.object(
                setup_env_lib, "probe_runtime_vllm_omni", return_value=dict(skip_probe, version="dev")
            ):
                with redirect_stdout(io.StringIO()):
                    self.assertNotEqual(setup_env_lib.main(["probe", "--probe-cwd", str(tmpdir)]), 0)
            with mock.patch.object(setup_env_lib, "probe_runtime_vllm_omni", return_value=variant_probe):
                with redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(setup_env_lib.main(["probe", "--probe-cwd", str(tmpdir)]), 0)
            self.assertIn("WARNING", out.getvalue())

            # Post-install probe failure exits nonzero and never leaves installed_by_setup=true.
            write_setup_state(state_file, True, runtime_version="0.34.0", version_status="exact")
            with (
                mock.patch.object(setup_env_lib, "probe_runtime_vllm_omni", return_value=install_probe),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = setup_env_lib.main(["post-install", "--probe-cwd", str(tmpdir), "--state-file", str(state_file)])
            self.assertNotEqual(rc, 0)
            self.assertFalse(read_setup_state(state_file))
            state = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(state["version_status"], "unimportable")

            write_setup_state(state_file, True, runtime_version="0.34.0", version_status="exact")
            with (
                mock.patch.object(
                    setup_env_lib, "probe_runtime_vllm_omni", return_value=dict(skip_probe, version="dev")
                ),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = setup_env_lib.main(["post-install", "--probe-cwd", str(tmpdir), "--state-file", str(state_file)])
            self.assertNotEqual(rc, 0)
            self.assertFalse(read_setup_state(state_file))

            with (
                mock.patch.object(setup_env_lib, "probe_runtime_vllm_omni", return_value=variant_probe),
                redirect_stdout(io.StringIO()) as out,
            ):
                rc = setup_env_lib.main(["post-install", "--probe-cwd", str(tmpdir), "--state-file", str(state_file)])
            self.assertEqual(rc, 0)
            self.assertIn("WARNING", out.getvalue())
            self.assertTrue(read_setup_state(state_file))
            state = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(state["runtime_version"], "0.34.0+npu")
            self.assertEqual(state["version_status"], "variant")

    def test_environment_warns_on_runtime_version_variant(self) -> None:
        fake_env = {
            "vllm_omni_version": "0.34.0+npu",
            "model_snapshot": {
                "revision": "deadbeef",
                "revision_verified": True,
                "cache_root": "/tmp/cache",
                "local_path": None,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            campaign_path = Path(tmp) / "campaign.json"
            shutil.copyfile(CAMPAIGN_DIR / "campaign.json", campaign_path)
            with mock.patch.object(environment_lib, "collect_environment", return_value=fake_env):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    self.assertEqual(
                        environment_lib.main(["--campaign", str(campaign_path), "--repo-dir", tmp, "--machine", "a3"]),
                        0,
                    )
        self.assertIn("WARNING", err.getvalue())
        self.assertIn("0.34.0+npu", err.getvalue())

    def test_main_output_path_uses_campaign_results_dir(self) -> None:
        fake_env = {
            "vllm_omni_version": "0.34.0",
            "model_snapshot": {
                "revision": "deadbeef",
                "revision_verified": True,
                "cache_root": "/tmp/cache",
                "local_path": None,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            campaign_path = tmpdir / "campaign.json"
            campaign = copy.deepcopy(self.campaign)
            campaign["results_dir"] = "custom-results"
            campaign_path.write_text(json.dumps(campaign), encoding="utf-8")
            out = io.StringIO()
            with mock.patch.object(environment_lib, "collect_environment", return_value=fake_env):
                with redirect_stdout(out), redirect_stderr(io.StringIO()):
                    rc = environment_lib.main(
                        ["--campaign", str(campaign_path), "--repo-dir", str(tmpdir), "--machine", "a3"]
                    )
        self.assertEqual(rc, 0)
        self.assertIn("custom-results", out.getvalue())
        self.assertIn("environment.json", out.getvalue())

    def test_runner_patch_offline_revision_both_branches(self) -> None:
        runner = REPO_ROOT / "tests/dfx/perf/scripts/run_diffusion_benchmark.py"
        source = runner.read_text(encoding="utf-8")
        calls = re.findall(r"snapshot_download\((.*?)\)", source, flags=re.DOTALL)
        self.assertGreaterEqual(len(calls), 2)
        for call in calls:
            self.assertIn("revision=revision", call)

    def test_collect_cann_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            root = tmpdir / "Ascend"
            root.mkdir()
            empty = tmpdir / "empty"
            empty.mkdir()
            cfg = tmpdir / "version.cfg"

            (root / "cann-9.3.0").mkdir()
            self.assertEqual(collect_cann_version([root], cfg), "CANN 9.3.0")
            (root / "cann-9.10.0").mkdir()
            self.assertEqual(collect_cann_version([root], cfg), "CANN 9.10.0")

            cfg.write_text("runtime_running_version=[7.6.0.1.220:8.0.RC3.20]\n", encoding="utf-8")
            self.assertEqual(collect_cann_version([empty], cfg), "CANN 8.0.RC3.20")
            cfg.write_text(
                "runtime_installed_version=[7.6.0.1.220:8.0.RC3.30]\n"
                "runtime_running_version=[7.6.0.1.220:8.0.RC3.20]\n",
                encoding="utf-8",
            )
            self.assertEqual(collect_cann_version([empty], cfg), "CANN 8.0.RC3.20")
            cfg.write_text("runtime_installed_version=[7.6.0.1.220:8.0.RC3.30]\n", encoding="utf-8")
            self.assertEqual(collect_cann_version([empty], cfg), "CANN 8.0.RC3.30")
            cfg.write_text("# version: 1.0\n", encoding="utf-8")
            self.assertIsNone(collect_cann_version([empty], cfg))
            cfg.unlink()
            self.assertIsNone(collect_cann_version([empty], cfg))
            self.assertIsNone(collect_cann_version([tmpdir / "missing-root"], tmpdir / "missing.cfg"))

    def test_collect_versions_includes_python_and_triton_ascend(self) -> None:
        statements: list[str] = []

        def fake_version_from_module(python_bin: str, statement: str) -> str:
            statements.append(statement)
            return "mock"

        with mock.patch.object(environment_lib, "_version_from_module", side_effect=fake_version_from_module):
            versions = environment_lib.collect_versions("python")
        self.assertEqual(
            set(versions),
            {"python", "torch_npu", "torch", "vllm", "vllm_ascend", "triton_ascend"},
        )
        self.assertTrue(any("platform.python_version()" in statement for statement in statements))
        triton_statement = next(statement for statement in statements if "triton-ascend" in statement)
        self.assertIn("importlib.metadata", triton_statement)
        self.assertIn("triton_ascend", triton_statement)

    def test_runtime_probe_runs_outside_checkout(self) -> None:
        captured: dict[str, Any] = {}

        def fake_sh(cmd: list[str], **kwargs: Any) -> str:
            captured["cmd"] = cmd
            captured.update(kwargs)
            return json.dumps(
                {
                    "metadata_version": "0.34.0",
                    "module_version": "0.34.0",
                    "module_file": None,
                    "direct_url_text": None,
                    "version_file_text": None,
                }
            )

        with mock.patch.object(environment_lib, "_sh", side_effect=fake_sh):
            runtime = environment_lib.collect_vllm_omni_runtime(sys.executable)
        self.assertEqual(runtime, {"version": "0.34.0", "commit": "not determined", "tag": "untagged"})
        self.assertEqual(captured.get("cwd"), tempfile.gettempdir())

    def test_require_snapshot_flag(self) -> None:
        fake_env = {
            "model_snapshot": {
                "revision": "deadbeef",
                "revision_verified": False,
                "cache_root": "/tmp/cache",
                "local_path": None,
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            campaign_path = Path(tmp) / "campaign.json"
            shutil.copyfile(CAMPAIGN_DIR / "campaign.json", campaign_path)
            with mock.patch.object(environment_lib, "collect_environment", return_value=fake_env):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(
                        environment_lib.main(["--campaign", str(campaign_path), "--repo-dir", tmp, "--machine", "a3"]),
                        0,
                    )
                    self.assertEqual(
                        environment_lib.main(
                            [
                                "--campaign",
                                str(campaign_path),
                                "--repo-dir",
                                tmp,
                                "--machine",
                                "a3",
                                "--require-snapshot",
                            ]
                        ),
                        1,
                    )


class EvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")

    def test_build_evidence_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            slug = self.campaign["slug"]
            fake_campaign_dir = tmpdir / "tests" / "perf-campaigns" / slug
            fake_campaign_dir.mkdir(parents=True)
            shutil.copyfile(CAMPAIGN_DIR / "campaign.json", fake_campaign_dir / "campaign.json")
            shutil.copytree(CAMPAIGN_DIR / "inputs", fake_campaign_dir / "inputs")
            recipe = tmpdir / self.campaign["recipe"]
            recipe.parent.mkdir(parents=True)
            shutil.copyfile(REPO_ROOT / self.campaign["recipe"], recipe)
            results = fake_campaign_dir / "results" / "a3"
            (results / "configs").mkdir(parents=True)
            (results / "raw/logs").mkdir(parents=True)
            (results / "logs").mkdir(parents=True)
            (results / "npu").mkdir(parents=True)
            (results / "timings").mkdir(parents=True)
            (results / "summaries/latency/tp1").mkdir(parents=True)
            (results / "summaries/memory/tp1").mkdir(parents=True)
            (results / "samples/tp1/t2i_1328x1328").mkdir(parents=True)
            (results / "environment.json").write_text(json.dumps(_sample_env()), encoding="utf-8")
            (results / "failures.json").write_text('{"failures": []}\n', encoding="utf-8")
            (results / "configs/tp1.json").write_text("[]\n", encoding="utf-8")
            (results / "raw/diffusion_result_x.json").write_text("[]\n", encoding="utf-8")
            (results / "raw/logs/client.log").write_text("log\n", encoding="utf-8")
            (results / "logs/run_tp1.log").write_text("run log\n", encoding="utf-8")
            (results / "npu/npu_samples.txt").write_text("npu\n", encoding="utf-8")
            (results / "timings/omni_timing.txt").write_text("OmniTiming\n", encoding="utf-8")
            workload = self.campaign["workloads"][0]
            memory_workload = next(
                w for w in self.campaign["workloads"] if w["name"] == self.campaign["memory_table"][0]
            )
            (results / f"summaries/latency/tp1/{workload['name']}.json").write_text(
                json.dumps(_success_summary(self.campaign, "tp1", workload, 9.5, 20.0)), encoding="utf-8"
            )
            (results / f"summaries/memory/tp1/{memory_workload['name']}.json").write_text(
                json.dumps(_success_summary(self.campaign, "tp1", memory_workload, 20.0, 30.0, run_kind="memory")),
                encoding="utf-8",
            )
            (results / "samples/tp1/t2i_1328x1328/req_0000_0.png").write_bytes(b"png0")
            (results / "samples/tp1/t2i_1328x1328/req_0001_0.png").write_bytes(b"png1")
            (results / "samples/tp1/t2i_1328x1328/req_0002_0.png").write_bytes(b"png2")
            out_dir = tmpdir / "out"
            archive, sha_file = build_evidence(
                campaign_path=fake_campaign_dir / "campaign.json",
                repo_dir=tmpdir,
                machine="a3",
                out_dir=out_dir,
            )
            self.assertTrue(archive.is_file())
            self.assertTrue(sha_file.is_file())
            self.assertEqual(
                sha_file.read_text(encoding="utf-8").strip(),
                f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}",
            )
            with tarfile.open(archive, "r:gz") as tar:
                names = tar.getnames()
                root = names[0].split("/", 1)[0]
                required_suffixes = [
                    "manifest.json",
                    "environment.json",
                    "recipe.md",
                    "campaign.json",
                    "failures.json",
                    "configs/tp1.json",
                    "raw/diffusion_result_x.json",
                    "raw/logs/client.log",
                    "logs/run_tp1.log",
                    "npu/npu_samples.txt",
                    "timings/omni_timing.txt",
                    f"summaries/latency/tp1/{workload['name']}.json",
                    f"summaries/memory/tp1/{memory_workload['name']}.json",
                    "inputs/assets/SHA256SUMS.txt",
                ]
                for suffix in required_suffixes:
                    self.assertIn(f"{root}/{suffix}", names)
                manifest_member = tar.extractfile(f"{root}/manifest.json")
                self.assertIsNotNone(manifest_member)
                assert manifest_member is not None
                manifest = json.loads(manifest_member.read().decode("utf-8"))
                self.assertEqual(manifest["model_revision"], self.campaign["model"]["revision"])
                self.assertIn("matrix", manifest)
                self.assertIn("memory_run", manifest["matrix"])
                self.assertIn("timeouts", manifest["matrix"])
                self.assertEqual(manifest["matrix"]["memory_table"], self.campaign["memory_table"])
                self.assertEqual(manifest["matrix"]["max_samples_per_cell"], 1)
                self.assertEqual(manifest["matrix"]["sample_workloads"], self.campaign["sample_workloads"])
                self.assertIn(f"{root}/samples/tp1/t2i_1328x1328/req_0000_0.png", names)
                self.assertNotIn(f"{root}/samples/tp1/t2i_1328x1328/req_0001_0.png", names)
                self.assertNotIn(f"{root}/samples/tp1/t2i_1328x1328/req_0002_0.png", names)
                self.assertEqual(
                    sorted(path.name for path in (results / "samples/tp1/t2i_1328x1328").iterdir()),
                    ["req_0000_0.png", "req_0001_0.png", "req_0002_0.png"],
                )
                self.assertTrue(manifest["files"])
                self.assertTrue(all("sha256" in entry for entry in manifest["files"]))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(EvidenceError):
                build_evidence(
                    campaign_path=CAMPAIGN_DIR / "campaign.json",
                    repo_dir=REPO_ROOT,
                    machine="no-such-machine",
                    out_dir=Path(tmp),
                )


class RegistryDigestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")

    def test_registry_digest_parsing_and_collect_image(self) -> None:
        tag = self.campaign["image"]["tag"]
        self.assertEqual(parse_image_reference(tag), ("quay.io", "ascend/vllm-omni", "v0.34.0-a3"))
        self.assertIsNone(parse_image_reference("quay.io/ascend/vllm-omni"))
        self.assertIsNone(parse_image_reference("quay.io/ascend/vllm-omni:"))
        self.assertIsNone(parse_image_reference(""))
        self.assertEqual(
            image_manifest_url(tag),
            "https://quay.io/v2/ascend/vllm-omni/manifests/v0.34.0-a3",
        )
        digest = "sha256:" + "a" * 64
        index_headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: application/vnd.oci.image.index.v1+json\r\n"
            f"Docker-Content-Digest: {digest}\r\n"
            "\r\n"
        )
        self.assertEqual(parse_docker_content_digest(index_headers), digest)
        manifest_list_headers = (
            "HTTP/1.1 200 OK\r\n"
            "content-type: application/vnd.docker.distribution.manifest.list.v2+json\r\n"
            f"docker-content-digest: SHA256:{'B' * 64}\r\n"
        )
        self.assertEqual(parse_docker_content_digest(manifest_list_headers), "sha256:" + "b" * 64)
        self.assertIsNone(parse_docker_content_digest("HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\n"))
        self.assertIsNone(parse_docker_content_digest("Docker-Content-Digest: not-a-digest\r\n"))
        self.assertIsNone(parse_docker_content_digest(None))

        seen_urls: list[str] = []

        def fake_headers(url: str) -> str:
            seen_urls.append(url)
            return index_headers

        resolved = resolve_registry_image_digest(tag, header_fetcher=fake_headers)
        self.assertEqual(resolved, f"quay.io/ascend/vllm-omni@{digest}")
        self.assertEqual(seen_urls, ["https://quay.io/v2/ascend/vllm-omni/manifests/v0.34.0-a3"])
        self.assertIsNone(resolve_registry_image_digest(tag, header_fetcher=lambda _url: ""))

        with mock.patch.object(Path, "is_file", return_value=False):
            messages = io.StringIO()
            with redirect_stdout(messages):
                image = environment_lib._collect_image(
                    self.campaign,
                    {},
                    header_fetcher=fake_headers,
                )
            self.assertEqual(image["digest"], digest)
            self.assertIn(f"quay.io/ascend/vllm-omni@{digest}", image["repo_digests"])
            self.assertIn("image digest resolved from registry", messages.getvalue())
            self.assertIn("RepoDigests", messages.getvalue())

            env_digest = "sha256:" + "c" * 64

            def fail_fetcher(_url: str) -> str:
                raise AssertionError("registry lookup must not run when env digest is provided")

            env_image = environment_lib._collect_image(
                self.campaign,
                {"IMAGE_REPO_DIGEST": f"quay.io/ascend/vllm-omni@{env_digest}"},
                header_fetcher=fail_fetcher,
            )
            self.assertEqual(env_image["digest"], env_digest)

    def test_run_all_has_overview_and_preserves_flow(self) -> None:
        run_all = (SCRIPTS_DIR / "run_all.sh").read_text(encoding="utf-8")
        self.assertIn("run_all overview:", run_all)
        self.assertIn("expected_service_starts=", run_all)
        self.assertNotIn("fetch_model", run_all)
        self.assertNotIn("HF_ENDPOINT", run_all)
        self.assertIn('collect_env.sh" --require-snapshot', run_all)
        setup_pos = run_all.index('echo "== setup_env =="')
        collect_pos = run_all.index('echo "== collect_env =="')
        smoke_pos = run_all.index('echo "== smoke =="')
        snapshot_pos = run_all.index('echo "== verify model revision in HF cache =="')
        campaign_pos = run_all.index('echo "== campaign profiles=')
        self.assertLess(setup_pos, collect_pos)
        self.assertLess(collect_pos, smoke_pos)
        self.assertLess(smoke_pos, snapshot_pos)
        self.assertLess(snapshot_pos, campaign_pos)
        self.assertNotIn("huggingface_hub", (SCRIPTS_DIR / "setup_env.sh").read_text(encoding="utf-8"))


class ShellScriptStaticTests(unittest.TestCase):
    def test_repo_dir_resolution_uses_campaign_dir(self) -> None:
        scripts = sorted(SCRIPTS_DIR.glob("*.sh"))
        self.assertTrue(scripts)
        checked = 0
        pattern = re.compile(r"^\s*(?:export\s+)?REPO_DIR=")
        for script in scripts:
            for line_no, line in enumerate(script.read_text(encoding="utf-8").splitlines(), start=1):
                if not pattern.match(line):
                    continue
                checked += 1
                with self.subTest(script=script.name, line=line_no):
                    self.assertIn("CAMPAIGN_DIR", line)
                    self.assertNotIn("SCRIPT_DIR", line)
        self.assertGreaterEqual(checked, 4)

    def test_run_campaign_uses_utc_timestamps(self) -> None:
        text = (SCRIPTS_DIR / "run_campaign.sh").read_text(encoding="utf-8")
        self.assertIn('TS="$(date -u +%Y%m%d-%H%M%S)"', text)
        self.assertNotIn('TS="$(date +%Y%m%d-%H%M%S)"', text)

    def test_run_campaign_resolved_devices_name(self) -> None:
        text = (SCRIPTS_DIR / "run_campaign.sh").read_text(encoding="utf-8")
        env_device_assignments = [
            line for line in text.splitlines() if re.match(r"^\s*(?:export\s+)?DEVICES=(?:\S|$)", line)
        ]
        self.assertEqual(env_device_assignments, [])
        per_profile_assignments = [
            line for line in text.splitlines() if re.match(r"^\s*(?:export\s+)?DEVICES_[A-Z0-9]+=", line)
        ]
        self.assertEqual(per_profile_assignments, [])  # reserved for user overrides, never assigned here
        resolved_assignments = [line for line in text.splitlines() if re.match(r"^\s*RESOLVED_DEVICES=", line)]
        self.assertGreaterEqual(len(resolved_assignments), 3)
        self.assertNotIn("${DEVICES}", text)


if __name__ == "__main__":
    unittest.main()
