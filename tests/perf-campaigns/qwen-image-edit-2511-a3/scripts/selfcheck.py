#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local stdlib self-check for campaign parsing, configs, summaries and recipe fill."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
CAMPAIGN_DIR = SCRIPTS_DIR.parent
REPO_ROOT = CAMPAIGN_DIR.parents[2]
TESTS_DIR = CAMPAIGN_DIR.parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib.campaign import (  # noqa: E402
    PROFILE_ORDER,
    CampaignError,
    config_campaign_rel,
    load_campaign,
    resolve_profile_devices,
    run_counts,
    validate_campaign,
)
from lib.configs import (  # noqa: E402
    build_config,
    dumps_config,
    generation_extra_body,
    select_workloads,
    test_name_for,
)
from lib.environment import (  # noqa: E402
    InputVerificationError,
    parse_driver_version,
    resolve_model_snapshot,
    verify_inputs,
)
from lib.evidence import EvidenceError, build_evidence  # noqa: E402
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
    render_measured_env,
    render_software_env,
    replace_recipe_blocks,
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
        "collected_at": "2026-12-16T00:00:00Z",
        "hardware": "Atlas 800I A3",
        "os": "Linux test",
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
        "vllm_omni_version": "0.34.0",
        "vllm_omni_commit": "0" * 40,
        "vllm_omni_tag": "v0.34.0",
        "driver_version": "25.5.0",
        "env": {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        },
        "inputs_verified": [{"path": "prompts/x", "sha256_expected": "0" * 64, "sha256_actual": "0" * 64, "ok": True}],
        "model_snapshot": {"found": True, "revision_verified": True},
    }


def _success_summary(
    campaign: dict[str, Any], profile: str, workload: dict[str, Any], median: float, peak_gb: float
) -> dict[str, Any]:
    devices = [str(i) for i in range(int(campaign["profiles"][profile]["device_count"]))]
    per_die = {
        device: {"peak_gb": peak_gb, "mean_gb": peak_gb - 1.0, "peak_mb": peak_gb * 1024, "samples": 3}
        for device in devices
    }
    generation = campaign["generation"]
    return {
        "schema_version": 1,
        "slug": campaign["slug"],
        "machine": "a3",
        "profile": profile,
        "workload": workload["name"],
        "task": campaign["task"],
        "model_id": campaign["model"]["hf_id"],
        "model_revision": campaign["model"]["revision"],
        "git_sha": "1" * 40,
        "timestamp": "2026-12-16T00:00:00Z",
        "steps": generation["steps"],
        "true_cfg_scale": generation["true_cfg_scale"],
        "guidance_scale": generation.get("guidance_scale"),
        "negative_prompt": None,
        "width": workload["width"],
        "height": workload["height"],
        "condition_images": workload["condition_images"],
        "num_prompts": workload["num_prompts"],
        "warmup_requests": workload["warmup_requests"],
        "max_concurrency": workload["max_concurrency"],
        "status": "success",
        "error": None,
        "median_s": median,
        "mean_s": median + 0.1,
        "p95_s": median + 0.5,
        "p99_s": median + 0.7,
        "throughput_qps": 1.0 / median,
        "completed": workload["num_prompts"],
        "failed": 0,
        "request_errors": [],
        "memory": {
            "unit": "GB",
            "mb_per_gb": 1024.0,
            "devices": devices,
            "per_die": per_die,
            "peak_hbm_per_die_gb": peak_gb,
            "mean_hbm_per_die_gb": peak_gb - 1.0,
            "complete": True,
        },
        "artifacts": {},
    }


def _make_results_root(
    tmp: Path,
    campaign: dict[str, Any],
    *,
    missing_cell: tuple[str, str] | None = None,
    failed_cell: tuple[str, str] | None = None,
    fail_reason: str = "OOM",
    include_env: bool = True,
) -> Path:
    results_root = tmp / "results"
    machine_dir = results_root / "a3"
    machine_dir.mkdir(parents=True, exist_ok=True)
    if include_env:
        (machine_dir / "environment.json").write_text(json.dumps(_sample_env(), indent=2) + "\n", encoding="utf-8")
    profiles = [p for p in PROFILE_ORDER if p in campaign["profiles"]]
    for p_index, profile in enumerate(profiles):
        for w_index, workload in enumerate(campaign["workloads"]):
            if missing_cell == (profile, workload["name"]):
                continue
            if failed_cell == (profile, workload["name"]):
                summary = build_failed_summary(
                    campaign,
                    machine="a3",
                    profile=profile,
                    git_sha="1" * 40,
                    workload=workload,
                    reason=fail_reason,
                    artifacts={},
                    timestamp="2026-12-16T00:00:00Z",
                )
            else:
                summary = _success_summary(
                    campaign,
                    profile,
                    workload,
                    median=5.0 + p_index + w_index * 0.5,
                    peak_gb=20.0 + p_index + w_index * 0.1,
                )
            target = machine_dir / "summaries" / profile / f"{workload['name']}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return results_root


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
        mutate("negative prompt set", lambda d: d["generation"].__setitem__("negative_prompt", "bad"))
        mutate("empty workloads", lambda d: d.__setitem__("workloads", []))
        mutate("workload missing width", lambda d: d["workloads"][0].pop("width"))
        mutate("duplicate workload", lambda d: d["workloads"].append(copy.deepcopy(d["workloads"][0])))
        mutate("bad profile args", lambda d: d["profiles"]["tp2"]["serve_args"].pop("tensor-parallel-size"))
        mutate("profile devices mismatch", lambda d: d["profiles"]["sp4"].__setitem__("devices", ["0"]))
        mutate("unknown peak workload", lambda d: d.__setitem__("peak_hbm_workloads", ["nope"]))
        mutate("smoke profile not tp1", lambda d: d["smoke"].__setitem__("profile", "sp4"))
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

    def test_resolve_devices_and_counts(self) -> None:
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
        counts = run_counts(self.campaign)
        if self.campaign["task"] == "t2i":
            self.assertEqual((counts["workloads"], counts["runs"]), (8, 32))
        else:
            self.assertEqual((counts["workloads"], counts["runs"]), (15, 60))
        self.assertEqual(counts["runs"], len(self.campaign["workloads"]) * len(self.campaign["profiles"]))
        self.assertEqual(
            counts["measured_requests_per_profile"],
            sum(w["num_prompts"] for w in self.campaign["workloads"]),
        )


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")
        self.profiles = [p for p in PROFILE_ORDER if p in self.campaign["profiles"]]

    def test_profile_configs(self) -> None:
        project_rel = config_campaign_rel(self.campaign)
        runner_task = "t2i" if self.campaign["task"] == "t2i" else "i2i"
        for profile in self.profiles:
            with self.subTest(profile=profile):
                config = build_config(self.campaign, profile, "a3")
                self.assertEqual(len(config), 1)
                case = config[0]
                self.assertEqual(case["test_name"], test_name_for(self.campaign, profile))
                self.assertEqual(case["server_type"], "vllm-omni")
                self.assertEqual(case["benchmark_endpoint"], self.campaign["endpoint"])
                self.assertEqual(case["server_params"]["model"], self.campaign["model"]["hf_id"])
                serve_args = case["server_params"]["serve_args"]
                for key, value in self.campaign["profiles"][profile]["serve_args"].items():
                    self.assertEqual(serve_args[key], value)
                self.assertIs(serve_args["enforce-eager"], True)
                self.assertIs(serve_args["trust-remote-code"], True)
                self.assertEqual(serve_args["revision"], self.campaign["model"]["revision"])
                mark = case["mark"]
                self.assertEqual(mark[0]["hardware_marks"]["res"], {"npu": "A3"})
                self.assertEqual(
                    mark[0]["hardware_marks"]["num_cards"], self.campaign["profiles"][profile]["device_count"]
                )
                self.assertEqual(mark[1:], ["full_model", "diffusion"])
                params = case["benchmark_params"]
                self.assertEqual([p["name"] for p in params], [w["name"] for w in self.campaign["workloads"]])
                extra = generation_extra_body(self.campaign)
                self.assertEqual(extra["true_cfg_scale"], 4.0)
                self.assertNotIn("negative_prompt", extra)
                if self.campaign["task"] == "edit":
                    self.assertEqual(extra["guidance_scale"], 1.0)
                else:
                    self.assertNotIn("guidance_scale", extra)
                for param, workload in zip(params, self.campaign["workloads"]):
                    self.assertEqual(param["dataset"], "custom")
                    self.assertEqual(param["task"], runner_task)
                    self.assertEqual(
                        param["dataset-path"],
                        f"{project_rel}/inputs/prompts/{workload['dataset']}",
                    )
                    self.assertTrue((TESTS_DIR / param["dataset-path"]).is_file())
                    self.assertFalse(Path(param["dataset-path"]).is_absolute())
                    self.assertFalse(param["dataset-path"].startswith("tests/"))
                    self.assertEqual(param["num-prompts"], workload["num_prompts"])
                    self.assertEqual(param["max-concurrency"], workload["max_concurrency"])
                    self.assertEqual(param["warmup-requests"], workload["warmup_requests"])
                    self.assertEqual(param["width"], workload["width"])
                    self.assertEqual(param["height"], workload["height"])
                    self.assertEqual(param["num-inference-steps"], self.campaign["generation"]["steps"])
                    self.assertEqual(param["seed"], self.campaign["generation"]["seed"])
                    self.assertEqual(param["extra-body"], extra)
                    self.assertEqual("save-dir" in param, workload["name"] in self.campaign["sample_workloads"])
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

    def test_deterministic_and_cli(self) -> None:
        profile = self.profiles[0]
        first_text = dumps_config(build_config(self.campaign, profile, "a3"))
        second_text = dumps_config(build_config(self.campaign, profile, "a3"))
        self.assertEqual(first_text, second_text)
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

    def test_smoke_config(self) -> None:
        config = build_config(self.campaign, "tp1", "a3", smoke=True)
        self.assertEqual(len(config), 1)
        case = config[0]
        self.assertTrue(case["test_name"].endswith("_smoke"))
        self.assertEqual(len(case["benchmark_params"]), 1)
        param = case["benchmark_params"][0]
        self.assertEqual(param["num-prompts"], 1)
        self.assertEqual(param["warmup-requests"], 1)
        self.assertEqual(param["max-concurrency"], 1)
        with self.assertRaises(CampaignError):
            build_config(self.campaign, "tp2", "a3", smoke=True)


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
        self.assertEqual(classify_failure(["HTTP 500: Internal Server Error"]), "HTTP 500: Internal Server Error")
        self.assertEqual(classify_failure([], "all good"), "no successful result")

    def test_record_to_summary_and_latest(self) -> None:
        profile = "tp1"
        workload = self.campaign["workloads"][0]
        param = build_config(self.campaign, profile, "a3")[0]["benchmark_params"][0]
        record: dict[str, Any] = {
            "timestamp": "20261216-000001",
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
            memory=memory,
            artifacts={"raw_file": "raw.json"},
        )
        self.assertTrue(summary_is_success(summary))
        self.assertEqual(summary["status"], "success")
        self.assertEqual(summary["median_s"], 12.345)
        self.assertEqual(summary["p95_s"], 13.0)
        self.assertEqual(summary["p99_s"], 14.0)
        self.assertEqual(summary["completed"], workload["num_prompts"])
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["width"], workload["width"])
        self.assertEqual(summary["height"], workload["height"])
        self.assertEqual(summary["condition_images"], workload["condition_images"])
        self.assertEqual(summary["model_revision"], self.campaign["model"]["revision"])
        self.assertEqual(summary["memory"]["per_die"]["0"]["peak_gb"], 40.0)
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
            memory=memory,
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

    def test_summarize_run_missing_record_writes_failed_summary(self) -> None:
        workload = self.campaign["workloads"][0]
        config = build_config(self.campaign, "tp1", "a3", only=[workload["name"]])
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cfg_path = tmpdir / "config.json"
            cfg_path.write_text(dumps_config(config), encoding="utf-8")
            raw_dir = tmpdir / "raw"
            raw_dir.mkdir()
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
            )
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["status"], "failed")
            self.assertEqual(result[0]["error"], "timeout")
            payload = json.loads(failures_file.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["failures"]), 1)
            self.assertEqual(payload["failures"][0]["workload"], workload["name"])
            self.assertEqual(len(refresh_failures(summaries_dir, failures_file, machine="a3")), 1)


class RecipeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.campaign = load_campaign(CAMPAIGN_DIR / "campaign.json")
        self.recipe_path = REPO_ROOT / self.campaign["recipe"]
        self.required = block_ids_for(self.campaign)

    def test_rendered_tables_missing_and_failed_cells(self) -> None:
        workloads = self.campaign["workloads"]
        missing = ("tp2", str(self.campaign["peak_hbm_workloads"][0]))
        failed = ("sp2", str(self.campaign["peak_hbm_workloads"][1]))
        with tempfile.TemporaryDirectory() as tmp:
            results_root = _make_results_root(
                Path(tmp), self.campaign, missing_cell=missing, failed_cell=failed, fail_reason="OOM"
            )
            env = load_environment(results_root, "a3")
            summaries = load_summaries(results_root, "a3")
            replacements = build_replacements(self.campaign, env, summaries)
            self.assertEqual(set(replacements), set(self.required))
            self.assertIn("<table>", replacements["software-env"])
            self.assertIn("quay.io/ascend/vllm-omni:v0.34.0-a3", replacements["software-env"])
            self.assertIn("CANN 9.3.0", replacements["software-env"])
            self.assertIn("vLLM / vLLM-Ascend", replacements["software-env"])
            measured = replacements["measured-env"]
            for header in (
                "Hardware",
                "Image",
                "digest",
                "vllm-omni tag",
                "commit",
                "CANN",
                "torch_npu",
                "Measured at",
            ):
                self.assertIn(f"<th>{header}</th>", measured)
            latency = replacements[f"{self.campaign['task']}-latency"]
            self.assertIn("<table>", latency)
            self.assertIn('align="right"', latency)
            self.assertIn(" s</td>", latency)
            self.assertIn(">—</td>", latency)
            self.assertIn("Missing cells:", latency)
            self.assertIn("OOM", latency)
            self.assertIn("not measured", latency)
            self.assertEqual(latency.count("<tr>"), len(workloads) + 1)
            if self.campaign["task"] == "edit":
                self.assertIn(
                    f"{workloads[0]['width']}x{workloads[0]['height']}, {workloads[0]['condition_images']} img", latency
                )
            peak = replacements["peak-hbm"]
            self.assertIn("Peak HBM/die", peak)
            self.assertIn(" GB</td>", peak)
            first_peak_name = self.campaign["peak_hbm_workloads"][0]
            first_peak_index = next(idx for idx, item in enumerate(workloads) if item["name"] == first_peak_name)
            self.assertIn(f"{20.0 + first_peak_index * 0.1:.1f} GB", peak)
            self.assertIn("Missing cells:", peak)
            peak_rows = len(self.campaign["peak_hbm_workloads"]) * len(self.campaign["profiles"])
            self.assertEqual(peak.count("<tr>"), peak_rows + 1)

    def test_software_env_not_collected(self) -> None:
        self.assertIn("not collected", render_software_env({}))
        measured = render_measured_env({})
        self.assertEqual(measured.count("not collected"), 8)

    def test_fill_idempotent_preserves_outside_and_crlf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            results_root = _make_results_root(
                tmpdir,
                self.campaign,
                missing_cell=("tp1", self.campaign["workloads"][-1]["name"]),
                failed_cell=("sp4", self.campaign["workloads"][0]["name"]),
                fail_reason="timeout",
            )
            recipe = tmpdir / "recipe.md"
            original = "# Title\n\nintro sentinel\n\n" + self.recipe_path.read_text(encoding="utf-8")
            original += "\nfooter sentinel\n"
            recipe.write_text(original, encoding="utf-8", newline="\n")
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
            self.assertIn("<p>Missing cells:", first_text)
            self.assertIn("timeout", first_text)
            fill_recipe_file(
                recipe_path=recipe, campaign=self.campaign, results_root=results_root, machine="a3", check=False
            )
            self.assertEqual(recipe.read_bytes(), first)
            # CRLF recipes keep CRLF inside replaced blocks.
            crlf = original.replace("\n", "\r\n")
            crlf_text = replace_recipe_blocks(
                crlf,
                build_replacements(
                    self.campaign, load_environment(results_root, "a3"), load_summaries(results_root, "a3")
                ),
                self.required,
            )
            self.assertNotIn("\n", crlf_text.replace("\r\n", ""))
            self.assertEqual(crlf_text.count("<!-- fill:begin"), len(self.required))

    def test_check_mode_empty_results_and_missing_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            recipe = tmpdir / "recipe.md"
            original = self.recipe_path.read_bytes()
            recipe.write_bytes(original)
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
            # Duplicate marker is rejected.
            with self.assertRaises(RecipeError):
                parse_recipe_blocks(
                    recipe.read_text(encoding="utf-8") + f"\n<!-- fill:begin {self.required[0]} -->\n",
                    self.required,
                )
            # Check mode with real results reports data available.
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
            found = resolve_model_snapshot(self.campaign, {"HF_HUB_CACHE": str(cache)})
            self.assertTrue(found["found"])
            self.assertTrue(found["revision_verified"])
            self.assertEqual(Path(found["snapshot_dir"]), snapshot.resolve())
            missing = resolve_model_snapshot(self.campaign, {"HF_HUB_CACHE": str(cache / "none")})
            self.assertFalse(missing["found"])
            self.assertFalse(missing["revision_verified"])
            local_campaign = copy.deepcopy(self.campaign)
            local_campaign["model"]["local_path"] = str(snapshot)
            local_result = resolve_model_snapshot(local_campaign, {})
            self.assertEqual(local_result["source"], "local_path")
            self.assertTrue(local_result["revision_verified"])
        self.assertEqual(parse_driver_version("Version=25.5.0\nInnerversion=x\n"), "25.5.0")
        self.assertIsNone(parse_driver_version(""))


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
            (results / "summaries/tp1").mkdir(parents=True)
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
            (results / f"summaries/tp1/{workload['name']}.json").write_text(
                json.dumps(_success_summary(self.campaign, "tp1", workload, 9.5, 20.0)), encoding="utf-8"
            )
            (results / "samples/tp1/t2i_1328x1328/req_0000_0.png").write_bytes(b"png")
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
            import tarfile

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
                    f"summaries/tp1/{workload['name']}.json",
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


if __name__ == "__main__":
    unittest.main()
