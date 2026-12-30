#!/usr/bin/env python3
"""parse_sample.py <sample.log> — per-NPU peaks from periodic npu-smi info snapshots.
Fixes vs v1: Bus-Id regex accepts dots (0000:C1:00.0); AICore accepts floats;
process rows parsed from pipe-separated cells (NPU Chip | pid | name | mem | NA)."""
import re, sys, json

path = sys.argv[1]
text = open(path, errors="replace").read()

row_re = re.compile(
    r"\|\s*(\d+)\s+910B3\s+\|\s*OK[^\n]*\n"
    r"\|\s*\d+\s*\|\s*[0-9A-Fa-f.:]+\s*\|\s*([\d.]+)\s+(\d+)\s*/\s*0\s+(\d+)\s*/\s*(\d+)")

proc_re = re.compile(r"^\|\s*(\d+)\s+\S+\s*\|\s*(\d+)\s*\|\s*(\S+)\s*\|\s*(\d+)\s*\|", re.M)

peaks = {}
def slot(npu, total=0):
    return peaks.setdefault(npu, {
        "aicore_pct_max": 0.0, "mem_mb_max": 0, "hbm_used_mb_max": 0,
        "hbm_total_mb": total, "proc_mem_mb_max": 0, "proc_name": ""})

for m in row_re.finditer(text):
    npu = int(m.group(1))
    aicore = float(m.group(2)); mem = int(m.group(3))
    hbm = int(m.group(4)); total = int(m.group(5))
    d = slot(npu, total)
    d["aicore_pct_max"] = max(d["aicore_pct_max"], aicore)
    d["mem_mb_max"] = max(d["mem_mb_max"], mem)
    d["hbm_used_mb_max"] = max(d["hbm_used_mb_max"], hbm)
    d["hbm_total_mb"] = max(d["hbm_total_mb"], total)

for m in proc_re.finditer(text):
    npu = int(m.group(1)); name = m.group(3); pmem = int(m.group(4))
    d = slot(npu)
    if pmem > d["proc_mem_mb_max"]:
        d["proc_mem_mb_max"] = pmem
        d["proc_name"] = name

print(json.dumps({str(k): peaks[k] for k in sorted(peaks)}, indent=1))
