"""Parse a GR00T paired red/green inference log into per-episode records and a failure-trend summary.

Usage: python analyze_paired_log.py <inference.log> [--out-dir DIR]
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

XYZ = r"\((-?[\d.]+),(-?[\d.]+),(-?[\d.]+)\)"
TASK_RE = re.compile(r"\[Task\] .* \(layout=(\d+) pair_slot=(\d+)/(\d+) pair_order=([a-z/]+)\)")
PROGRESS0_RE = re.compile(
    rf"\[Progress\] step=0000 .*task=(\w+) .*target={XYZ} .*wrong={XYZ} bin={XYZ}"
)
MILESTONE_RE = re.compile(r"\[Milestone\] step=(\d+) t=\s*([\d.]+)s task=(\w+) (.+?):")
EPISODE_RE = re.compile(r"\[Episode (\d+)\] (.*)")
KV_RE = re.compile(r"(\w+)=([^\s]+)")

MILESTONE_KEYS = {
    "EE is near target cube": "ee_near_target",
    "Jaw is closing/closed after opening": "jaw_closing",
    "Target cube is lifted": "target_lifted",
    "Target cube is near bin": "target_near_bin",
    "Target cube is in success zone": "success_zone",
    "Wrong cube moved beyond diagnostic threshold": "wrong_cube_moved",
    "Wrong cube is in success zone": "wrong_cube_near_bin",
}


def _num(value: str):
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def parse_log(path: Path) -> list[dict]:
    episodes: list[dict] = []
    current: dict = {"milestones": {}}
    for line in path.read_text(errors="replace").splitlines():
        if m := TASK_RE.search(line):
            current = {
                "layout": int(m.group(1)),
                "pair_slot": int(m.group(2)),
                "pair_order": m.group(4),
                "milestones": {},
            }
        elif m := PROGRESS0_RE.search(line):
            vals = [float(v) for v in m.groups()[1:]]
            current["target_xyz0"], current["wrong_xyz0"], current["bin_xyz0"] = vals[0:3], vals[3:6], vals[6:9]
        elif m := MILESTONE_RE.search(line):
            key = MILESTONE_KEYS.get(m.group(4).strip())
            if key and key not in current["milestones"]:
                current["milestones"][key] = float(m.group(2))
        elif m := EPISODE_RE.search(line):
            record = dict(current)
            record["episode"] = int(m.group(1))
            record.update({k: _num(v) for k, v in KV_RE.findall(m.group(2))})
            episodes.append(record)
            current = {"milestones": {}}
    return episodes


def approached_cube(ep: dict) -> str | None:
    """Which cube the TCP was over (XY) at the first jaw close; None for old logs or no close."""
    t, w = ep.get("close_tcp_target_xy"), ep.get("close_tcp_wrong_xy")
    if not isinstance(t, float) or not isinstance(w, float) or math.isnan(t) or math.isnan(w):
        return None
    return "target" if t <= w else "wrong"


def classify(ep: dict) -> str:
    """Failure taxonomy. Order matters: the first matching category wins."""
    ms = ep["milestones"]
    if ep.get("success"):
        return "success_clean" if "wrong_cube_moved" not in ms else "success_but_disturbed_wrong"
    if ep.get("wrong_success_like") or "wrong_cube_near_bin" in ms:
        return "grounding:wrong_cube_placed"
    if "wrong_cube_moved" in ms and "target_lifted" not in ms:
        return "grounding:wrong_cube_handled"
    if approached_cube(ep) == "wrong" and "target_lifted" not in ms:
        return "grounding:approached_wrong"
    # ee_near_target is measured from the gripper body (not TCP), so it is not used for the taxonomy.
    if "target_lifted" not in ms:
        return "precision:grasp_failed" if "jaw_closing" in ms else "reach:no_grasp_attempt"
    if "target_near_bin" not in ms:
        return "transport:lifted_not_to_bin"
    return "place:near_bin_not_success"


def chosen_cube(ep: dict) -> str:
    """Which cube the policy committed to (by physical evidence)."""
    ms = ep["milestones"]
    approach = approached_cube(ep)
    target_evidence = "target_lifted" in ms or ep.get("success") or approach == "target"
    wrong_evidence = "wrong_cube_moved" in ms or ep.get("wrong_success_like") or approach == "wrong"
    if target_evidence and not wrong_evidence:
        return "target"
    if wrong_evidence and not target_evidence:
        return "wrong"
    if target_evidence and wrong_evidence:
        return "both"
    return "none"


def summarize(episodes: list[dict]) -> dict:
    for ep in episodes:
        ep["category"] = classify(ep)
        ep["chosen"] = chosen_cube(ep)
        # physical identity of the chosen cube, so prompt sensitivity can be checked per layout
        if ep["chosen"] in ("target", "wrong"):
            ep["chosen_color"] = ep["task"] if ep["chosen"] == "target" else ("green" if ep["task"] == "red" else "red")
        else:
            ep["chosen_color"] = None
        if "target_xyz0" in ep:
            t, w = ep["target_xyz0"], ep["wrong_xyz0"]
            ep["target_is_closer_to_base"] = math.hypot(t[0], t[1]) < math.hypot(w[0], w[1])
            ep["target_is_left"] = t[1] > w[1]
            ep["cube_separation"] = math.hypot(t[0] - w[0], t[1] - w[1])

    n = len(episodes)
    by_task = defaultdict(list)
    for ep in episodes:
        by_task[ep["task"]].append(ep)

    layouts = defaultdict(dict)
    for ep in episodes:
        layouts[ep["layout"]][ep["task"]] = ep
    full_pairs = {k: v for k, v in layouts.items() if {"red", "green"} <= v.keys()}
    pair_success = sum(all(v[c]["success"] for c in ("red", "green")) for v in full_pairs.values())
    # Prompt sensitivity: same scene, swapped prompt -> did the policy commit to a different physical cube?
    decided = [v for v in full_pairs.values() if v["red"]["chosen_color"] and v["green"]["chosen_color"]]
    sensitive = sum(v["red"]["chosen_color"] != v["green"]["chosen_color"] for v in decided)
    same_cube_both_prompts = Counter(v["red"]["chosen_color"] for v in decided if v["red"]["chosen_color"] == v["green"]["chosen_color"])

    def rate(items, key):
        return sum(bool(e.get(key)) for e in items) / len(items) if items else float("nan")

    def bias_table(key):
        out = {}
        for flag in (True, False):
            group = [e for e in episodes if e.get(key) is flag]
            out[str(flag)] = {"n": len(group), "success_rate": rate(group, "success")}
        return out

    # Default protocol cap is 2500 control steps @120 Hz; count success-zone entry within that window.
    default_cap_s = 2500 / 120.0
    for ep in episodes:
        t = ep["milestones"].get("success_zone")
        ep["success_within_default_cap"] = bool(ep.get("success")) and t is not None and t <= default_cap_s

    def timing(key):
        vals = sorted(e["milestones"][key] for e in episodes if key in e["milestones"])
        if not vals:
            return None
        return {"n": len(vals), "p25": vals[len(vals) // 4], "p50": vals[len(vals) // 2], "max": vals[-1]}

    def timing_vals(vals):
        vals = sorted(v for v in vals if isinstance(v, float) and not math.isnan(v) and not math.isinf(v))
        if not vals:
            return None
        return {"n": len(vals), "p25": vals[len(vals) // 4], "p50": vals[len(vals) // 2], "p75": vals[3 * len(vals) // 4]}

    def sep_table():
        out = {}
        for lo, hi in ((0.0, 0.06), (0.06, 0.09), (0.09, 0.15), (0.15, 1.0)):
            group = [e for e in episodes if lo <= e.get("cube_separation", -1) < hi]
            if group:
                out[f"{lo:.2f}-{hi:.2f}"] = {
                    "n": len(group),
                    "success_rate": rate(group, "success"),
                    "approached_wrong": sum(approached_cube(e) == "wrong" for e in group),
                    "wrong_cube_moved": sum("wrong_cube_moved" in e["milestones"] for e in group),
                }
        return out

    return {
        "episodes": n,
        "success_rate": rate(episodes, "success"),
        "success_rate_within_default_cap_20.8s": rate(episodes, "success_within_default_cap"),
        "milestone_time_s": {k: timing(k) for k in ("jaw_closing", "target_lifted", "target_near_bin", "success_zone")},
        "success_rate_by_task": {k: rate(v, "success") for k, v in by_task.items()},
        "n_by_task": {k: len(v) for k, v in by_task.items()},
        "full_pairs": len(full_pairs),
        "pair_success_rate": pair_success / len(full_pairs) if full_pairs else float("nan"),
        "prompt_sensitivity": {
            "decided_pairs": len(decided),
            "chose_different_cube": sensitive,
            "rate": sensitive / len(decided) if decided else float("nan"),
            "same_cube_regardless_of_prompt": dict(same_cube_both_prompts),
        },
        "categories": dict(Counter(e["category"] for e in episodes).most_common()),
        "categories_by_task": {k: dict(Counter(e["category"] for e in v)) for k, v in by_task.items()},
        "chosen_cube": dict(Counter(e["chosen"] for e in episodes)),
        "success_by_target_closer_to_base": bias_table("target_is_closer_to_base"),
        "success_by_target_is_left": bias_table("target_is_left"),
        "milestone_reach_rate": {
            key: sum(key in e["milestones"] for e in episodes) / n if n else float("nan")
            for key in MILESTONE_KEYS.values()
        },
        "approached_cube_at_first_close": dict(Counter(str(approached_cube(e)) for e in episodes)),
        "close_tcp_target_xy": {
            label: timing_vals([e.get("close_tcp_target_xy") for e in episodes if bool(e.get("success")) == flag])
            for label, flag in (("success", True), ("failure", False))
        },
        "min_tcp_target": {
            label: timing_vals([e.get("min_tcp_target") for e in episodes if bool(e.get("success")) == flag])
            for label, flag in (("success", True), ("failure", False))
        },
        "close_tcp_dz_signed": {
            label: timing_vals([e.get("close_tcp_dz") for e in episodes if bool(e.get("success")) == flag])
            for label, flag in (("success", True), ("failure", False))
        },
        "close_cycles": {
            label: dict(Counter(e.get("close_cycles") for e in episodes if bool(e.get("success")) == flag))
            for label, flag in (("success", True), ("failure", False))
        },
        "success_by_cube_separation": sep_table(),
        "median_saturations": sorted(e.get("saturations", 0) for e in episodes)[n // 2] if n else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or args.log.parent
    episodes = parse_log(args.log)
    summary = summarize(episodes)
    (out_dir / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
