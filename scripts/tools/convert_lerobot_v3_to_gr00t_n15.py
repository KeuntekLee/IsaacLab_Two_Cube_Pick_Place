#!/usr/bin/env python3

"""Convert a local LeRobot v3 dataset into the GR00T-N1.5 per-episode layout.

This converter is intentionally narrow: it targets locally generated LeRobot v3
datasets that store all low-dimensional data in chunk parquet files and all
videos as sequential mp4 frame streams. It writes a new dataset folder and never
modifies the source dataset.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd


DEFAULT_SOURCE = Path("/home/keuntek/IsaacLab/dataset/so101_two_cube_green_red_recovery_paired_10hz")
DEFAULT_TARGET = Path("/home/keuntek/IsaacLab/dataset/so101_two_cube_green_red_recovery_paired_10hz_gr00t")
LOW_DIM_COLUMNS = ["observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index"]
VIDEO_KEYS = ["observation.images.top", "observation.images.gripper"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Source LeRobot v3 dataset root.")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET, help="Output GR00T dataset root.")
    parser.add_argument("--overwrite", action="store_true", help="Delete target first if it already exists.")
    parser.add_argument("--video-codec", default="libsvtav1", help="Output video codec. Defaults to source codec.")
    parser.add_argument("--pix-fmt", default="yuv420p", help="Output video pixel format.")
    parser.add_argument("--crf", type=int, default=30, help="CRF for encoded mp4 outputs.")
    parser.add_argument(
        "--svtav1-preset",
        type=int,
        default=10,
        help="SVT-AV1 preset. Higher is faster; ignored for other codecs.",
    )
    parser.add_argument("--max-episodes", type=int, default=None, help="Convert only first N episodes for smoke tests.")
    parser.add_argument("--skip-videos", action="store_true", help="Only write metadata and parquet files.")
    return parser.parse_args()


def load_source_dataframe(source: Path) -> pd.DataFrame:
    data_files = sorted((source / "data").glob("chunk-*/*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files found under {source / 'data'}")
    dfs = [pd.read_parquet(path) for path in data_files]
    df = pd.concat(dfs, ignore_index=True)
    missing = [column for column in LOW_DIM_COLUMNS if column not in df.columns]
    if missing:
        raise KeyError(f"Missing required low-dimensional columns: {missing}")
    return df[LOW_DIM_COLUMNS].copy()


def load_tasks(source: Path) -> dict[int, str]:
    tasks_path = source / "meta/tasks.parquet"
    if not tasks_path.exists():
        raise FileNotFoundError(f"Expected LeRobot v3 tasks file at {tasks_path}")
    tasks_df = pd.read_parquet(tasks_path).reset_index(names="task")
    return {int(row.task_index): str(row.task) for row in tasks_df.itertuples(index=False)}


def make_modality_json() -> dict[str, Any]:
    return {
        "state": {
            "single_arm": {"start": 0, "end": 5},
            "gripper": {"start": 5, "end": 6},
        },
        "action": {
            "single_arm": {"start": 0, "end": 5},
            "gripper": {"start": 5, "end": 6},
        },
        "video": {
            "front": {"original_key": "observation.images.top"},
            "wrist": {"original_key": "observation.images.gripper"},
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }


def make_info_json(source: Path, df: pd.DataFrame, tasks: dict[int, str], fps: int) -> dict[str, Any]:
    source_info = json.loads((source / "meta/info.json").read_text())
    features = {}
    for column in LOW_DIM_COLUMNS:
        features[column] = source_info["features"][column]
    for video_key in VIDEO_KEYS:
        features[video_key] = source_info["features"][video_key]

    return {
        "codebase_version": "v2.0",
        "robot_type": source_info.get("robot_type"),
        "total_episodes": int(df["episode_index"].nunique()),
        "total_frames": int(len(df)),
        "total_tasks": int(len(tasks)),
        "chunks_size": 1000,
        "data_files_size_in_mb": source_info.get("data_files_size_in_mb", 100),
        "video_files_size_in_mb": source_info.get("video_files_size_in_mb", 200),
        "fps": int(fps),
        "splits": {"train": f"0:{int(df['episode_index'].nunique())}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def compute_stats(df: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    stats = {}
    for column in ["observation.state", "action"]:
        values = np.stack(df[column].to_numpy()).astype(np.float32)
        stats[column] = {
            "min": np.min(values, axis=0).tolist(),
            "max": np.max(values, axis=0).tolist(),
            "mean": np.mean(values, axis=0).tolist(),
            "std": np.std(values, axis=0).tolist(),
            "q01": np.quantile(values, 0.01, axis=0).tolist(),
            "q99": np.quantile(values, 0.99, axis=0).tolist(),
        }
    return stats


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def iter_video_frames(paths: list[Path]) -> Iterator[av.VideoFrame]:
    for path in paths:
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                yield frame


def make_video_options(codec: str, crf: int, svtav1_preset: int) -> dict[str, str]:
    if codec == "libsvtav1":
        return {"crf": str(crf), "preset": str(svtav1_preset)}
    if codec in {"libx264", "libx265", "h264", "hevc"}:
        return {"crf": str(crf)}
    return {}


def write_episode_video(
    path: Path,
    frames: list[av.VideoFrame],
    fps: int,
    codec: str,
    pix_fmt: str,
    crf: int,
    svtav1_preset: int,
) -> None:
    if not frames:
        raise ValueError(f"No frames to write for {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    first = frames[0]
    options = make_video_options(codec, crf, svtav1_preset)
    with av.open(str(path), "w") as output:
        stream = output.add_stream(codec, rate=fps, options=options)
        stream.width = first.width
        stream.height = first.height
        stream.pix_fmt = pix_fmt
        for frame in frames:
            rgb = frame.to_ndarray(format="rgb24")
            out_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(out_frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def write_parquets(target: Path, df: pd.DataFrame, tasks: dict[int, str]) -> list[dict[str, Any]]:
    episodes = []
    for episode_index, episode_df in df.groupby("episode_index", sort=True):
        episode_index = int(episode_index)
        chunk_index = episode_index // 1000
        episode_path = target / f"data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet"
        episode_path.parent.mkdir(parents=True, exist_ok=True)
        episode_df.to_parquet(episode_path, index=False)
        task_index = int(episode_df["task_index"].iloc[0])
        episodes.append(
            {
                "episode_index": episode_index,
                "tasks": [tasks[task_index]],
                "length": int(len(episode_df)),
            }
        )
    return episodes


def write_videos(source: Path, target: Path, df: pd.DataFrame, fps: int, args: argparse.Namespace) -> None:
    episode_lengths = [int(len(group)) for _, group in df.groupby("episode_index", sort=True)]
    episode_indices = [int(ep) for ep in sorted(df["episode_index"].unique())]

    for video_key in VIDEO_KEYS:
        source_paths = sorted((source / "videos" / video_key / "chunk-000").glob("file-*.mp4"))
        if not source_paths:
            raise FileNotFoundError(f"No source videos found for {video_key}")

        frame_iter = iter_video_frames(source_paths)
        written = 0
        for episode_index, length in zip(episode_indices, episode_lengths, strict=True):
            frames = []
            for _ in range(length):
                try:
                    frames.append(next(frame_iter))
                except StopIteration as exc:
                    raise RuntimeError(f"Video stream ended early for {video_key} at episode {episode_index}") from exc

            chunk_index = episode_index // 1000
            output_path = target / f"videos/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            write_episode_video(
                output_path,
                frames,
                fps=fps,
                codec=args.video_codec,
                pix_fmt=args.pix_fmt,
                crf=args.crf,
                svtav1_preset=args.svtav1_preset,
            )
            written += len(frames)
            if episode_index % 25 == 24 or episode_index == episode_indices[-1]:
                print(f"[video] {video_key}: wrote through episode {episode_index} ({written} frames)")

        if args.max_episodes is None:
            try:
                extra = next(frame_iter)
            except StopIteration:
                extra = None
            if extra is not None:
                raise RuntimeError(f"Unused frames remain after writing {video_key}")


def main() -> None:
    args = parse_args()
    source = args.source
    target = args.target

    if not source.exists():
        raise FileNotFoundError(f"Source dataset does not exist: {source}")
    if target.exists():
        if not args.overwrite:
            raise FileExistsError(f"Target already exists: {target}. Pass --overwrite to recreate it.")
        shutil.rmtree(target)
    target.mkdir(parents=True)

    df = load_source_dataframe(source)
    if args.max_episodes is not None:
        keep = sorted(df["episode_index"].unique())[: args.max_episodes]
        df = df[df["episode_index"].isin(keep)].copy()

    tasks = load_tasks(source)
    fps = int(json.loads((source / "meta/info.json").read_text())["fps"])

    print(f"[convert] source={source}")
    print(f"[convert] target={target}")
    print(f"[convert] episodes={df['episode_index'].nunique()} frames={len(df)} fps={fps}")

    write_json(target / "meta/modality.json", make_modality_json())
    write_json(target / "meta/info.json", make_info_json(source, df, tasks, fps))
    write_json(target / "meta/stats.json", compute_stats(df))
    write_jsonl(
        target / "meta/tasks.jsonl",
        [{"task_index": task_index, "task": task} for task_index, task in sorted(tasks.items())],
    )
    episodes = write_parquets(target, df, tasks)
    write_jsonl(target / "meta/episodes.jsonl", episodes)
    print(f"[parquet] wrote {len(episodes)} episode parquet files")

    if not args.skip_videos:
        write_videos(source, target, df, fps, args)

    print("[done] GR00T dataset conversion complete")


if __name__ == "__main__":
    main()
