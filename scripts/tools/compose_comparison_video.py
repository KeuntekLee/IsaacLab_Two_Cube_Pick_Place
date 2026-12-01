"""Put per-episode recordings of two runs side by side (same episode index = same layout and prompt).

Each episode pair is padded to the same length by holding the last frame, then pairs are concatenated.
Optionally also writes a downscaled, sped-up GIF for README embedding.

Usage:
  python scripts/tools/compose_comparison_video.py --left residual_rl/videos/gr00t_only \
    --right residual_rl/videos/residual_rl --episodes 1 10 --out docs/comparison.mp4 --gif docs/comparison.gif
"""

import argparse
import glob
import os
import subprocess
import tempfile

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def find_episode(directory: str, episode: int) -> str:
    matches = sorted(glob.glob(os.path.join(directory, f"ep{episode:03d}_*.mp4")))
    if not matches:
        raise FileNotFoundError(f"no ep{episode:03d}_*.mp4 in {directory}")
    return matches[0]


def video_meta(path: str) -> dict:
    reader = imageio_ffmpeg.read_frames(path)
    meta = next(reader)
    reader.close()
    return meta


def run(cmd: list[str]) -> None:
    subprocess.run([FFMPEG, "-v", "error", "-y", *cmd], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True, help="Directory of the left run's episode videos.")
    parser.add_argument("--right", required=True, help="Directory of the right run's episode videos.")
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    parser.add_argument("--out", required=True, help="Output MP4.")
    parser.add_argument("--hold", type=float, default=1.0, help="Seconds to hold the final frame of each pair.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Cut each pair after this many seconds.")
    parser.add_argument("--gif", default=None, help="Optional output GIF.")
    parser.add_argument("--gif-width", type=int, default=720, help="GIF width in pixels (both panels).")
    parser.add_argument("--gif-fps", type=int, default=10)
    parser.add_argument("--gif-speed", type=float, default=2.0, help="GIF playback speed-up.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for episode in args.episodes:
            left, right = find_episode(args.left, episode), find_episode(args.right, episode)
            meta_l, meta_r = video_meta(left), video_meta(right)
            length = max(float(meta_l["duration"]), float(meta_r["duration"])) + args.hold
            if args.max_seconds is not None:
                length = min(length, args.max_seconds)
            part = os.path.join(tmp, f"pair_{episode:03d}.mp4")
            # Hold each side's last frame until both have the same length; 8 px white gap between panels.
            graph = (
                f"[0:v]tpad=stop_mode=clone:stop_duration={length},trim=duration={length},setpts=PTS-STARTPTS,"
                f"pad=iw+8:ih:0:0:white[l];"
                f"[1:v]tpad=stop_mode=clone:stop_duration={length},trim=duration={length},setpts=PTS-STARTPTS[r];"
                f"[l][r]hstack=inputs=2[v]"
            )
            run(["-i", left, "-i", right, "-filter_complex", graph, "-map", "[v]", "-r", str(meta_l["fps"]),
                 "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", part])
            parts.append(part)
            print(f"[compose] ep{episode:03d}: {os.path.basename(left)} | {os.path.basename(right)} ({length:.1f} s)")
        listing = os.path.join(tmp, "parts.txt")
        with open(listing, "w") as f:
            f.writelines(f"file '{p}'\n" for p in parts)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        run(["-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", "-movflags", "+faststart", args.out])
        print(f"[compose] wrote {args.out}")

    if args.gif:
        speed = f"setpts=PTS/{args.gif_speed},fps={args.gif_fps},scale={args.gif_width}:-1:flags=lanczos"
        graph = f"[0:v]{speed},split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
        run(["-i", args.out, "-filter_complex", graph, "-loop", "0", args.gif])
        print(f"[compose] wrote {args.gif} ({os.path.getsize(args.gif) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
