"""把 --record=1 的实际渲染帧按处理墙钟编码成 H.264，不用数据集的名义帧率。"""
import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess
import statistics


def encode(root: Path, ffmpeg: str):
    with (root / "timing.csv").open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    times = [float(r["wall_s"]) for r in rows]
    if len(times) < 2 or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("缺少有效墙钟时间戳")
    ticks = [round(t * 1000) for t in times]
    if any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("时间戳必须递增到毫秒")
    # 首帧吸收启动开销，末帧停留一个典型帧间隔。每一张原始画面都进入视频。
    durations = [b - a for a, b in zip(ticks, ticks[1:])]
    durations.append(round(statistics.median(durations)))
    durations[0] += ticks[0]
    playlist = root / "frames.ffconcat"
    with playlist.open("w", encoding="ascii", newline="\n") as manifest:
        manifest.write("ffconcat version 1.0\n")
        for i, (row, duration) in enumerate(zip(rows, durations)):
            name = f"frames/{i:06d}.jpg"
            if int(row["frame"]) != i or not (root / name).is_file():
                raise ValueError(f"缺帧 {name}")
            manifest.write(f"file {name}\noption framerate 1000\nduration {duration/1000:.3f}\n")
        manifest.write(f"file {name}\noption framerate 1000\n")
    video = root / "slam.mp4"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-f", "concat",
                    "-safe", "0", "-i", str(playlist), "-fps_mode", "passthrough", "-enc_time_base", "1/1000",
                    "-x264-params", "fps=30/1", "-an",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt",
                    "yuv420p", "-video_track_timescale", "1000", "-movflags", "+faststart",
                    str(video)], check=True)
    print(f"{video}  frames={len(rows)}  processing_s={times[-1]:.3f}  "
          f"processing_fps={len(rows)/times[-1]:.2f}  expected_video_s={sum(durations)/1000:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if not args.ffmpeg:
        import imageio_ffmpeg
        args.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    encode(args.result, args.ffmpeg)
