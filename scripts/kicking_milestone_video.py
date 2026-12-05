"""Make one chaptered H.264 film of the fixed 22 and official 40 at a training milestone."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import yaml

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import mujoco

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FPS = 1280, 720, 20
SAMPLE_HZ = 10
TILE_W, IMAGE_H, TILE_H, HEADER = 640, 284, 328, 64
BACKGROUND, INK, MUTED = "#121a20", "#eff4f3", "#b7c1c6"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
TITLE = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 30)
LABEL = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 19)
SMALL = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 17)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def writer(path):
    tmp = path.with_suffix(".partial.mp4")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "23", "-threads", "2", "-profile:v", "main", "-level:v", "3.1",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
        except BaseException:
            process.kill()
            raise
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Encoding failed for {path.name}")
    tmp.replace(path)


def capture(checkpoint, report, cache, kind, source):
    paths = ("shared/supermimic", "shared/q1-mujoco", "courses/pole-weaving", "3rdparty/SuperMimic/src")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(source/p) for p in paths),
               CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    helper = Path(__file__).with_name("kicking_video_traces.py")
    subprocess.run([sys.executable, str(helper), kind, str(checkpoint), str(report), str(cache)],
                   cwd=source, env=env, check=True)


def make_group(kind, rows, start, cache, model, data, renderer, camera, root_addr, ball_addr):
    label = "Verification" if kind == "verification" else "Course assessment"
    count = 22 if kind == "verification" else 40
    group_key = hashlib.sha256()
    clips = []
    for i, row in enumerate(rows, start + 1):
        with np.load(cache/f"{kind}-{row['seed']}.npz", allow_pickle=False) as src:
            times, poses = src["time"], src["qpos"]
            group_key.update(src["signature"].item().encode())
        end = row.get("termination", row.get("terminal_cause"))
        terminal = {"goal": "GOAL", "fall": "FALL", "out": "OUT", "timeout": "TIMEOUT",
                    "evaluation_horizon": "TIMEOUT"}.get(end, end.upper())
        clips.append(dict(number=i, seed=row["seed"], times=times, poses=poses, duration=float(times[-1]),
                          terminal=terminal, touch=row["first_touch_s"], last=None, picture=None))
    chunk = cache / f"{kind}-group-{start+1:02d}-{group_key.hexdigest()[:16]}.mp4"
    frames = math.ceil(max(x["duration"] for x in clips) * SAMPLE_HZ) + 1 + FPS
    if not chunk.exists():
        base = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        head = ImageDraw.Draw(base)
        head.text((22, 13), label, font=TITLE, fill=INK)
        head.text((WIDTH-22, 23), f"Runs {start+1}–{start+len(rows)} of {count}    ·    2× playback",
                  font=LABEL, fill=MUTED, anchor="rt")
        with writer(chunk) as stream:
            for index in range(frames):
                film = base.copy()
                draw = ImageDraw.Draw(film)
                for n, clip in enumerate(clips):
                    t = min(index/SAMPLE_HZ, clip["duration"])
                    pos = int(np.searchsorted(clip["times"], t+1e-8, side="right")-1)
                    if pos != clip["last"]:
                        pose = clip["poses"][pos]
                        data.qpos[:] = pose
                        mujoco.mj_forward(model, data)
                        robot, ball = pose[root_addr:root_addr+2], pose[ball_addr:ball_addr+2]
                        camera.lookat[:] = [*(.60*robot + .40*ball), .4]
                        camera.distance = min(16., 2.45 + 1.12*np.linalg.norm(ball-robot))
                        renderer.update_scene(data, camera=camera)
                        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                        clip["picture"] = Image.fromarray(renderer.render())
                        clip["last"] = pos
                    x, y = (n%2)*TILE_W, HEADER+(n//2)*TILE_H
                    film.paste(clip["picture"], (x,y))
                    finished = t >= clip["duration"]
                    status = (clip["terminal"] if finished else
                              "Ball touched" if clip["touch"] is not None and t >= clip["touch"] else "In play")
                    color = {"GOAL": "#95df99", "FALL": "#f3a08b", "OUT": "#f3ca85",
                             "TIMEOUT": "#f3ca85"}.get(status, INK)
                    draw.text((x+12,y+IMAGE_H+10), f"{clip['number']:02d}   Seed {clip['seed']}",
                              fill=INK, font=LABEL)
                    draw.text((x+TILE_W-12,y+IMAGE_H+10), f"{t:.1f} s    {status}", fill=color,
                              font=SMALL, anchor="rt")
                stream.write(film.tobytes())
    entries = [dict(episode=c["number"], seed=c["seed"], terminal=c["terminal"],
                    duration_s=c["duration"], first_touch_s=c["touch"]) for c in clips]
    return chunk, frames, entries


def make_video(run, number, assessment, grader, training, output):
    source = run/f"milestone-{number:04d}"
    checkpoint = source/"best.pt"
    training_record, report = read(source/"training.json"), read(assessment)
    fingerprint = sha(checkpoint)
    if (number < 1000 or number % 1000 or training_record["round"] != number or
            report["checkpoint"]["checkpoint_sha256"] != fingerprint or report["overall"]["episodes"] != 40):
        raise ValueError("The round or checkpoint does not match its completed 1,000-round assessment")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    fixed = saved["validation"]
    if len(fixed) != 22 or len(report["episodes"]) != 40:
        raise ValueError("Expected all 22 verification and 40 assessment episodes")
    output.mkdir(parents=True, exist_ok=True)
    cache = output/".cache"/f"v1-{fingerprint}"
    cache.mkdir(parents=True, exist_ok=True)
    video, manifest = output/f"milestone-{number}.mp4", output/f"milestone-{number}.json"
    source_id = hashlib.sha256(json.dumps([fixed, report["episodes"]], sort_keys=True).encode()).hexdigest()
    with (cache/"video.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.is_file() and video.is_file():
            old = read(manifest)
            if (old["checkpoint_sha256"] == fingerprint and old["source_reports_sha256"] == source_id and
                    old["video_sha256"] == sha(video)):
                return video
        for kind, home in (("verification", training), ("assessment", grader)):
            capture(checkpoint, assessment, cache, kind, home)
        cfg_dir = grader/"shared/supermimic/expert"
        cfg = yaml.safe_load((cfg_dir/"configs/Q1.yaml").read_text())
        model = mujoco.MjModel.from_xml_path(str(cfg_dir/cfg["asset"]["mujoco_file"]))
        root_addr, ball_addr = model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
        data = mujoco.MjData(model)
        model.vis.global_.offwidth, model.vis.global_.offheight = TILE_W, IMAGE_H
        model.vis.quality.offsamples = 0
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation = 88, -18
        files, sections, cursor = [], [], 2*FPS
        with mujoco.Renderer(model, height=IMAGE_H, width=TILE_W) as renderer:
            for kind, rows in (("verification", fixed), ("assessment", report["episodes"])):
                first, contents = cursor, []
                for start in range(0,len(rows),4):
                    part, length, entries = make_group(kind, rows[start:start+4], start, cache,
                                                        model, data, renderer, camera, root_addr, ball_addr)
                    files.append(part)
                    contents.append(dict(start_s=cursor/FPS, runs=entries))
                    cursor += length
                sections.append(dict(panel=kind, start_s=first/FPS, end_s=cursor/FPS, groups=contents))
        with TemporaryDirectory(dir=cache) as tmpdir:
            tmp = Path(tmpdir)
            title = Image.new("RGB", (WIDTH,HEIGHT), BACKGROUND)
            d = ImageDraw.Draw(title)
            d.text((64,216),f"Football kicking   /   Round {number:,}",fill=INK,font=TITLE)
            d.text((64,286),"22 verification starts    ·    40 course assessment starts",fill=MUTED,font=TITLE)
            d.text((64,354),f"Selected Actor round {saved['iteration']:,}    ·    Matched perturbed starts    ·    2× playback",
                   fill=MUTED,font=LABEL)
            intro = tmp/"intro.mp4"
            with writer(intro) as stream:
                for _ in range(2*FPS):
                    stream.write(title.tobytes())
            # Paths inside the concat list are relative and use generated filenames.
            playlist = tmp/"clips.txt"
            playlist.write_text("file 'intro.mp4'\n"+"".join(f"file '../{f.name}'\n" for f in files))
            metadata = tmp/"chapters.txt"
            chapters = [(0,2,"Milestone"),(sections[0]["start_s"], sections[0]["end_s"],"22-run verification"),
                        (sections[1]["start_s"], sections[1]["end_s"],"40-run course assessment")]
            metadata.write_text(";FFMETADATA1\n"+"".join(
                f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(a*1000)}\nEND={round(b*1000)}\ntitle={name}\n"
                for a,b,name in chapters))
            finished = tmp/"video.mp4"
            subprocess.run([FFMPEG, "-loglevel","error","-f","concat","-safe","0","-i",str(playlist),
                            "-i",str(metadata),"-map","0:v","-map_metadata","1","-map_chapters","1",
                            "-c:v","copy","-movflags","+faststart",str(finished)],check=True)
            subprocess.run([FFMPEG,"-loglevel","error","-xerror","-i",str(finished),"-map","0:v:0",
                            "-f","null","-"],check=True)
            record = dict(round=number,selected_actor_round=saved["iteration"],checkpoint_sha256=fingerprint,
                          source_reports_sha256=source_id,video_sha256=sha(finished),width=WIDTH,height=HEIGHT,
                          codec="H.264",pixel_format="yuv420p",playback_speed=2,fps=FPS,duration_s=cursor/FPS,
                          verification_upright_goals=training_record["panel"]["upright_goals"],
                          assessment_goals=report["overall"]["successes"],assessment_score=report["task_score_out_of_15"],
                          sections=sections)
            (tmp/"manifest.json").write_text(json.dumps(record,indent=2)+"\n")
            finished.replace(video)
            (tmp/"manifest.json").replace(manifest)
    return video


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--assessment", type=Path, required=True)
    parser.add_argument("--grader", type=Path, required=True)
    parser.add_argument("--training-source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(make_video(args.run.resolve(), args.round, args.assessment.resolve(), args.grader.resolve(),
                     args.training_source.resolve(), args.output.resolve()),flush=True)
