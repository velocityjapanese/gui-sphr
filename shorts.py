"""
GuitarSpheric daily Shorts generator + scheduled uploader.

Takes the long-form video that the daily pipeline just rendered and cuts
short vertical edits from it, using the channel's branded 9:16 frame:

  - the instrument panel is the left half of the long-form stage
  - the cream paper score panel is the live score from the same long-form
  - both move (instrument video + panning score), so every Short is unique

Uploads each Short as a scheduled YouTube video (private + publishAt), so
YouTube publishes it automatically at the configured UTC slots.

Usage:
    python shorts.py --video output/HarpSpheric_15min_....mp4 --count 2
    python shorts.py --video ... --dry-run
"""
import os
import re
import sys
import json
import time
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output"
ASSETS_DIR = PROJECT_DIR / "assets" / "shorts"
FRAME_PNG = ASSETS_DIR / "frame.png"
STAGE_PNG = ASSETS_DIR / "stage.png"
BACKGROUND_PNG = ASSETS_DIR / "bg.png"
PUBLISHED_LOG = PROJECT_DIR / "published_shorts.json"

# ---------------------------------------------------------------------------
# Channel configuration
# ---------------------------------------------------------------------------
INSTRUMENT = "guitar"
INSTRUMENT_LABEL = "Guitar"
CHANNEL_NAME = "GuitarSpheric"

# Crop of the long-form stage (1920x1080) used for the instrument panel.
# x, y, w, h - keeps the full instrument and drops the channel logo.
STAGE_CROP = (80, 0, 940, 718)

# Shorts per day. 2 is the safe default; the user can set 3 per channel.
DEFAULT_COUNT = int(os.getenv("SHORTS_PER_DAY", "2"))

# UTC publish slots, in order. Scheduled via status.publishAt.
PUBLISH_SLOTS_UTC = [(12, 0), (15, 0), (18, 0), (21, 0)]
SCHEDULE_MIN_LEAD_MIN = 20

SHORT_SECONDS = 15
FPS = 30

TAGS = [
    "acoustic guitar",
    "relaxing guitar",
    "guitar and piano",
    "fingerstyle guitar",
    "calm music",
    "study music",
    "sleep music",
    "instrumental",
    "guitarspheric",
    "shorts",
    "ambient music",
    "original composition"
]

CREDIT = (
    "Original composition. Piano samples: Salamander Grand Piano V3 by "
    "Alexander Holm, CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/)."
)

SCORE_CROP = (960, 32, 900, 520)  # cream score card in the 16:9 render
SCORE_PANEL = (42, 1112, 996, 572)
STAGE_PANEL = (42, 322, 996, 736)
SCORE_SCALE = 1.00  # full score card height visible; the sheet scrolls itself


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ffmpeg():
    exe = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


def _ffprobe_duration(path):
    exe = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [exe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            text=True, timeout=60,
        ).strip()
        return float(out)
    except Exception:
        return None


def _hms_to_seconds(value):
    try:
        parts = [int(p) for p in str(value).strip().split(":")]
    except Exception:
        return None
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return None


def _clean_title(text):
    text = re.sub(r"\s+", " ", str(text or "")).strip(" -–—|·")
    return text


def pick_segments(duration, chapters, count):
    """Pick distinct, musically-safe offsets, preferring different chapters."""
    duration = float(duration or 0)
    if duration < SHORT_SECONDS + 8:
        return [1.0]

    starts = []
    for chapter in chapters or []:
        sec = _hms_to_seconds(chapter.get("time"))
        if sec is not None and 4 <= sec < duration - SHORT_SECONDS - 2:
            starts.append(sec)
    starts = sorted(set(starts))

    offsets = []
    if len(starts) >= count:
        # Spread across the piece instead of taking the first N chapters.
        idxs = []
        for i in range(count):
            idx = round(i * (len(starts) - 1) / max(1, count - 1))
            idxs.append(int(idx))
        for idx in idxs:
            off = starts[idx] + 6.0
            if off + SHORT_SECONDS <= duration - 1:
                offsets.append(round(off, 1))
    if len(offsets) < count:
        span = max(1.0, duration - SHORT_SECONDS - 8)
        for i in range(count):
            off = 8.0 + span * (i + 0.5) / count
            if all(abs(off - o) > 12 for o in offsets):
                offsets.append(round(off, 1))
    return offsets[:count]


def next_publish_slots(count, now=None):
    """Return the next `count` publishAt datetimes in UTC."""
    now = now or datetime.now(timezone.utc)
    slots = []
    day = now.date()
    for _ in range(8):
        for hour, minute in PUBLISH_SLOTS_UTC:
            slot = datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc)
            if slot > now + timedelta(minutes=SCHEDULE_MIN_LEAD_MIN):
                slots.append(slot)
                if len(slots) >= count:
                    return slots
        day = day + timedelta(days=1)
    return slots[:count]


def _section_title(chapters, offset):
    chosen = None
    for chapter in chapters or []:
        sec = _hms_to_seconds(chapter.get("time"))
        if sec is not None and sec <= offset + 0.5:
            chosen = chapter.get("title")
    return _clean_title(chosen) or ""


def _score_filter():
    sx, sy, sw, sh = SCORE_CROP
    px, py, pw, ph = SCORE_PANEL
    frames = SHORT_SECONDS * FPS
    # zoompan pans the oversized cream card inside the panel. (The crop
    # filter in this FFmpeg build has no per-frame eval, so zoompan is used.)
    return (
        f"[score_src]crop={sw}:{sh}:{sx}:{sy},"
        f"zoompan=z={SCORE_SCALE}:"
        f"x='(iw-iw/zoom)*on/{frames}*0.15':y='0':"
        f"d=1:s={pw}x{ph}:fps={FPS},"
        f"setsar=1[score]"
    )


def render_short(video_path, offset, out_path, dry_run=False):
    """Render one 1080x1920 Short from `offset` seconds of the long-form."""
    px, py, pw, ph = STAGE_PANEL
    qx, qy, qw, qh = SCORE_PANEL
    frames = SHORT_SECONDS * FPS
    sx, sy, sw, sh = SCORE_CROP
    ix, iy, iw, ih = STAGE_CROP
    inst_w = int(round(iw * ph / ih / 2.0) * 2)

    # The instrument is cut from the long-form *video*, not a still, so the
    # note badges, string glow and camera drift keep moving exactly as they
    # do in the long-form. delogo removes the small channel logo baked into
    # the long-form's top-left corner.
    filters = (
        f"[0:v]delogo=x=8:y=28:w=320:h=76,"
        f"crop={iw}:{ih}:{ix}:{iy},scale={inst_w}:{ph},"
        f"zoompan=z='1+0.03*on/{frames}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':"
        f"d=1:s={inst_w}x{ph}:fps={FPS},setsar=1[inst];"
        f"[0:v]crop={sw}:{sh}:{sx}:{sy},"
        f"zoompan=z={SCORE_SCALE}:x='(iw-iw/zoom)*on/{frames}*0.15':y='0':"
        f"d=1:s={qw}x{qh}:fps={FPS},setsar=1[score];"
        f"[1:v]scale=1080:1920,setsar=1[bg];"
        f"[bg][inst]overlay=x={px}+({pw}-w)/2:y={py}+({ph}-h)/2:shortest=1[t1];"
        f"[t1][score]overlay=x={qx}:y={qy}:shortest=1[t2];"
        f"[t2][2:v]overlay=0:0:shortest=1,format=yuv420p[v];"
        f"[0:a]afade=t=in:st=0:d=0.4,afade=t=out:st={SHORT_SECONDS - 0.6}:d=0.6[a]"
    )

    cmd = [
        _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{offset:.2f}", "-t", str(SHORT_SECONDS), "-i", str(video_path),
        "-loop", "1", "-i", str(BACKGROUND_PNG),
        "-loop", "1", "-i", str(FRAME_PNG),
        "-filter_complex", filters,
        "-map", "[v]", "-map", "[a]",
        "-r", str(FPS), "-t", str(SHORT_SECONDS),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", str(out_path),
    ]
    print(f"[shorts] Rendering {out_path.name} from {offset:.1f}s ...")
    if dry_run:
        print("[shorts] (dry run) filter:", filters[:220], "...")
    subprocess.run(cmd, check=True, timeout=900)
    return out_path


def _youtube_service():
    from publish_youtube import get_authenticated_service
    return get_authenticated_service()


def upload_short(video_path, title, description, tags, publish_at, publish_now=False):
    """Upload a Short scheduled to go public at `publish_at` (UTC)."""
    from googleapiclient.http import MediaFileUpload

    youtube = _youtube_service()
    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:4900],
            "tags": tags[:15],
            "categoryId": "10",
        },
        "status": {
            "privacyStatus": "public" if publish_now else "private",
            "selfDeclaredMadeForKids": False,
        },
    }
    if not publish_now:
        body["status"]["publishAt"] = publish_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    media = MediaFileUpload(str(video_path), chunksize=8 * 1024 * 1024,
                            resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    target = "public now" if publish_now else body["status"].get("publishAt")
    print(f"[shorts] Uploading: {title} -> {target}")
    response = None
    deadline = time.time() + 900
    while response is None:
        if time.time() > deadline:
            raise RuntimeError("Short upload stalled for 15 minutes")
        status, response = request.next_chunk(num_retries=5)
        if status:
            print(f"  --> {int(status.progress() * 100)}%")
    video_id = response.get("id")
    print(f"[shorts] Uploaded: https://youtu.be/{video_id} ({target})")
    return video_id


def _load_log():
    if PUBLISHED_LOG.exists():
        try:
            return json.loads(PUBLISHED_LOG.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_log(entries):
    existing = _load_log()
    existing.extend(entries)
    PUBLISHED_LOG.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_and_upload(video_path, longform_id=None, song_title="", chapters=None,
                        count=None, dry_run=False, publish_now=False):
    """Render + schedule `count` Shorts. Returns list of result dicts."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if not FRAME_PNG.exists() or not BACKGROUND_PNG.exists():
        raise FileNotFoundError("Missing assets/shorts/frame.png or bg.png")

    count = max(1, min(3, int(count or DEFAULT_COUNT)))
    duration = _ffprobe_duration(video_path) or 0
    offsets = pick_segments(duration, chapters, count)
    slots = next_publish_slots(len(offsets))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short_dir = OUTPUT_DIR / "shorts"
    short_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i, (offset, publish_at) in enumerate(zip(offsets, slots), start=1):
        section = _section_title(chapters, offset)
        label = f"{section} | {INSTRUMENT_LABEL}" if section else f"{INSTRUMENT_LABEL} | 15 seconds"
        title = f"{song_title + ' | ' if song_title else ''}{label} #Shorts"
        out_path = short_dir / f"{stamp}_{INSTRUMENT}_short{i}.mp4"

        desc_lines = [
            f"A 15-second moment from a 15-minute {INSTRUMENT} suite"
            + (f" - \"{song_title}\"." if song_title else "."),
            "",
        ]
        if longform_id:
            desc_lines += [f"Full suite: https://youtu.be/{longform_id}", ""]
        desc_lines += [CREDIT, "", f"#{INSTRUMENT_LABEL} #Shorts #RelaxingMusic #StudyMusic"]
        description = "\n".join(desc_lines)

        if dry_run:
            render_short(video_path, offset, out_path, dry_run=True)
            results.append({"title": title, "offset": offset, "publish_at": publish_at.isoformat(),
                            "video_id": None, "dry_run": True})
            continue

        try:
            render_short(video_path, offset, out_path)
            video_id = upload_short(out_path, title, description, TAGS, publish_at,
                                     publish_now=publish_now)
            results.append({
                "title": title,
                "offset": offset,
                "publish_at": publish_at.isoformat(),
                "video_id": video_id,
                "url": f"https://youtu.be/{video_id}",
                "longform_id": longform_id,
                "rendered": out_path.name,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as e:
            print(f"[shorts] ERROR for slot {i}: {e}")
            results.append({"title": title, "offset": offset,
                            "publish_at": publish_at.isoformat(), "error": str(e)[:400]})
        finally:
            # Keep disk use bounded in CI; the upload already has the file.
            try:
                if out_path.exists() and not os.getenv("KEEP_SHORTS_RENDERS"):
                    out_path.unlink()
            except Exception:
                pass

    if not dry_run:
        _save_log([r for r in results if r.get("video_id")])
    return results


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=f"{CHANNEL_NAME} daily Shorts")
    parser.add_argument("--video", required=True, help="Rendered long-form video")
    parser.add_argument("--longform-id", default=None, help="YouTube ID of the long-form")
    parser.add_argument("--song-title", default="")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--publish-now", action="store_true")
    args = parser.parse_args(argv)

    results = generate_and_upload(
        args.video, longform_id=args.longform_id, song_title=args.song_title,
        chapters=[], count=args.count, dry_run=args.dry_run,
        publish_now=args.publish_now,
    )
    print(json.dumps(results, indent=2))
    failed = [r for r in results if r.get("error")]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
