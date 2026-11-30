"""Portable H.264 recording from committed camera frames; never affects policy input."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from cap_policy.runtime.runtime_support import _write_json

DISPLAY_FRAME_SIZE = 1024
DISPLAY_JPEG_QUALITY = 95
VIDEO_CRF = 18


def ffmpeg_executable() -> str:
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError("视频编码需要 ffmpeg 或 imageio-ffmpeg") from exc


def concatenate_task_recording(task_dir: Path, segments: list[dict]) -> dict:
    """Join the committed successful attempts, in plan order, without re-encoding.

    Segments must come from the same task/camera recording format. Missing clips
    produce a media warning rather than a partial video or a changed task result.
    """
    info = {'available': False, 'status': 'unavailable', 'path': None,
            'fps': None, 'frame_count': 0, 'duration_s': 0.0, 'segments': []}
    temporary = task_dir / 'task-video.encoding.mp4'
    try:
        if not segments:
            raise ValueError('没有通过步骤的录像')
        for segment in segments:
            fps, count = segment['fps'], segment['frame_count']
            if (not isinstance(fps, (int, float)) or isinstance(fps, bool) or
                    not 0 < fps < 1000 or type(count) is not int or count < 2):
                raise ValueError('步骤录像的帧数或帧率无效')
            if info['fps'] is not None and info['fps'] != fps:
                raise ValueError('步骤录像的帧率不一致，无法拼接完整录像')
            if not Path(segment['video_path']).is_file():
                raise ValueError('缺少步骤录像，无法拼接完整录像')
            info['fps'] = fps
            duration = count / fps
            info['segments'].append({
                'step_id': segment['step_id'], 'run_id': segment['run_id'],
                'start_s': info['duration_s'], 'duration_s': duration,
                'frame_count': count})
            info['frame_count'] += count
            info['duration_s'] += duration
        task_dir.mkdir(parents=True, exist_ok=True)
        # Fixed relative names keep ffmpeg's concat file independent of path
        # spaces, quotes and user task names; the originals are left untouched.
        with tempfile.TemporaryDirectory(prefix='task-video-', dir=task_dir) as directory:
            directory = Path(directory)
            entries = []
            for index, segment in enumerate(segments):
                name = f'{index:06d}.mp4'
                (directory / name).symlink_to(Path(segment['video_path']).resolve())
                entries.append(f"file '{name}'")
            manifest = directory / 'concat.txt'
            manifest.write_text('\n'.join(entries) + '\n', encoding='utf-8')
            result = subprocess.run(
                [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                 '-f', 'concat', '-safe', '1', '-i', str(manifest), '-map', '0:v:0',
                 '-c:v', 'copy', '-an', '-movflags', '+faststart', str(temporary)],
                capture_output=True, text=True, timeout=30, check=False)
            if result.returncode != 0:
                raise RuntimeError(result.stderr[-1200:] or '总视频拼接失败')
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError('总视频拼接未产生有效文件')
        temporary.replace(task_dir / 'task-video.mp4')
        info.update(available=True, status='ready', path='task-video.mp4')
    except (OSError, RuntimeError, ValueError, KeyError, TypeError,
            subprocess.TimeoutExpired) as exc:
        info['reason'] = str(exc)
        temporary.unlink(missing_ok=True)
    _write_json(task_dir / 'task-video.json', info)
    return info


def encode_recording(run_dir: Path, frames: list[dict], fps: float = 20.0) -> dict:
    """Encode a finite, already-written frame sequence. Failure stays a media warning."""
    info = {"available": False, "status": "unavailable", "fps": fps,
            "frame_count": len(frames), "duration_s": len(frames) / fps, "path": None}
    if len(frames) < 2:
        return {**info, "reason": "没有足够的画面生成录像"}
    temporary = run_dir / "video.encoding.mp4"
    try:
        # Only the built-in adapter enables recording. Its frame ids are dense.
        expected = [f"frames/{index:06d}.jpg" for index in range(len(frames))]
        if [frame["path"] for frame in frames] != expected:
            raise ValueError("录像帧序列不连续")
        result = subprocess.run(
            [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
             "-framerate", str(fps), "-start_number", "0",
             "-i", str(run_dir / "frames" / "%06d.jpg"),
             "-frames:v", str(len(frames)), "-c:v", "libx264", "-preset", "veryfast",
             "-crf", str(VIDEO_CRF), "-pix_fmt", "yuv420p", "-threads", "2",
             "-movflags", "+faststart", str(temporary)],
            capture_output=True, text=True, timeout=25, check=False)
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-1200:] or "视频编码失败")
        temporary.replace(run_dir / "video.mp4")
        info.update(available=True, status="ready", path="video.mp4")
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        info["reason"] = str(exc)
        temporary.unlink(missing_ok=True)
    (run_dir / "video.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    return info


class StreamingRecording:
    """Feed every rendered RGB frame directly to H.264 without storing JPEGs."""

    def __init__(self, run_dir: Path, fps: float = 20.0):
        self.run_dir = run_dir
        self.fps = fps
        self.count = 0
        self.process = None
        self.error = None
        self.size = None
        self.temporary = run_dir / 'video.encoding.mp4'

    def add(self, frame) -> None:
        if self.error:
            return
        try:
            height, width, channels = frame.shape
            if channels != 3:
                raise ValueError('录像要求 RGB 三通道画面')
            if self.size is not None and self.size != (width, height):
                raise ValueError('同一段录像的画面尺寸不能变化')
            if self.process is None:
                self.size = (width, height)
                self.process = subprocess.Popen(
                    [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                     '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
                     '-framerate', str(self.fps), '-i', 'pipe:0', '-c:v', 'libx264',
                     '-preset', 'veryfast', '-crf', str(VIDEO_CRF), '-pix_fmt', 'yuv420p',
                     '-threads', '2', '-movflags', '+faststart', str(self.temporary)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.process.stdin.write(frame.tobytes())
            self.count += 1
        except (OSError, ValueError, BrokenPipeError) as exc:
            self.error = str(exc)

    def close(self) -> dict:
        info = {'available': False, 'status': 'unavailable', 'fps': self.fps,
                'frame_count': self.count, 'duration_s': self.count / self.fps, 'path': None}
        if self.size is not None:
            info.update(width=self.size[0], height=self.size[1])
        try:
            if self.process is not None:
                self.process.stdin.close()
                self.process.wait(timeout=25)
                if self.process.returncode != 0:
                    raise RuntimeError(f'视频编码器退出码 {self.process.returncode}')
            if self.error:
                raise RuntimeError(self.error)
            if self.count < 2:
                raise ValueError('没有足够的画面生成录像')
            self.temporary.replace(self.run_dir / 'video.mp4')
            info.update(available=True, status='ready', path='video.mp4')
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            info['reason'] = str(exc)
            if self.process is not None and self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.temporary.unlink(missing_ok=True)
        (self.run_dir / 'video.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
        return info
