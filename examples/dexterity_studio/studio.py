import asyncio
import base64
import hashlib
import io
import json
import math
import shutil
import socket
import subprocess
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fire
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image, ImageEnhance
from torch import Tensor, nn
from torch.distributions import Beta

from transfusion_pytorch import Modality, PrefilledContext, Transfusion, WelfordNormalizer

# constants

ACTION_DIM = 5
ACTION_LABELS = ('EE X (m)', 'EE Y (m)', 'EE Z (m)', 'Wrist Yaw (rad)', 'Gripper')
ACTION_LOW = np.array([-0.24, -0.15, 0.025, -1.57, 0.0], dtype = np.float32)
ACTION_HIGH = np.array([0.24, 0.18, 0.28, 1.57, 1.0], dtype = np.float32)
HOME_ACTION = np.array([0.0, -0.02, 0.22, 0.0, 1.0], dtype = np.float32)

DEFAULT_VIDEO_SIZE = (32, 32)
DEFAULT_NUM_FRAMES = 8
DEFAULT_CHUNK_LEN = 32
DEFAULT_TEXT_VOCAB = 128
TEMPORAL_PATCH = 2
VIDEO_PATCH_HW = 16
OBS_PATCH_HW = 16
VIDEO_PACK_DIM = 3 * TEMPORAL_PATCH * VIDEO_PATCH_HW * VIDEO_PATCH_HW
OBS_PACK_DIM = 3 * OBS_PATCH_HW * OBS_PATCH_HW

STAGE_SIZE = (560, 420)
STUDIO_HTML = Path(__file__).with_name('studio.html')
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.webm', '.mkv', '.avi', '.m4v', '.gif'}

OBJECT_NAMES = ('red_block', 'blue_block', 'green_puck')
ARM_JOINT_NAMES = ('base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch', 'wrist_yaw')
ARM_GEOM_PREFIXES = ('pedestal', 'turret', 'shoulder', 'upper', 'elbow', 'fore', 'wrist', 'palm', 'finger_')

TASK_NAMES = ('pick_red_to_tray', 'pick_blue_to_tray', 'stack_red_on_blue', 'push_green_to_pad')

PRESET_POSITIONS = {
    'canonical': dict(red_block = (-0.08, -0.05), blue_block = (0.03, -0.06), green_puck = (-0.15, -0.04)),
    'swapped':   dict(red_block = (0.04, -0.04),  blue_block = (-0.07, -0.07), green_puck = (-0.15, -0.02)),
}

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def clamp(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))

def select_best_device(preferred: str | None = None) -> torch.device:
    if exists(preferred):
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def sync_device(device: torch.device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()

def encode_ascii_prompt(text: str, max_len: int = 64) -> Tensor | None:
    text = (text or '').strip()
    if not text:
        return None
    return torch.tensor([min(max(ord(ch), 1), DEFAULT_TEXT_VOCAB - 1) for ch in text[:max_len]], dtype = torch.long)

def frames_to_video_tensor(frames: np.ndarray) -> Tensor:
    arr = np.asarray(frames, dtype = np.float32) / 127.5 - 1.
    return rearrange(torch.from_numpy(arr), 't h w c -> c t h w').contiguous()

def image_to_obs_tensor(frame: np.ndarray, target_size: tuple[int, int]) -> Tensor:
    tw, th = target_size
    if (frame.shape[1], frame.shape[0]) != (tw, th):
        frame = np.asarray(Image.fromarray(frame).resize((tw, th), Image.Resampling.BILINEAR), dtype = np.uint8)
    arr = frame.astype(np.float32) / 127.5 - 1.
    return rearrange(torch.from_numpy(arr), 'h w c -> c h w').contiguous()

def frame_to_jpeg_bytes(frame: np.ndarray, quality: int = 84) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format = 'JPEG', quality = quality)
    return buf.getvalue()

def jpeg_data_uri(frame: np.ndarray, quality: int = 84) -> str:
    return f'data:image/jpeg;base64,{base64.b64encode(frame_to_jpeg_bytes(frame, quality = quality)).decode("ascii")}'

def frames_to_data_uris(frames, preview_size: tuple[int, int] | None = (96, 72), quality: int = 80) -> list[str]:
    uris = []
    for frame in frames:
        img = Image.fromarray(frame)
        if exists(preview_size):
            resample = Image.Resampling.NEAREST if frame.shape[0] <= 64 else Image.Resampling.BILINEAR
            img = img.resize(preview_size, resample)
        uris.append(jpeg_data_uri(np.asarray(img, dtype = np.uint8), quality = quality))
    return uris

# video I/O & library

@dataclass
class VideoEditSpec:
    video_id: str
    start_sec: float = 0.
    end_sec: float | None = None
    num_frames: int = 8
    crop_x: float = 0.
    crop_y: float = 0.
    crop_w: float = 1.
    crop_h: float = 1.
    flip_h: bool = False
    reverse: bool = False
    brightness: float = 1.
    contrast: float = 1.
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'VideoEditSpec':
        return cls(
            video_id = str(d['video_id']),
            start_sec = max(0., float(d.get('start_sec', 0.))),
            end_sec = float(d['end_sec']) if exists(d.get('end_sec')) else None,
            num_frames = int(clamp(float(d.get('num_frames', 8)), 2, 32)),
            crop_x = clamp(float(d.get('crop_x', 0.)), 0., 0.95),
            crop_y = clamp(float(d.get('crop_y', 0.)), 0., 0.95),
            crop_w = clamp(float(d.get('crop_w', 1.)), 0.05, 1.),
            crop_h = clamp(float(d.get('crop_h', 1.)), 0.05, 1.),
            flip_h = bool(d.get('flip_h', False)),
            reverse = bool(d.get('reverse', False)),
            brightness = clamp(float(d.get('brightness', 1.)), 0.4, 1.8),
            contrast = clamp(float(d.get('contrast', 1.)), 0.4, 1.8),
            enabled = bool(d.get('enabled', True)),
        )

def decode_video_frames(path: Path) -> tuple[list[np.ndarray], float]:
    reader = imageio.get_reader(str(path))
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get('fps', 15.)) or 15.
        frames = [np.asarray(f, dtype = np.uint8)[..., :3] for f in reader]
        return frames or [np.zeros((64, 64, 3), dtype = np.uint8)], fps
    finally:
        reader.close()

def extract_edited_frames(
    path: Path,
    spec: VideoEditSpec,
    target_size: tuple[int, int] = DEFAULT_VIDEO_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    frames, fps = decode_video_frames(path)
    n_total = len(frames)
    duration = n_total / max(fps, 1.)

    start_sec = clamp(spec.start_sec, 0., max(0., duration - 0.04))
    end_sec = duration if not exists(spec.end_sec) else clamp(spec.end_sec, start_sec + 0.04, duration)
    i0 = int(clamp(math.floor(start_sec * fps), 0, n_total - 1))
    i1 = int(clamp(math.ceil(end_sec * fps), i0 + 1, n_total))

    trimmed = list(reversed(frames[i0:i1])) if spec.reverse else frames[i0:i1]
    indices = np.linspace(0, max(0, len(trimmed) - 1), spec.num_frames).round().astype(np.int32)

    out = []
    for idx in indices:
        frame = trimmed[int(idx)]
        h, w = frame.shape[:2]
        x0, y0 = int(round(spec.crop_x * w)), int(round(spec.crop_y * h))
        x1 = max(x0 + 4, min(w, int(round(min(1., spec.crop_x + spec.crop_w) * w))))
        y1 = max(y0 + 4, min(h, int(round(min(1., spec.crop_y + spec.crop_h) * h))))
        img = Image.fromarray(frame[y0:y1, x0:x1])
        if spec.flip_h:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if abs(spec.brightness - 1.) > 1e-3:
            img = ImageEnhance.Brightness(img).enhance(spec.brightness)
        if abs(spec.contrast - 1.) > 1e-3:
            img = ImageEnhance.Contrast(img).enhance(spec.contrast)
        if exists(target_size):
            img = img.resize(target_size, Image.Resampling.BILINEAR)
        out.append(np.asarray(img, dtype = np.uint8))

    arr = np.stack(out, axis = 0)
    return arr, dict(
        source_frames = n_total,
        trimmed_frames = len(trimmed),
        sampled_frames = int(arr.shape[0]),
        start_sec = round(start_sec, 3),
        end_sec = round(end_sec, 3),
        fps = round(fps, 2),
    )

def save_frames_as_mp4(frames, out_path: Path, fps: int = 16) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    arr = np.asarray(frames, dtype = np.uint8)
    _, h, w, _ = arr.shape
    eh, ew = h - (h % 2), w - (w % 2)
    arr = np.ascontiguousarray(arr[:, :eh, :ew, :])

    ffmpeg = shutil.which('ffmpeg')
    if exists(ffmpeg):
        cmd = [
            ffmpeg, '-y', '-v', 'error', '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', f'{ew}x{eh}', '-pix_fmt', 'rgb24', '-r', str(fps), '-i', '-',
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '21',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin = subprocess.PIPE, stdout = subprocess.DEVNULL, stderr = subprocess.PIPE)
        _, stderr = proc.communicate(arr.tobytes(), timeout = 30)
        if proc.returncode == 0:
            return out_path
        raise RuntimeError(f'ffmpeg encode failed: {stderr.decode("utf-8", errors = "ignore")}')

    imageio.mimsave(str(out_path), list(arr), fps = fps)
    return out_path

class VideoLibrary:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder).expanduser().resolve()
        self.folder.mkdir(parents = True, exist_ok = True)
        self._meta: dict[str, tuple[float, dict[str, Any]]] = {}
        self._paths: dict[str, Path] = {}
        self._thumbs: dict[tuple[str, float], bytes] = {}
        self._strips: dict[tuple[str, float, int], list[str]] = {}
        self.refresh()

    def set_folder(self, folder: str | Path) -> list[dict[str, Any]]:
        new_path = Path(folder).expanduser().resolve()
        if not new_path.is_dir():
            raise FileNotFoundError(f'folder not found: {new_path}')
        self.folder = new_path
        self._meta.clear()
        self._paths.clear()
        self._thumbs.clear()
        self._strips.clear()
        return self.refresh()

    def _vid_id(self, path: Path) -> str:
        rel = str(path.relative_to(self.folder))
        return f'vid_{hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]}'

    def refresh(self) -> list[dict[str, Any]]:
        items, seen = [], set()
        for path in sorted(self.folder.iterdir()):
            if not path.is_file() or path.name.startswith('.') or path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            vid = self._vid_id(path)
            seen.add(vid)
            self._paths[vid] = path
            st = path.stat()
            cached = self._meta.get(vid)
            if exists(cached) and cached[0] == st.st_mtime:
                items.append(cached[1])
                continue
            frames, fps = decode_video_frames(path)
            h, w = frames[0].shape[:2]
            meta = dict(
                id = vid, filename = path.name, duration = round(len(frames) / max(fps, 1.), 3),
                fps = round(fps, 2), width = w, height = h, frame_count = len(frames),
            )
            self._meta[vid] = (st.st_mtime, meta)
            items.append(meta)

        for stale in list(self._paths):
            if stale not in seen:
                self._paths.pop(stale, None)
                self._meta.pop(stale, None)
        return items

    def get_path(self, vid: str) -> Path:
        if vid not in self._paths:
            self.refresh()
        if vid not in self._paths:
            raise KeyError(vid)
        return self._paths[vid]

    def get_meta(self, vid: str) -> dict[str, Any]:
        self.get_path(vid)
        return self._meta[vid][1]

    def get_thumbnail(self, vid: str, width: int = 240) -> bytes:
        path = self.get_path(vid)
        key = (vid, path.stat().st_mtime)
        if key not in self._thumbs:
            frames, _ = decode_video_frames(path)
            img = Image.fromarray(frames[len(frames) // 2])
            h = max(1, int(round(width * img.height / max(img.width, 1))))
            self._thumbs[key] = frame_to_jpeg_bytes(np.asarray(img.resize((width, h), Image.Resampling.BILINEAR)), quality = 82)
        return self._thumbs[key]

    def get_filmstrip(self, vid: str, count: int = 10) -> list[str]:
        path = self.get_path(vid)
        key = (vid, path.stat().st_mtime, count)
        if key not in self._strips:
            frames, _ = decode_video_frames(path)
            idx = np.linspace(0, max(0, len(frames) - 1), count).round().astype(np.int32)
            self._strips[key] = frames_to_data_uris([frames[int(i)] for i in idx], preview_size = (96, 60), quality = 72)
        return self._strips[key]

    def save_uploaded(self, filename: str, content: bytes) -> dict[str, Any]:
        safe = Path(filename).name
        if not safe or Path(safe).suffix.lower() not in VIDEO_EXTENSIONS:
            safe = f'{safe or "uploaded"}.mp4'
        dest = self.folder / safe
        stem, suffix, n = dest.stem, dest.suffix, 1
        while dest.exists():
            dest = self.folder / f'{stem}_{n}{suffix}'
            n += 1
        dest.write_bytes(content)
        self.refresh()
        return self.get_meta(self._vid_id(dest))

# MuJoCo tabletop robot environment

MJCF_XML = """
<mujoco model="transfusion_tabletop_dexterity">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="6"/>
  <visual>
    <global offwidth="960" offheight="720"/>
    <headlight diffuse="0.52 0.54 0.58" ambient="0.28 0.30 0.34" specular="0.25 0.25 0.25"/>
    <rgba haze="0.06 0.08 0.11 1"/>
    <quality shadowsize="2048"/>
    <map force="0.1" znear="0.01" zfar="8.0"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.14 0.16 0.20" rgb2="0.17 0.19 0.24" mark="edge" markrgb="0.24 0.28 0.35"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 5" texuniform="true" reflectance="0.08" roughness="0.65"/>
    <material name="floor_mat" rgba="0.05 0.06 0.08 1" roughness="0.9"/>
    <material name="arm_dark" rgba="0.16 0.18 0.22 1" metallic="0.6" roughness="0.32"/>
    <material name="arm_silver" rgba="0.72 0.75 0.80 1" metallic="0.7" roughness="0.26"/>
    <material name="arm_accent" rgba="0.96 0.58 0.16 1" metallic="0.3" roughness="0.35"/>
    <material name="rubber_pad" rgba="0.09 0.10 0.12 1" roughness="0.95"/>
    <material name="red_mat" rgba="0.92 0.24 0.24 1" roughness="0.32" specular="0.35"/>
    <material name="blue_mat" rgba="0.22 0.52 0.96 1" roughness="0.32" specular="0.35"/>
    <material name="green_mat" rgba="0.16 0.86 0.46 1" roughness="0.35" specular="0.3"/>
    <material name="tray_mat" rgba="0.24 0.28 0.36 1" roughness="0.45"/>
    <material name="tray_rim_mat" rgba="0.22 0.78 0.92 1" roughness="0.3"/>
    <material name="pad_mat" rgba="0.76 0.54 0.14 1" roughness="0.45"/>
    <material name="pad_rim_mat" rgba="0.98 0.78 0.24 1" roughness="0.3"/>
    <material name="hand_proxy_mat" rgba="0.95 0.78 0.64 0.92" roughness="0.45"/>
    <material name="hand_cuff_mat" rgba="0.96 0.58 0.16 0.95" roughness="0.35"/>
  </asset>
  <default>
    <geom condim="4" friction="1.4 0.04 0.01" solref="0.008 1" solimp="0.95 0.99 0.001"/>
    <joint damping="1.8" armature="0.04"/>
  </default>
  <worldbody>
    <light name="key_light" pos="0.45 -0.65 1.35" dir="-0.3 0.45 -1.0" diffuse="0.95 0.94 0.92" specular="0.4 0.4 0.4" castshadow="true"/>
    <light name="fill_light" pos="-0.6 0.4 1.1" dir="0.45 -0.3 -1.0" diffuse="0.35 0.42 0.55" specular="0.15 0.15 0.15" castshadow="false"/>
    <geom name="floor" type="plane" size="2.5 2.5 0.05" pos="0 0 -0.06" material="floor_mat"/>
    <geom name="table_top" type="box" size="0.40 0.30 0.03" pos="0 0.02 -0.03" material="table_mat" friction="0.9 0.02 0.005"/>
    <geom name="table_trim_f" type="box" size="0.402 0.005 0.031" pos="0 -0.28 -0.03" material="arm_dark"/>
    <geom name="table_trim_b" type="box" size="0.402 0.005 0.031" pos="0 0.32 -0.03" material="arm_dark"/>
    <camera name="overview" pos="0.02 -0.72 0.54" xyaxes="1 0 0 0 0.58 0.81" fovy="47"/>
    <camera name="front" pos="0.0 -0.68 0.34" xyaxes="1 0 0 0 0.38 0.92" fovy="48"/>
    <camera name="top" pos="0.0 0.04 0.72" xyaxes="1 0 0 0 1 0" fovy="48"/>
    <camera name="side" pos="0.70 0.02 0.38" xyaxes="0 1 0 -0.45 0 0.89" fovy="48"/>
    <body name="target_tray" pos="0.17 0.08 0.0">
      <geom name="tray_base" type="box" size="0.068 0.068 0.004" pos="0 0 0.004" material="tray_mat" friction="1.2 0.02 0.005"/>
      <geom name="tray_w1" type="box" size="0.070 0.005 0.014" pos="0 0.068 0.014" material="tray_rim_mat"/>
      <geom name="tray_w2" type="box" size="0.070 0.005 0.014" pos="0 -0.068 0.014" material="tray_rim_mat"/>
      <geom name="tray_w3" type="box" size="0.005 0.068 0.014" pos="0.068 0 0.014" material="tray_rim_mat"/>
      <geom name="tray_w4" type="box" size="0.005 0.068 0.014" pos="-0.068 0 0.014" material="tray_rim_mat"/>
    </body>
    <body name="green_pad" pos="-0.16 0.11 0.001">
      <geom name="pad_geom" type="cylinder" size="0.058 0.002" material="pad_mat" contype="0" conaffinity="0"/>
      <geom name="pad_ring" type="cylinder" size="0.063 0.001" pos="0 0 -0.0005" material="pad_rim_mat" contype="0" conaffinity="0"/>
    </body>
    <body name="arm_base" pos="0.0 0.28 0.0">
      <geom name="pedestal" type="cylinder" size="0.056 0.040" pos="0 0 0.040" material="arm_dark"/>
      <geom name="pedestal_ring" type="cylinder" size="0.058 0.006" pos="0 0 0.078" material="arm_accent"/>
      <body name="turret" pos="0 0 0.085">
        <joint name="base_yaw" type="hinge" axis="0 0 1" range="-2.6 2.6"/>
        <inertial pos="0 0 0.03" mass="1.0" diaginertia="0.005 0.005 0.005"/>
        <geom name="turret_hub" type="cylinder" size="0.042 0.034" pos="0 0 0.034" material="arm_silver"/>
        <geom name="shoulder_clevis" type="box" size="0.034 0.030 0.028" pos="0 0 0.075" material="arm_dark"/>
        <body name="upper_arm" pos="0 0 0.090">
          <joint name="shoulder_pitch" type="hinge" axis="1 0 0" range="-2.3 2.3"/>
          <inertial pos="0 0 0.125" mass="0.8" diaginertia="0.004 0.004 0.002"/>
          <geom name="shoulder_cap" type="cylinder" size="0.030 0.034" euler="0 1.5708 0" material="arm_accent"/>
          <geom name="upper_link" type="capsule" fromto="0 0 0.02 0 0 0.25" size="0.024" material="arm_silver"/>
          <body name="forearm" pos="0 0 0.26">
            <joint name="elbow_pitch" type="hinge" axis="1 0 0" range="-2.7 2.7"/>
            <inertial pos="0 0 0.12" mass="0.6" diaginertia="0.003 0.003 0.001"/>
            <geom name="elbow_cap" type="cylinder" size="0.025 0.028" euler="0 1.5708 0" material="arm_dark"/>
            <geom name="fore_link" type="capsule" fromto="0 0 0.015 0 0 0.24" size="0.019" material="arm_silver"/>
            <body name="wrist_link" pos="0 0 0.25">
              <joint name="wrist_pitch" type="hinge" axis="1 0 0" range="-2.8 2.8"/>
              <inertial pos="0 0 0.03" mass="0.3" diaginertia="0.001 0.001 0.001"/>
              <geom name="wrist_cap" type="cylinder" size="0.020 0.022" euler="0 1.5708 0" material="arm_accent"/>
              <geom name="wrist_neck" type="cylinder" size="0.016 0.024" pos="0 0 0.024" material="arm_dark"/>
              <body name="gripper_base" pos="0 0 0.052">
                <joint name="wrist_yaw" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
                <inertial pos="0 0 0.02" mass="0.25" diaginertia="0.0005 0.0005 0.0005"/>
                <geom name="palm" type="box" size="0.044 0.015 0.012" pos="0 0 0.012" material="arm_dark"/>
                <geom name="palm_bar" type="box" size="0.046 0.006 0.005" pos="0 0 0.024" material="arm_accent"/>
                <camera name="wrist" pos="0 -0.055 -0.008" xyaxes="1 0 0 0 -0.92 0.39" fovy="66"/>
                <site name="pinch_site" pos="0 0 0.070" size="0.006" rgba="1 0.6 0.1 0.0"/>
                <body name="finger_left_body" pos="-0.008 0 0.026">
                  <joint name="finger_left" type="slide" axis="-1 0 0" range="0.0 0.034" damping="0.6" armature="0.01"/>
                  <inertial pos="0 0 0.022" mass="0.05" diaginertia="0.00005 0.00005 0.00005"/>
                  <geom name="finger_l_stem" type="box" size="0.006 0.010 0.024" pos="-0.006 0 0.024" material="arm_silver" friction="1.8 0.05 0.01"/>
                  <geom name="finger_l_pad" type="box" size="0.0035 0.011 0.016" pos="0.001 0 0.040" material="rubber_pad" friction="2.2 0.06 0.02"/>
                </body>
                <body name="finger_right_body" pos="0.008 0 0.026">
                  <joint name="finger_right" type="slide" axis="1 0 0" range="0.0 0.034" damping="0.6" armature="0.01"/>
                  <inertial pos="0 0 0.022" mass="0.05" diaginertia="0.00005 0.00005 0.00005"/>
                  <geom name="finger_r_stem" type="box" size="0.006 0.010 0.024" pos="0.006 0 0.024" material="arm_silver" friction="1.8 0.05 0.01"/>
                  <geom name="finger_r_pad" type="box" size="0.0035 0.011 0.016" pos="-0.001 0 0.040" material="rubber_pad" friction="2.2 0.06 0.02"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="human_hand_proxy" mocap="true" pos="0 0 2.0">
      <geom name="hand_wrist_cuff" type="cylinder" size="0.022 0.020" pos="0 0 0.08" material="hand_cuff_mat" contype="0" conaffinity="0"/>
      <geom name="hand_palm" type="box" size="0.030 0.016 0.024" pos="0 0 0.045" material="hand_proxy_mat" contype="0" conaffinity="0"/>
      <geom name="hand_thumb" type="capsule" fromto="-0.022 0 0.030 -0.026 0 0.002" size="0.009" material="hand_proxy_mat" contype="0" conaffinity="0"/>
      <geom name="hand_index" type="capsule" fromto="0.022 0 0.030 0.026 0 0.002" size="0.009" material="hand_proxy_mat" contype="0" conaffinity="0"/>
    </body>
    <body name="red_block" pos="-0.09 -0.05 0.024">
      <freejoint name="red_block_jnt"/>
      <geom name="red_block_geom" type="box" size="0.022 0.022 0.022" mass="0.045" material="red_mat" friction="1.6 0.05 0.015"/>
    </body>
    <body name="blue_block" pos="0.02 -0.06 0.024">
      <freejoint name="blue_block_jnt"/>
      <geom name="blue_block_geom" type="box" size="0.022 0.022 0.022" mass="0.045" material="blue_mat" friction="1.6 0.05 0.015"/>
    </body>
    <body name="green_puck" pos="-0.14 -0.06 0.019">
      <freejoint name="green_puck_jnt"/>
      <geom name="green_puck_geom" type="cylinder" size="0.028 0.018" mass="0.040" material="green_mat" friction="0.7 0.02 0.005"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_base_yaw" joint="base_yaw" kp="180" kv="24" forcerange="-80 80"/>
    <position name="act_shoulder" joint="shoulder_pitch" kp="220" kv="28" forcerange="-80 80"/>
    <position name="act_elbow" joint="elbow_pitch" kp="200" kv="24" forcerange="-70 70"/>
    <position name="act_wrist_pitch" joint="wrist_pitch" kp="140" kv="16" forcerange="-45 45"/>
    <position name="act_wrist_yaw" joint="wrist_yaw" kp="80" kv="10" forcerange="-30 30"/>
    <position name="act_finger_l" joint="finger_left" kp="95" kv="12" forcerange="-28 28"/>
    <position name="act_finger_r" joint="finger_right" kp="95" kv="12" forcerange="-28 28"/>
  </actuator>
</mujoco>
"""

class TabletopArmEnv:
    action_dim = ACTION_DIM
    action_labels = ACTION_LABELS
    cameras = ('overview', 'front', 'top', 'side', 'wrist')

    def __init__(self, substeps: int = 12, default_render_size: tuple[int, int] = (480, 360)):
        import mujoco

        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_string(MJCF_XML)
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self.substeps = substeps
        self.default_render_size = default_render_size
        self._renderers: dict[tuple[int, int], Any] = {}

        mj_id = lambda kind, name: mujoco.mj_name2id(self.model, kind, name)
        self._pinch_site_id = mj_id(mujoco.mjtObj.mjOBJ_SITE, 'pinch_site')
        self._hand_mocap_id = self.model.body_mocapid[mj_id(mujoco.mjtObj.mjOBJ_BODY, 'human_hand_proxy')]
        self._arm_orig_rgba = {
            gid: self.model.geom_rgba[gid].copy()
            for gid in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or '').startswith(ARM_GEOM_PREFIXES)
        }
        arm_jnts = [mj_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINT_NAMES]
        self._arm_qpos_idx = np.array([self.model.jnt_qposadr[j] for j in arm_jnts], dtype = np.int32)
        self._arm_dof_idx = np.array([self.model.jnt_dofadr[j] for j in arm_jnts], dtype = np.int32)
        self._obj_qpos_idx = {n: self.model.jnt_qposadr[mj_id(mujoco.mjtObj.mjOBJ_JOINT, f'{n}_jnt')] for n in OBJECT_NAMES}
        self._obj_body_ids = {n: mj_id(mujoco.mjtObj.mjOBJ_BODY, n) for n in OBJECT_NAMES}

        self._tray_pos = np.array([0.17, 0.08, 0.015], dtype = np.float32)
        self._pad_pos = np.array([-0.16, 0.11, 0.015], dtype = np.float32)
        self.step_count = 0
        self.last_action = HOME_ACTION.copy()
        self._human_proxy_mode = False
        self.reset(preset = 'canonical')

    def set_human_proxy_mode(self, enabled: bool):
        self._human_proxy_mode = enabled
        for gid, orig in self._arm_orig_rgba.items():
            self.model.geom_rgba[gid] = orig
            if enabled:
                self.model.geom_rgba[gid, 3] = 0.
        if not enabled:
            self.data.mocap_pos[self._hand_mocap_id] = np.array([0., 0., 2.5])

    def _sync_human_proxy(self):
        if not self._human_proxy_mode:
            return
        self.data.mocap_pos[self._hand_mocap_id] = self.data.site_xpos[self._pinch_site_id].copy()
        yaw = float(self.last_action[3])
        self.data.mocap_quat[self._hand_mocap_id] = np.array([math.cos(yaw * 0.5), 0., 0., math.sin(yaw * 0.5)])
        self._mujoco.mj_forward(self.model, self.data)

    def _solve_ik(self, target_xyz: np.ndarray, target_yaw: float, iters: int = 18) -> np.ndarray:
        mj = self._mujoco
        tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        dx, dy, dz = tx, ty - 0.28, (tz + 0.122) - 0.175
        base_yaw = math.atan2(-dx, -dy)
        r = math.hypot(dx, dy)
        l1, l2 = 0.26, 0.25
        dist = min(max(math.hypot(r, dz), 0.06), l1 + l2 - 0.008)
        elbow = math.acos(float(np.clip((dist * dist - l1 * l1 - l2 * l2) / (2. * l1 * l2), -1., 1.)))
        shoulder = math.atan2(r, dz) - math.atan2(l2 * math.sin(elbow), l1 + l2 * math.cos(elbow))
        q_lo, q_hi = self.model.jnt_range[:5, 0], self.model.jnt_range[:5, 1]
        q = np.clip(np.array([base_yaw, shoulder, elbow, math.pi - (shoulder + elbow), target_yaw + base_yaw]), q_lo, q_hi)

        ik = self._ik_data
        ik.qpos[:] = self.data.qpos[:]
        ik.qpos[self._arm_qpos_idx] = q
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        target_vec, down_vec = np.array([tx, ty, tz]), np.array([0., 0., -1.])

        for _ in range(iters):
            mj.mj_kinematics(self.model, ik)
            mj.mj_comPos(self.model, ik)
            err_p = target_vec - ik.site_xpos[self._pinch_site_id]
            err_down = np.cross(ik.site_xmat[self._pinch_site_id].reshape(3, 3)[:, 2], down_vec)
            if np.linalg.norm(err_p) < 1e-4 and np.linalg.norm(err_down) < 1e-3:
                break
            mj.mj_jacSite(self.model, ik, jacp, jacr, self._pinch_site_id)
            J = np.vstack([jacp[:, self._arm_dof_idx[:4]], 0.15 * jacr[:2, self._arm_dof_idx[:4]]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(J.shape[0]), np.concatenate([err_p, 0.15 * err_down[:2]]))
            q[:4] = np.clip(q[:4] + 0.75 * dq, q_lo[:4], q_hi[:4])
            q[4] = np.clip(target_yaw + q[0], q_lo[4], q_hi[4])
            ik.qpos[self._arm_qpos_idx] = q
        return q

    def reset(self, seed: int | None = None, preset: str | None = None) -> dict[str, Any]:
        mj, rng = self._mujoco, np.random.default_rng(seed)
        mj.mj_resetData(self.model, self.data)
        self.step_count = 0

        layout = PRESET_POSITIONS.get(preset)
        if exists(layout):
            red_xy, blue_xy, green_xy = (np.array(layout[k], dtype = np.float64) for k in OBJECT_NAMES)
        else:
            for _ in range(60):
                red_xy = np.array([rng.uniform(-0.11, 0.06), rng.uniform(-0.10, 0.02)])
                blue_xy = np.array([rng.uniform(-0.11, 0.07), rng.uniform(-0.10, 0.02)])
                green_xy = np.array([rng.uniform(-0.19, -0.10), rng.uniform(-0.08, -0.01)])
                if min(np.linalg.norm(red_xy - blue_xy), np.linalg.norm(red_xy - green_xy), np.linalg.norm(blue_xy - green_xy)) > 0.078:
                    break

        for name, xy, z in (('red_block', red_xy, 0.0225), ('blue_block', blue_xy, 0.0225), ('green_puck', green_xy, 0.0185)):
            adr = self._obj_qpos_idx[name]
            self.data.qpos[adr:adr + 3] = [xy[0], xy[1], z]
            self.data.qpos[adr + 3:adr + 7] = [1., 0., 0., 0.]

        q_home = self._solve_ik(HOME_ACTION[:3], float(HOME_ACTION[3]))
        self.data.qpos[self._arm_qpos_idx] = q_home
        self.data.qpos[5:7] = 0.032
        self.data.ctrl[:5], self.data.ctrl[5:7] = q_home, 0.032
        self.data.qvel[:] = 0.
        self.last_action = HOME_ACTION.copy()

        mj.mj_forward(self.model, self.data)
        for _ in range(15):
            mj.mj_step(self.model, self.data)
        self._sync_human_proxy()
        return self.get_state()

    def step(self, action: np.ndarray) -> dict[str, Any]:
        mj = self._mujoco
        act = np.clip(np.asarray(action, dtype = np.float32), ACTION_LOW, ACTION_HIGH)
        self.data.ctrl[:5] = self._solve_ik(act[:3], float(act[3]), iters = 12)
        self.data.ctrl[5:7] = float(np.clip(act[4], 0., 1.)) * 0.032
        for _ in range(self.substeps):
            mj.mj_step(self.model, self.data)
        self.step_count += 1
        self.last_action = act
        self._sync_human_proxy()
        return dict(
            step = self.step_count,
            ee_pos = self.data.site_xpos[self._pinch_site_id].astype(float).tolist(),
            action = act.astype(float).tolist(),
            task_status = self.evaluate_tasks(),
        )

    def evaluate_tasks(self) -> dict[str, bool]:
        objs = {n: self.data.xpos[bid] for n, bid in self._obj_body_ids.items()}
        red, blue, green = objs['red_block'], objs['blue_block'], objs['green_puck']
        return {
            'pick_red_to_tray':  bool(np.linalg.norm(red[:2] - self._tray_pos[:2]) < 0.068 and red[2] < 0.06),
            'pick_blue_to_tray': bool(np.linalg.norm(blue[:2] - self._tray_pos[:2]) < 0.068 and blue[2] < 0.06),
            'stack_red_on_blue': bool(np.linalg.norm(red[:2] - blue[:2]) < 0.042 and (red[2] - blue[2]) > 0.030 and red[2] < 0.095),
            'push_green_to_pad': bool(np.linalg.norm(green[:2] - self._pad_pos[:2]) < 0.068),
        }

    def get_state(self) -> dict[str, Any]:
        return dict(
            step = self.step_count,
            ee_pos = self.data.site_xpos[self._pinch_site_id].astype(float).tolist(),
            action = self.last_action.astype(float).tolist(),
            task_status = self.evaluate_tasks(),
            cameras = list(self.cameras),
            action_labels = list(ACTION_LABELS),
        )

    def render(self, camera: str = 'overview', width: int | None = None, height: int | None = None) -> np.ndarray:
        key = (int(default(width, self.default_render_size[0])), int(default(height, self.default_render_size[1])))
        cam = camera if camera in self.cameras else 'overview'
        if key not in self._renderers:
            self._renderers[key] = self._mujoco.Renderer(self.model, height = key[1], width = key[0])
        self._renderers[key].update_scene(self.data, camera = cam)
        return self._renderers[key].render().copy()

    def build_expert_trajectory(self, task: str, num_steps: int = 32) -> np.ndarray:
        objs = {n: self.data.xpos[bid].copy() for n, bid in self._obj_body_ids.items()}
        tray, pad = self._tray_pos, self._pad_pos
        wp = lambda x, y, z, yaw, g, n: (np.array([x, y, z, yaw, g], dtype = np.float32), n)

        def interp(waypoints) -> np.ndarray:
            segs = []
            for i in range(len(waypoints) - 1):
                p0, (p1, n) = waypoints[i][0], waypoints[i + 1]
                t = np.linspace(0., 1., n, endpoint = (i == len(waypoints) - 2))
                seg = p0[None, :] + (0.5 - 0.5 * np.cos(math.pi * t))[:, None] * (p1 - p0)[None, :]
                seg[:, 4] = p0[4] + t * (p1[4] - p0[4])
                segs.append(seg)
            traj = np.concatenate(segs, axis = 0)
            idx = np.linspace(0, len(traj) - 1, num_steps)
            out = np.stack([np.interp(idx, np.arange(len(traj)), traj[:, d]) for d in range(ACTION_DIM)], axis = -1)
            return np.clip(out.astype(np.float32), ACTION_LOW, ACTION_HIGH)

        start = (HOME_ACTION.copy(), 0)
        if task in ('pick_red_to_tray', 'pick_blue_to_tray'):
            obj = objs['red_block' if task == 'pick_red_to_tray' else 'blue_block']
            gx, gy = float(obj[0]), float(obj[1])
            tx, ty = float(tray[0]) + (-0.018 if task == 'pick_red_to_tray' else 0.018), float(tray[1])
            return interp([
                start, wp(gx, gy, 0.14, 0., 1., 7), wp(gx, gy, 0.028, 0., 1., 6), wp(gx, gy, 0.028, 0., 0., 5),
                wp(gx, gy, 0.16, 0., 0., 6), wp(tx, ty, 0.16, 0., 0., 9), wp(tx, ty, 0.065, 0., 0., 5),
                wp(tx, ty, 0.065, 0., 1., 4), wp(tx, ty, 0.17, 0., 1., 4),
            ])

        if task == 'stack_red_on_blue':
            rx, ry = float(objs['red_block'][0]), float(objs['red_block'][1])
            bx, by = float(objs['blue_block'][0]), float(objs['blue_block'][1])
            return interp([
                start, wp(rx, ry, 0.14, 0., 1., 6), wp(rx, ry, 0.028, 0., 1., 6), wp(rx, ry, 0.028, 0., 0., 5),
                wp(rx, ry, 0.16, 0., 0., 6), wp(bx, by, 0.16, 0., 0., 8), wp(bx, by, 0.078, 0., 0., 6),
                wp(bx, by, 0.078, 0., 1., 4), wp(bx, by, 0.18, 0., 1., 5),
            ])

        if task == 'push_green_to_pad':
            px, py = float(objs['green_puck'][0]), float(objs['green_puck'][1])
            dx, dy = float(pad[0]) - px, float(pad[1]) - py
            dist = max(math.hypot(dx, dy), 1e-4)
            ux, uy = dx / dist, dy / dist
            pre_x = float(np.clip(px - ux * 0.052, ACTION_LOW[0], ACTION_HIGH[0]))
            pre_y = float(np.clip(py - uy * 0.052, ACTION_LOW[1], ACTION_HIGH[1]))
            end_x = float(np.clip(pad[0] - ux * 0.012, ACTION_LOW[0], ACTION_HIGH[0]))
            end_y = float(np.clip(pad[1] - uy * 0.012, ACTION_LOW[1], ACTION_HIGH[1]))
            return interp([
                start, wp(pre_x, pre_y, 0.12, 0., 0., 7), wp(pre_x, pre_y, 0.026, 0., 0., 6),
                wp(px, py, 0.026, 0., 0., 6), wp(end_x, end_y, 0.026, 0., 0., 14), wp(end_x, end_y, 0.16, 0., 0.8, 7),
            ])

        raise ValueError(f'unknown task: {task!r}')

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

# raw-RGB Transfusion dexterity policy

class VideoPackEncoder(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        if x.shape[2] == 1 or x.shape[2] % TEMPORAL_PATCH != 0:
            x = torch.cat((x, x[:, :, -1:]), dim = 2)
        b, _, t, h, w = x.shape
        if (h, w) != DEFAULT_VIDEO_SIZE:
            x = rearrange(x, 'b c t h w -> (b t) c h w')
            x = F.interpolate(x, size = DEFAULT_VIDEO_SIZE, mode = 'bilinear', align_corners = False)
            x = rearrange(x, '(b t) c h w -> b c t h w', b = b, t = t)
        return rearrange(x, 'b c (t pt) (h ph) (w pw) -> b (c pt ph pw) t h w', pt = TEMPORAL_PATCH, ph = VIDEO_PATCH_HW, pw = VIDEO_PATCH_HW)

class ObsPackEncoder(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        if tuple(x.shape[2:]) != DEFAULT_VIDEO_SIZE:
            x = F.interpolate(x, size = DEFAULT_VIDEO_SIZE, mode = 'bilinear', align_corners = False)
        return rearrange(x, 'b c (h ph) (w pw) -> b (c ph pw) h w', ph = OBS_PATCH_HW, pw = OBS_PATCH_HW)

class SpatialSoftmax2d(nn.Module):
    def __init__(self, height: int, width: int, num_channels: int, init_temp: float = 8.):
        super().__init__()
        ys = torch.linspace(-1., 1., height).view(1, 1, height, 1).expand(1, 1, height, width)
        xs = torch.linspace(-1., 1., width).view(1, 1, 1, width).expand(1, 1, height, width)
        self.register_buffer('xs', xs.reshape(1, 1, -1), persistent = False)
        self.register_buffer('ys', ys.reshape(1, 1, -1), persistent = False)
        self.log_temp = nn.Parameter(torch.full((1, num_channels, 1), math.log(init_temp)))

    def forward(self, feat: Tensor) -> Tensor:
        attn = (feat.flatten(2) * self.log_temp.exp().clamp(0.5, 30.)).softmax(dim = -1)
        return torch.cat(((attn * self.xs).sum(dim = -1), (attn * self.ys).sum(dim = -1)), dim = -1)

class Video3DConvEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, 24, 3, stride = (1, 2, 2), padding = 1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv3d(24, 48, 3, stride = (2, 2, 2), padding = 1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv3d(48, dim, 3, stride = (1, 2, 2), padding = 1), nn.GroupNorm(8, dim), nn.SiLU(),
            nn.Conv3d(dim, dim, (1, 3, 3), stride = (1, 2, 2), padding = (0, 1, 1)), nn.GroupNorm(8, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        rgb = rearrange(x, 'b (c pt ph pw) t h w -> b c (t pt) (h ph) (w pw)', c = 3, pt = TEMPORAL_PATCH, ph = VIDEO_PATCH_HW, pw = VIDEO_PATCH_HW)
        return self.net(rgb)

class ObsSpatialEncoder(nn.Module):
    def __init__(self, dim: int, num_kp: int = 32):
        super().__init__()
        h, w = DEFAULT_VIDEO_SIZE
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding = 1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, padding = 1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, num_kp, 1),
        )
        self.spatial_softmax = SpatialSoftmax2d(h, w, num_kp, init_temp = 8.)
        self.to_tokens = nn.Sequential(nn.Linear(num_kp * 2, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim * 4))

    def forward(self, x: Tensor) -> Tensor:
        rgb = rearrange(x, 'b (c ph pw) h w -> b c (h ph) (w pw)', c = 3, ph = OBS_PATCH_HW, pw = OBS_PATCH_HW)
        return rearrange(self.to_tokens(self.spatial_softmax(self.conv(rgb))), 'b (d h w) -> b d h w', h = 2, w = 2)

def build_dexterity_transfusion(
    *,
    dim: int = 96,
    depth: int = 4,
    heads: int = 4,
    dim_head: int = 24,
    action_dim: int = ACTION_DIM,
    default_chunk_len: int = DEFAULT_CHUNK_LEN,
    default_num_frames: int = DEFAULT_NUM_FRAMES,
    video_size: tuple[int, int] = DEFAULT_VIDEO_SIZE,
    prob_uncond: float = 0.05,
    action_norm_scale: float = 2.,
    modality_experts = False,
    attn_backend: str = 'default',
) -> Transfusion:
    vid_grid = video_size[0] // VIDEO_PATCH_HW
    obs_grid = video_size[0] // OBS_PATCH_HW
    return Transfusion(
        num_text_tokens = DEFAULT_TEXT_VOCAB,
        modality_experts = modality_experts,
        modalities = dict(
            video = Modality(
                dim_latent = VIDEO_PACK_DIM,
                channel_first = True,
                default_shape = (max(1, default_num_frames // TEMPORAL_PATCH), vid_grid, vid_grid),
                num_dim = 3,
                add_pos_emb = True,
                pos_emb_init_scale = 0.02,
                encoder = VideoPackEncoder(),
                pre_post_enc_dec = (Video3DConvEncoder(dim), nn.Identity()),
            ),
            obs = Modality(
                dim_latent = OBS_PACK_DIM,
                channel_first = True,
                default_shape = (obs_grid, obs_grid),
                num_dim = 2,
                add_pos_emb = True,
                pos_emb_init_scale = 0.02,
                encoder = ObsPackEncoder(),
                pre_post_enc_dec = (ObsSpatialEncoder(dim), nn.Identity()),
            ),
            actions = Modality(
                dim_latent = action_dim,
                default_shape = (default_chunk_len,),
                num_dim = 1,
                add_pos_emb = True,
                pos_emb_init_scale = 0.02,
                normalize_latent = WelfordNormalizer(data_shape = (action_dim,), dim = -1, scale = action_norm_scale, min_std = 0.05),
                time_dist = Beta(0.7, 2.0),
            ),
        ),
        prob_uncond = prob_uncond,
        text_loss_weight = 0.,
        flow_loss_weight = 1.,
        transformer = dict(dim = dim, depth = depth, heads = heads, dim_head = dim_head, ff_expansion_factor = 2, attn_backend = attn_backend),
    )

class DexterityTransfusionAdapter:
    def __init__(
        self,
        model: Transfusion,
        *,
        device: str | torch.device | None = None,
        video_size: tuple[int, int] = DEFAULT_VIDEO_SIZE,
        default_num_frames: int = DEFAULT_NUM_FRAMES,
        default_chunk_len: int = DEFAULT_CHUNK_LEN,
        trained: bool = False,
        metadata: dict[str, Any] | None = None,
    ):
        self.device = select_best_device(str(device) if exists(device) else None)
        self.model = model.to(self.device).eval()
        self.video_size = video_size
        self.default_num_frames = default_num_frames
        self.default_chunk_len = default_chunk_len
        self.trained = trained
        self.metadata = default(metadata, {})
        self._prefilled: PrefilledContext | None = None
        self._last_report: dict[str, Any] | None = None

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path, device: str | None = None) -> 'DexterityTransfusionAdapter':
        payload = torch.load(Path(checkpoint_path).expanduser().resolve(), map_location = 'cpu', weights_only = False)
        cfg = payload.get('config', {})
        model = build_dexterity_transfusion(
            dim = int(cfg.get('dim', 96)),
            depth = int(cfg.get('depth', 4)),
            heads = int(cfg.get('heads', 4)),
            dim_head = int(cfg.get('dim_head', 24)),
            action_dim = int(cfg.get('action_dim', ACTION_DIM)),
            default_chunk_len = int(cfg.get('default_chunk_len', DEFAULT_CHUNK_LEN)),
            default_num_frames = int(cfg.get('default_num_frames', DEFAULT_NUM_FRAMES)),
            video_size = tuple(cfg.get('video_size', DEFAULT_VIDEO_SIZE)),
            action_norm_scale = float(cfg.get('action_norm_scale', 2.)),
            modality_experts = cfg.get('modality_experts', False),
            attn_backend = cfg.get('attn_backend', 'default'),
        )
        model.load_state_dict(payload.get('ema_state_dict') or payload.get('model_state_dict') or payload, strict = True)
        return cls(
            model,
            device = device,
            video_size = tuple(cfg.get('video_size', DEFAULT_VIDEO_SIZE)),
            default_num_frames = int(cfg.get('default_num_frames', DEFAULT_NUM_FRAMES)),
            default_chunk_len = int(cfg.get('default_chunk_len', DEFAULT_CHUNK_LEN)),
            trained = True,
            metadata = payload.get('metadata', {}),
        )

    @property
    def is_prefilled(self) -> bool:
        return exists(self._prefilled)

    @property
    def model_info(self) -> dict[str, Any]:
        return dict(
            name = self.metadata.get('name', 'Transfusion In-Context Dexterity'),
            trained = self.trained,
            device = str(self.device),
            num_params = sum(p.numel() for p in self.model.parameters()),
            video_size = list(self.video_size),
            default_num_frames = self.default_num_frames,
            default_chunk_len = self.default_chunk_len,
            prefilled = self.is_prefilled,
            prefill_report = self._last_report,
            metadata = self.metadata,
        )

    def prefill(self, clips: list[np.ndarray], text_prompt: str = '', cache_uncond: bool = True) -> dict[str, Any]:
        prompt = []
        text_tokens = encode_ascii_prompt(text_prompt)
        if exists(text_tokens):
            prompt.append(text_tokens)
        for frames in clips:
            prompt.append(('video', frames_to_video_tensor(frames)))

        t0 = time.perf_counter()
        ctx = self.model.prefill(prompt or None, cache_uncond = cache_uncond)
        sync_device(self.device)

        self._prefilled = ctx
        self._last_report = dict(
            seq_len = ctx.seq_len,
            tokens_seen = ctx.tokens_seen,
            kv_bytes = ctx.num_bytes,
            prefill_ms = round((time.perf_counter() - t0) * 1000., 2),
            num_clips = len(clips),
            has_uncond_cache = exists(ctx.uncond_cache),
        )
        return self._last_report

    def clear_prefill(self):
        self._prefilled = None
        self._last_report = None

    def sample_actions(
        self,
        obs_frame: np.ndarray,
        *,
        chunk_len: int = DEFAULT_CHUNK_LEN,
        cfg_scale: float = 1.,
        modality_steps: int = 12,
        seed: int | None = None,
    ) -> dict[str, Any]:
        obs_tensor = image_to_obs_tensor(obs_frame, self.video_size)
        init_noise = None
        if exists(seed):
            gen = torch.Generator(device = 'cpu').manual_seed(int(seed))
            init_noise = torch.randn((chunk_len, ACTION_DIM), generator = gen).to(self.device)

        t0 = time.perf_counter()
        sampled = self.model.sample_one(
            [('obs', obs_tensor)],
            prefilled = self._prefilled,
            force_modality_at_start = ('actions', (chunk_len,)),
            max_length = chunk_len,
            cfg_scale = float(cfg_scale),
            modality_steps = int(modality_steps),
            init_modality_noise = init_noise,
            cache_kv = True,
            return_without_prompt = True,
        )
        sync_device(self.device)

        actions = np.clip(sampled[0].tensor.detach().cpu().numpy().astype(np.float32), ACTION_LOW, ACTION_HIGH)
        return dict(
            actions = actions,
            sample_ms = (time.perf_counter() - t0) * 1000.,
            used_prefilled_kv = self.is_prefilled,
            prefix_seq_len = self._prefilled.seq_len if self.is_prefilled else 0,
        )

# studio web server

@dataclass
class RolloutHistory:
    actions: list[list[float]] = field(default_factory = list)
    ee_positions: list[list[float]] = field(default_factory = list)
    frames: list[np.ndarray] = field(default_factory = list)
    frame_uris: list[str] = field(default_factory = list)
    task_statuses: list[dict[str, bool]] = field(default_factory = list)
    sample_events: list[dict[str, Any]] = field(default_factory = list)

class StudioState:
    def __init__(self, *, video_dir: str | Path, model_adapter: Any, robot_factory: Any = TabletopArmEnv):
        self.library = VideoLibrary(video_dir)
        self.model = model_adapter
        self._robot_factory = robot_factory
        self._robot_exec = ThreadPoolExecutor(max_workers = 1)
        self._model_exec = ThreadPoolExecutor(max_workers = 1)
        self._robot: Any = None
        self._lock = asyncio.Lock()
        self.history = RolloutHistory()
        self.active_camera = 'overview'

    def _ensure_robot(self):
        if not exists(self._robot):
            self._robot = self._robot_factory() if callable(self._robot_factory) else self._robot_factory
        return self._robot

    async def run_robot(self, fn, *args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(self._robot_exec, lambda: fn(self._ensure_robot(), *args, **kwargs))

    async def run_model(self, fn, *args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(self._model_exec, lambda: fn(*args, **kwargs))

    def shutdown(self):
        if exists(self._robot):
            try:
                self._robot_exec.submit(self._robot.close).result(timeout = 5)
            except Exception:
                pass
        self._robot_exec.shutdown(wait = False)
        self._model_exec.shutdown(wait = False)

def create_app(
    *,
    video_dir: str | Path = 'studio_assets/demos',
    checkpoint_path: str | Path | None = 'studio_assets/dexterity_transfusion.pt',
    device: str | None = None,
    model_adapter: Any = None,
    robot_factory: Any = None,
):
    from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, HTMLResponse, Response

    if exists(model_adapter):
        adapter = model_adapter
    elif exists(checkpoint_path) and Path(checkpoint_path).expanduser().exists():
        adapter = DexterityTransfusionAdapter.from_checkpoint(checkpoint_path, device = device)
    else:
        adapter = DexterityTransfusionAdapter(build_dexterity_transfusion(), device = device, trained = False)

    state = StudioState(video_dir = video_dir, model_adapter = adapter, robot_factory = default(robot_factory, TabletopArmEnv))
    stage_w, stage_h = STAGE_SIZE

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        state.shutdown()

    app = FastAPI(title = 'Transfusion Physical Prompt Studio', lifespan = lifespan)

    @app.get('/')
    async def index():
        return HTMLResponse(STUDIO_HTML.read_text(encoding = 'utf-8'))

    @app.get('/api/status')
    async def get_status():
        return dict(
            model = state.model.model_info,
            robot = await state.run_robot(lambda r: r.get_state()),
            video_dir = str(state.library.folder),
            videos = state.library.refresh(),
        )

    @app.get('/api/videos')
    async def list_videos():
        return dict(folder = str(state.library.folder), videos = state.library.refresh())

    @app.post('/api/videos/folder')
    async def change_folder(req: dict[str, Any] = Body(...)):
        try:
            return dict(folder = str(state.library.folder), videos = state.library.set_folder(req['folder']))
        except FileNotFoundError as exc:
            raise HTTPException(status_code = 404, detail = str(exc))

    @app.post('/api/videos/upload')
    async def upload_video(file: UploadFile = File(...)):
        content = await file.read()
        if not content:
            raise HTTPException(status_code = 400, detail = 'Empty upload')
        return dict(video = state.library.save_uploaded(file.filename or 'demo.mp4', content))

    @app.get('/api/videos/{vid}/stream')
    async def stream_video(vid: str):
        try:
            path = state.library.get_path(vid)
        except KeyError:
            raise HTTPException(status_code = 404, detail = 'Video not found')
        return FileResponse(str(path), media_type = 'image/gif' if path.suffix.lower() == '.gif' else 'video/mp4')

    @app.get('/api/videos/{vid}/thumb')
    async def video_thumb(vid: str):
        try:
            return Response(content = state.library.get_thumbnail(vid), media_type = 'image/jpeg')
        except KeyError:
            raise HTTPException(status_code = 404, detail = 'Video not found')

    @app.get('/api/videos/{vid}/filmstrip')
    async def video_filmstrip(vid: str, count: int = Query(default = 10, ge = 4, le = 20)):
        try:
            return dict(video_id = vid, frames = state.library.get_filmstrip(vid, count = count))
        except KeyError:
            raise HTTPException(status_code = 404, detail = 'Video not found')

    @app.post('/api/editor/preview')
    async def editor_preview(req: dict[str, Any] = Body(...)):
        spec = VideoEditSpec.from_dict(req['clip'])
        try:
            path = state.library.get_path(spec.video_id)
        except KeyError:
            raise HTTPException(status_code = 404, detail = 'Video not found')
        arr, meta = await state.run_model(extract_edited_frames, path, spec, state.model.video_size)
        grid = max(1, state.model.video_size[0] // VIDEO_PATCH_HW)
        t_lat = max(1, (arr.shape[0] + TEMPORAL_PATCH - 1) // TEMPORAL_PATCH)
        return dict(frames = frames_to_data_uris(arr), meta = meta, estimated_tokens = int(t_lat * grid * grid + 2))

    @app.post('/api/prefill')
    async def prefill_context(req: dict[str, Any] = Body(...)):
        clips = []
        for raw in req.get('clips', []):
            spec = VideoEditSpec.from_dict(raw)
            if not spec.enabled:
                continue
            try:
                path = state.library.get_path(spec.video_id)
            except KeyError:
                raise HTTPException(status_code = 404, detail = f'Video not found: {spec.video_id}')
            arr, _ = await state.run_model(extract_edited_frames, path, spec, state.model.video_size)
            clips.append(arr)

        text_prompt = str(req.get('text_prompt', ''))
        if not clips and not text_prompt.strip():
            raise HTTPException(status_code = 400, detail = 'Add at least one clip or text prompt')
        report = await state.run_model(state.model.prefill, clips, text_prompt, bool(req.get('cache_uncond', True)))
        return dict(report = report, model = state.model.model_info)

    @app.post('/api/prefill/clear')
    async def clear_prefill():
        await state.run_model(state.model.clear_prefill)
        return dict(ok = True, model = state.model.model_info)

    @app.get('/api/robot/frame')
    async def robot_frame(camera: str = 'overview', width: int = stage_w, height: int = stage_h):
        frame = await state.run_robot(lambda r: r.render(camera = camera, width = width, height = height))
        return Response(content = frame_to_jpeg_bytes(frame, quality = 86), media_type = 'image/jpeg')

    @app.post('/api/robot/reset')
    async def reset_robot(req: dict[str, Any] = Body(default = {})):
        cam = str(req.get('camera', state.active_camera))
        async with state._lock:
            robot_state, img = await state.run_robot(
                lambda r: (r.reset(seed = req.get('seed'), preset = req.get('preset')), r.render(camera = cam, width = stage_w, height = stage_h))
            )
            state.history = RolloutHistory()
            state.active_camera = cam
        return dict(state = robot_state, frame = jpeg_data_uri(img, quality = 86))

    @app.get('/api/rollout/export')
    async def export_rollout(fmt: str = Query(default = 'json', pattern = '^(json|pt)$')):
        if not state.history.actions:
            raise HTTPException(status_code = 400, detail = 'No rollout recorded')
        if fmt == 'json':
            payload = dict(
                action_labels = list(ACTION_LABELS),
                actions = state.history.actions,
                ee_positions = state.history.ee_positions,
                task_status = state.history.task_statuses[-1] if state.history.task_statuses else {},
            )
            return Response(
                content = json.dumps(payload, indent = 2).encode('utf-8'),
                media_type = 'application/json',
                headers = {'Content-Disposition': 'attachment; filename="rollout_actions.json"'},
            )
        buf = io.BytesIO()
        torch.save(dict(actions = torch.tensor(state.history.actions), ee_positions = torch.tensor(state.history.ee_positions)), buf)
        return Response(
            content = buf.getvalue(),
            media_type = 'application/octet-stream',
            headers = {'Content-Disposition': 'attachment; filename="rollout_actions.pt"'},
        )

    @app.post('/api/rollout/save-video')
    async def save_rollout_video(req: dict[str, Any] = Body(default = {})):
        if not state.history.frames:
            raise HTTPException(status_code = 400, detail = 'No rollout frames recorded')
        name = str(req.get('filename', '')).strip() or f'robot_rollout_{int(time.time())}.mp4'
        if not name.endswith('.mp4'):
            name += '.mp4'
        out_path = state.library.folder / Path(name).name
        await state.run_model(save_frames_as_mp4, state.history.frames, out_path, int(req.get('fps', 16)))
        return dict(filename = out_path.name, videos = state.library.refresh())

    @app.websocket('/ws/rollout')
    async def rollout_ws(ws: WebSocket):
        await ws.accept()
        stop_flag, cam, run_task = False, state.active_camera, None

        async def _run(msg: dict[str, Any]):
            nonlocal stop_flag, cam
            stop_flag = False
            mode = msg.get('mode', 'single_chunk')
            chunk_len = int(clamp(int(msg.get('chunk_len', DEFAULT_CHUNK_LEN)), 8, 64))
            cfg_scale = clamp(float(msg.get('cfg_scale', 1.)), 1., 6.)
            modality_steps = int(clamp(int(msg.get('modality_steps', 12)), 2, 40))
            fps = clamp(float(msg.get('playback_fps', 18.)), 4., 60.)
            replan_every = int(clamp(int(msg.get('replan_every', 16)), 4, chunk_len))
            num_chunks = 1 if mode == 'single_chunk' else int(clamp(int(msg.get('num_chunks', 2)), 1, 6))
            seed, cam = msg.get('seed'), str(msg.get('camera', cam))

            async with state._lock:
                state.history = RolloutHistory()
                total_steps = chunk_len if mode == 'single_chunk' else replan_every * num_chunks
                step_i, (ow, oh) = 0, state.model.video_size

                try:
                    for c_idx in range(num_chunks):
                        if stop_flag:
                            break
                        obs = await state.run_robot(lambda r: r.render(camera = 'overview', width = ow, height = oh))
                        await ws.send_json(dict(type = 'sampling_start', chunk_index = c_idx))

                        chunk_seed = (int(seed) + c_idx) if exists(seed) else None
                        res = await state.run_model(
                            lambda: state.model.sample_actions(obs, chunk_len = chunk_len, cfg_scale = cfg_scale, modality_steps = modality_steps, seed = chunk_seed)
                        )
                        actions = res['actions'][:chunk_len if mode == 'single_chunk' else replan_every]
                        ev = dict(chunk_index = c_idx, sample_ms = round(res['sample_ms'], 2), used_prefilled_kv = res['used_prefilled_kv'], prefix_seq_len = res['prefix_seq_len'])
                        state.history.sample_events.append(ev)
                        await ws.send_json(dict(type = 'chunk_sampled', **ev, actions = actions.astype(float).tolist()))

                        for act in actions:
                            if stop_flag:
                                break
                            t0 = time.perf_counter()
                            info, rgb = await state.run_robot(lambda r, a = act, c = cam: (r.step(a), r.render(camera = c, width = stage_w, height = stage_h)))
                            uri = jpeg_data_uri(rgb, quality = 82)
                            state.history.actions.append(info['action'])
                            state.history.ee_positions.append(info['ee_pos'])
                            state.history.frames.append(rgb)
                            state.history.frame_uris.append(uri)
                            state.history.task_statuses.append(info['task_status'])
                            await ws.send_json(dict(type = 'step', step_index = step_i, total_steps = total_steps, action = info['action'], task_status = info['task_status'], frame = uri))
                            step_i += 1
                            if (dt := 1. / fps - (time.perf_counter() - t0)) > 0:
                                await asyncio.sleep(dt)

                    if not stop_flag and state.history.actions:
                        last = np.asarray(state.history.actions[-1], dtype = np.float32)
                        for _ in range(3):
                            info, rgb = await state.run_robot(lambda r, a = last, c = cam: (r.step(a), r.render(camera = c, width = stage_w, height = stage_h)))
                            uri = jpeg_data_uri(rgb, quality = 82)
                            state.history.frames.append(rgb)
                            state.history.frame_uris.append(uri)
                            state.history.task_statuses.append(info['task_status'])
                            await ws.send_json(dict(type = 'settle', task_status = info['task_status'], frame = uri))
                            await asyncio.sleep(0.04)

                    await ws.send_json(dict(
                        type = 'done',
                        stopped = stop_flag,
                        total_steps = step_i,
                        task_status = state.history.task_statuses[-1] if state.history.task_statuses else {},
                    ))
                except WebSocketDisconnect:
                    stop_flag = True
                except Exception as exc:
                    await ws.send_json(dict(type = 'error', message = str(exc)))

        try:
            while True:
                msg = await ws.receive_json()
                mtype = msg.get('type')
                if mtype == 'set_camera':
                    cam = state.active_camera = str(msg.get('camera', 'overview'))
                    if not exists(run_task) or run_task.done():
                        rgb = await state.run_robot(lambda r, c = cam: r.render(camera = c, width = stage_w, height = stage_h))
                        await ws.send_json(dict(type = 'camera_frame', camera = cam, frame = jpeg_data_uri(rgb, quality = 86)))
                elif mtype == 'stop':
                    stop_flag = True
                elif mtype == 'replay_step' and state.history.frame_uris:
                    idx = int(clamp(int(msg.get('index', 0)), 0, len(state.history.frame_uris) - 1))
                    act_idx = min(idx, len(state.history.actions) - 1)
                    await ws.send_json(dict(
                        type = 'replay_frame',
                        step_index = act_idx,
                        frame = state.history.frame_uris[idx],
                        task_status = state.history.task_statuses[idx],
                    ))
                elif mtype == 'run':
                    if exists(run_task) and not run_task.done():
                        stop_flag = True
                        try:
                            await asyncio.wait_for(run_task, timeout = 3.)
                        except Exception:
                            pass
                    run_task = asyncio.create_task(_run(msg))
        except WebSocketDisconnect:
            stop_flag = True
            if exists(run_task) and not run_task.done():
                run_task.cancel()

    return app

def _find_port(host: str, start: int) -> int:
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return start

def _open_browser_when_ready(host: str, port: int):
    deadline = time.monotonic() + 15.
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout = 0.25):
                webbrowser.open(f'http://{host}:{port}')
                return
        except OSError:
            time.sleep(0.15)

def launch_studio(
    video_dir: str | Path = 'studio_assets/demos',
    checkpoint_path: str | Path | None = 'studio_assets/dexterity_transfusion.pt',
    device: str | None = None,
    host: str = '127.0.0.1',
    port: int = 8765,
    open_browser: bool = False,
):
    import uvicorn

    video_path = Path(video_dir).expanduser().resolve()
    video_path.mkdir(parents = True, exist_ok = True)
    chosen_port = _find_port(host, port)
    app = create_app(video_dir = video_path, checkpoint_path = checkpoint_path, device = device)

    print(f'[studio] http://{host}:{chosen_port}', flush = True)
    if open_browser:
        threading.Thread(target = _open_browser_when_ready, args = (host, chosen_port), daemon = True).start()
    uvicorn.run(app, host = host, port = chosen_port, log_level = 'info')

if __name__ == '__main__':
    fire.Fire(launch_studio)
