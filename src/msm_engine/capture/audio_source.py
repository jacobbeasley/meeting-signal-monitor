"""Audio capture sources supporting Windows WASAPI Loopback & VB-Cable/BlackHole.

Provides:
- `AudioRingBuffer`: Thread-safe fixed-size 16 kHz mono float32 ring buffer.
- `list_audio_devices()`: Discovers both Windows WASAPI Loopback speakers
  (`pyaudiowpatch`) and standard `sounddevice` inputs (VB-Cable, BlackHole, mics).
- `WasapiLoopbackAudioSource`: Zero-setup Windows 11 system/meeting audio capture.
- `SoundDeviceAudioSource`: Isolated virtual audio (VB-Cable / BlackHole) or mic.
"""

from __future__ import annotations

import sys
from threading import Event, Lock, Thread
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from msm_engine.capture.protocols import AudioDeviceInfo, AudioSource


class AudioRingBuffer:
    """Bounded thread-safe 1-D float32 circular buffer for audio feature windows."""

    def __init__(self, sample_rate: int = 16000, duration_s: float = 3.0) -> None:
        if sample_rate <= 0 or duration_s <= 0.0:
            raise ValueError("sample_rate and duration_s must be positive.")
        self.sample_rate = sample_rate
        self.capacity = max(1, int(round(sample_rate * duration_s)))
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write_pos = 0
        self._total_written = 0
        self._lock = Lock()

    def write(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = arr.size
        if n == 0:
            return
        with self._lock:
            if n >= self.capacity:
                self._buf[:] = arr[-self.capacity :]
                self._write_pos = 0
                self._total_written += n
                return
            end = self._write_pos + n
            if end <= self.capacity:
                self._buf[self._write_pos : end] = arr
            else:
                first = self.capacity - self._write_pos
                self._buf[self._write_pos :] = arr[:first]
                self._buf[: n - first] = arr[first:]
            self._write_pos = end % self.capacity
            self._total_written += n

    def read_latest(self, duration_s: float) -> np.ndarray:
        n_req = max(1, min(int(round(duration_s * self.sample_rate)), self.capacity))
        with self._lock:
            available = min(self._total_written, self.capacity)
            n = min(n_req, available)
            if n == 0:
                return np.zeros(0, dtype=np.float32)
            start = (self._write_pos - n) % self.capacity
            if start + n <= self.capacity:
                return self._buf[start : start + n].copy()
            first = self.capacity - start
            return np.concatenate((self._buf[start:], self._buf[: n - first])).copy()

    @property
    def total_samples(self) -> int:
        with self._lock:
            return self._total_written


def _to_mono_16k(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    else:
        arr = arr.reshape(-1)
    if src_rate == dst_rate or arr.size == 0:
        return arr
    from math import gcd

    g = gcd(int(src_rate), int(dst_rate))
    up = int(dst_rate) // g
    down = int(src_rate) // g
    resampled = resample_poly(arr, up, down)
    return np.asarray(resampled, dtype=np.float32)


def list_audio_devices() -> list[AudioDeviceInfo]:
    """Enumerate available WASAPI Loopback (Windows) and sounddevice inputs."""
    devices: list[AudioDeviceInfo] = []

    # 1. Windows WASAPI Loopback endpoints via pyaudiowpatch
    if sys.platform == "win32":
        try:
            import pyaudiowpatch as pyaudio  # type: ignore[import-untyped]

            p = pyaudio.PyAudio()
            try:
                wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
                default_out_idx = wasapi.get("defaultOutputDevice", -1)
                default_out_name = (
                    str(p.get_device_info_by_index(default_out_idx)["name"])
                    if default_out_idx >= 0
                    else ""
                )
                for dev in p.get_loopback_device_info_generator():
                    name = str(dev["name"])
                    devices.append(
                        AudioDeviceInfo(
                            device_id=int(dev["index"]),
                            name=f"[WASAPI Loopback] {name}",
                            backend="wasapi_loopback",
                            sample_rate=int(dev.get("defaultSampleRate", 48000)),
                            channels=max(1, int(dev.get("maxInputChannels", 2))),
                            is_loopback=True,
                            is_default=bool(default_out_name and default_out_name in name),
                        )
                    )
            finally:
                p.terminate()
        except Exception:
            pass

    # 2. Standard sounddevice inputs (VB-Cable, BlackHole, microphones)
    try:
        import sounddevice as sd

        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else -1
        for idx, dev in enumerate(sd.query_devices()):
            max_in = int(dev.get("max_input_channels", 0))
            if max_in <= 0:
                continue
            name = str(dev.get("name", f"Input {idx}"))
            devices.append(
                AudioDeviceInfo(
                    device_id=idx,
                    name=name,
                    backend="sounddevice",
                    sample_rate=int(dev.get("default_samplerate", 16000)),
                    channels=max_in,
                    is_loopback=("cable" in name.lower() or "blackhole" in name.lower()),
                    is_default=(idx == default_in),
                )
            )
    except Exception:
        pass

    return devices


class SoundDeviceAudioSource:
    """Captures mono float32 audio via `sounddevice` (VB-Cable, BlackHole, or mic)."""

    def __init__(
        self,
        device_id: int | str | None = None,
        *,
        sample_rate: int = 16000,
        ring_seconds: float = 3.0,
        block_ms: int = 50,
    ) -> None:
        self._device_id = device_id
        self._sample_rate = sample_rate
        self._block_size = max(160, int(sample_rate * block_ms / 1000))
        self._ring = AudioRingBuffer(sample_rate=sample_rate, duration_s=ring_seconds)
        self._stream: Any = None
        self._source_name = f"sounddevice:{device_id if device_id is not None else 'default'}"

    @property
    def source_name(self) -> str:
        return self._source_name

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def start(self) -> None:
        import sounddevice as sd

        if self._stream is not None:
            return

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            mono = (
                np.asarray(np.mean(indata, axis=1), dtype=np.float32)
                if indata.ndim == 2
                else np.asarray(indata, dtype=np.float32)
            )
            self._ring.write(mono)

        self._stream = sd.InputStream(
            device=self._device_id,
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self._block_size,
            callback=_callback,
        )
        self._stream.start()

    def read_window(self, duration_s: float) -> np.ndarray:
        return self._ring.read_latest(duration_s)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None


class WasapiLoopbackAudioSource:
    """Zero-setup Windows 11 WASAPI Loopback audio capture via `pyaudiowpatch`."""

    def __init__(
        self,
        device_id: int | None = None,
        *,
        target_sample_rate: int = 16000,
        ring_seconds: float = 3.0,
    ) -> None:
        self._device_id = device_id
        self._sample_rate = target_sample_rate
        self._ring = AudioRingBuffer(sample_rate=target_sample_rate, duration_s=ring_seconds)
        self._stop = Event()
        self._thread: Thread | None = None
        self._source_name = f"wasapi_loopback:{device_id if device_id is not None else 'default'}"

    @property
    def source_name(self) -> str:
        return self._source_name

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = Thread(target=self._run, name="WasapiLoopbackAudio", daemon=True)
        self._thread.start()

    def read_window(self, duration_s: float) -> np.ndarray:
        return self._ring.read_latest(duration_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _run(self) -> None:
        import pyaudiowpatch as pyaudio  # type: ignore[import-untyped]

        p = pyaudio.PyAudio()
        stream = None
        try:
            if self._device_id is not None:
                dev = p.get_device_info_by_index(self._device_id)
            else:
                dev = p.get_default_wasapi_loopback()
            self._source_name = f"WASAPI Loopback: {dev['name']}"
            src_rate = int(dev["defaultSampleRate"])
            channels = max(1, int(dev["maxInputChannels"]))
            chunk = max(512, int(src_rate * 0.05))
            stream = p.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=src_rate,
                frames_per_buffer=chunk,
                input=True,
                input_device_index=int(dev["index"]),
            )
            while not self._stop.is_set():
                raw = stream.read(chunk, exception_on_overflow=False)
                arr = np.frombuffer(raw, dtype=np.float32)
                if channels > 1:
                    arr = arr.reshape(-1, channels)
                mono_16k = _to_mono_16k(arr, src_rate, self._sample_rate)
                self._ring.write(mono_16k)
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()
            p.terminate()


def create_audio_source(
    device: AudioDeviceInfo | None = None,
    *,
    backend: str = "auto",
    sample_rate: int = 16000,
    ring_seconds: float = 3.0,
) -> AudioSource:
    """Factory that selects WASAPI Loopback or sounddevice cleanly."""
    if device is not None:
        if device.backend == "wasapi_loopback":
            return WasapiLoopbackAudioSource(
                device.device_id, target_sample_rate=sample_rate, ring_seconds=ring_seconds
            )
        return SoundDeviceAudioSource(
            device.device_id, sample_rate=sample_rate, ring_seconds=ring_seconds
        )

    if backend == "wasapi_loopback" or (backend == "auto" and sys.platform == "win32"):
        return WasapiLoopbackAudioSource(
            None, target_sample_rate=sample_rate, ring_seconds=ring_seconds
        )
    return SoundDeviceAudioSource(None, sample_rate=sample_rate, ring_seconds=ring_seconds)
