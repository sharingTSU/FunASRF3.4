"""
音频捕获模块 - 支持从麦克风和系统音频捕获

支持的音频源：
1. 系统麦克风
2. 系统音频（通过 loopback 设备）
3. 虚拟音频线缆（如 VB-Cable）
"""

import threading
import time
import numpy as np
from typing import Optional, Callable, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
import logging
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioSourceType(Enum):
    MICROPHONE = "microphone"
    SYSTEM_AUDIO = "system_audio"
    VIRTUAL_CABLE = "virtual_cable"
    CUSTOM_DEVICE = "custom_device"


@dataclass
class AudioCaptureConfig:
    source_type: AudioSourceType = AudioSourceType.MICROPHONE
    device_index: Optional[int] = None
    device_name: Optional[str] = None
    sample_rate: int = 16000
    channels: int = 1
    chunk_duration_ms: int = 60
    format: str = "int16"


class BaseAudioCapture:
    def __init__(self, config: AudioCaptureConfig):
        self.config = config
        self._is_running = False
        self._audio_callback: Optional[Callable[[np.ndarray], None]] = None
        self._lock = threading.Lock()

    def set_audio_callback(self, callback: Callable[[np.ndarray], None]):
        self._audio_callback = callback

    def _notify_audio(self, audio_data: np.ndarray):
        if self._audio_callback:
            self._audio_callback(audio_data)

    def start(self):
        self._is_running = True

    def stop(self):
        self._is_running = False

    @staticmethod
    def list_available_devices() -> List[Dict[str, Any]]:
        raise NotImplementedError("Subclasses must implement list_available_devices")


class PyAudioCapture(BaseAudioCapture):
    def __init__(self, config: AudioCaptureConfig):
        super().__init__(config)
        self._pyaudio = None
        self._stream = None
        self._capture_thread: Optional[threading.Thread] = None

    def _init_pyaudio(self):
        try:
            import pyaudio
            self._pyaudio = pyaudio.PyAudio()
        except ImportError:
            logger.error("pyaudio not installed. Please install with: pip install pyaudio")
            raise

    def _find_device_by_name(self, name: str) -> Optional[int]:
        if self._pyaudio is None:
            return None

        for i in range(self._pyaudio.get_device_count()):
            device_info = self._pyaudio.get_device_info_by_index(i)
            if name.lower() in device_info["name"].lower():
                return i
        return None

    def _get_best_device(self) -> int:
        if self.config.device_index is not None:
            return self.config.device_index

        if self.config.device_name:
            device_idx = self._find_device_by_name(self.config.device_name)
            if device_idx is not None:
                return device_idx

        if self._pyaudio is None:
            return 0

        if self.config.source_type == AudioSourceType.SYSTEM_AUDIO:
            for i in range(self._pyaudio.get_device_count()):
                device_info = self._pyaudio.get_device_info_by_index(i)
                if device_info["maxInputChannels"] > 0:
                    name = device_info["name"].lower()
                    if "loopback" in name or "stereo mix" in name or "what you hear" in name:
                        return i

        return self._pyaudio.get_default_input_device_info()["index"]

    def start(self):
        super().start()
        self._init_pyaudio()

        import pyaudio

        device_idx = self._get_best_device()
        device_info = self._pyaudio.get_device_info_by_index(device_idx)
        logger.info(f"Using audio device: {device_info['name']} (index: {device_idx})")

        format_map = {
            "int16": pyaudio.paInt16,
            "int24": pyaudio.paInt24,
            "int32": pyaudio.paInt32,
            "float32": pyaudio.paFloat32,
        }
        pa_format = format_map.get(self.config.format, pyaudio.paInt16)

        self._stream = self._pyaudio.open(
            format=pa_format,
            channels=self.config.channels,
            rate=self.config.sample_rate,
            input=True,
            input_device_index=device_idx,
            frames_per_buffer=int(self.config.sample_rate * self.config.chunk_duration_ms / 1000),
        )

        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()
        logger.info("Audio capture started")

    def _capture_loop(self):
        import pyaudio

        chunk_size = int(self.config.sample_rate * self.config.chunk_duration_ms / 1000)

        while self._is_running:
            try:
                data = self._stream.read(chunk_size, exception_on_overflow=False)
                audio_data = np.frombuffer(data, dtype=np.int16)

                if self.config.channels > 1:
                    audio_data = audio_data.reshape(-1, self.config.channels)
                    audio_data = audio_data[:, 0]

                self._notify_audio(audio_data)

            except pyaudio.PyAudioError as e:
                logger.error(f"PyAudio error: {e}")
                break
            except Exception as e:
                logger.error(f"Audio capture error: {e}")

    def stop(self):
        super().stop()

        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
            self._stream = None

        if self._pyaudio:
            self._pyaudio.terminate()
            self._pyaudio = None

        if self._capture_thread:
            self._capture_thread.join(timeout=2.0)
            self._capture_thread = None

        logger.info("Audio capture stopped")

    @staticmethod
    def list_available_devices() -> List[Dict[str, Any]]:
        try:
            import pyaudio

            p = pyaudio.PyAudio()
            devices = []

            for i in range(p.get_device_count()):
                info = p.get_device_info_by_index(i)
                if info["maxInputChannels"] > 0:
                    devices.append({
                        "index": i,
                        "name": info["name"],
                        "channels": info["maxInputChannels"],
                        "default_sample_rate": int(info["defaultSampleRate"]),
                        "is_default": i == p.get_default_input_device_info()["index"],
                    })

            p.terminate()
            return devices
        except ImportError:
            logger.error("pyaudio not installed")
            return []


class SoundDeviceCapture(BaseAudioCapture):
    def __init__(self, config: AudioCaptureConfig):
        super().__init__(config)
        self._stream = None
        self._capture_thread: Optional[threading.Thread] = None

    def _init_sounddevice(self):
        try:
            import sounddevice as sd
            return sd
        except ImportError:
            logger.error("sounddevice not installed. Please install with: pip install sounddevice")
            raise

    def _find_device_by_name(self, name: str, sd) -> Optional[int]:
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            if device["max_input_channels"] > 0 and name.lower() in device["name"].lower():
                return i
        return None

    def _get_best_device(self, sd) -> int:
        if self.config.device_index is not None:
            return self.config.device_index

        if self.config.device_name:
            device_idx = self._find_device_by_name(self.config.device_name, sd)
            if device_idx is not None:
                return device_idx

        default_device = sd.default.device[0]
        return default_device

    def start(self):
        super().start()
        sd = self._init_sounddevice()

        device_idx = self._get_best_device(sd)
        device_info = sd.query_devices(device_idx)
        logger.info(f"Using audio device: {device_info['name']} (index: {device_idx})")

        self._stream = sd.InputStream(
            samplerate=self.config.sample_rate,
            device=device_idx,
            channels=self.config.channels,
            dtype=self.config.format,
            blocksize=int(self.config.sample_rate * self.config.chunk_duration_ms / 1000),
            callback=self._audio_callback_wrapper,
        )

        self._stream.start()
        logger.info("Audio capture started")

    def _audio_callback_wrapper(self, indata, frames, time, status):
        if status:
            logger.warning(f"Audio status: {status}")

        audio_data = indata[:, 0] if self.config.channels > 1 else indata.flatten()

        if self.config.format == "float32":
            audio_data = (audio_data * 32767).astype(np.int16)

        self._notify_audio(audio_data)

    def stop(self):
        super().stop()

        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        logger.info("Audio capture stopped")

    @staticmethod
    def list_available_devices() -> List[Dict[str, Any]]:
        try:
            import sounddevice as sd

            devices = []
            all_devices = sd.query_devices()
            default_input = sd.default.device[0]

            for i, device in enumerate(all_devices):
                if device["max_input_channels"] > 0:
                    devices.append({
                        "index": i,
                        "name": device["name"],
                        "channels": device["max_input_channels"],
                        "default_sample_rate": int(device["default_samplerate"]),
                        "is_default": i == default_input,
                    })

            return devices
        except ImportError:
            logger.error("sounddevice not installed")
            return []


def create_audio_capture(
    config: Optional[AudioCaptureConfig] = None,
    prefer_library: str = "pyaudio"
) -> BaseAudioCapture:
    if config is None:
        config = AudioCaptureConfig()

    if prefer_library == "pyaudio":
        try:
            import pyaudio
            return PyAudioCapture(config)
        except ImportError:
            pass

    try:
        import sounddevice
        return SoundDeviceCapture(config)
    except ImportError:
        pass

    raise RuntimeError(
        "Neither pyaudio nor sounddevice is installed. "
        "Please install one of them: pip install pyaudio or pip install sounddevice"
    )
