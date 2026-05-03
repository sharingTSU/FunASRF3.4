"""
ASR 引擎模块 - 支持多种语音识别后端

支持的后端：
1. funasr-onnx - 本地 ONNX 推理（推荐，低延迟）
2. funasr - 本地 PyTorch 推理
3. websocket - 远程 WebSocket 服务（备选）
"""

import threading
import time
import numpy as np
from typing import Optional, Callable, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ASRBackend(Enum):
    ONNX = "onnx"
    PYTORCH = "pytorch"
    WEBSOCKET = "websocket"


@dataclass
class ASRConfig:
    backend: ASRBackend = ASRBackend.ONNX
    model_name: str = "paraformer-zh"
    vad_model_name: str = "fsmn-vad"
    punc_model_name: str = "ct-punc"
    sample_rate: int = 16000
    channels: int = 1
    chunk_duration_ms: int = 60
    use_vad: bool = True
    use_punc: bool = True
    device: str = "cpu"
    websocket_uri: str = "wss://www.funasr.com:10096/"


@dataclass
class ASRResult:
    text: str = ""
    is_final: bool = False
    is_stable: bool = False
    timestamp: float = field(default_factory=time.time)


class BaseASREngine:
    def __init__(self, config: ASRConfig):
        self.config = config
        self._is_running = False
        self._result_callback: Optional[Callable[[ASRResult], None]] = None
        self._lock = threading.Lock()

    def set_result_callback(self, callback: Callable[[ASRResult], None]):
        self._result_callback = callback

    def _notify_result(self, result: ASRResult):
        if self._result_callback:
            self._result_callback(result)

    def start(self):
        self._is_running = True

    def stop(self):
        self._is_running = False

    def feed_audio(self, audio_data: np.ndarray):
        raise NotImplementedError("Subclasses must implement feed_audio")

    def reset(self):
        raise NotImplementedError("Subclasses must implement reset")


class FunASRONNXEngine(BaseASREngine):
    def __init__(self, config: ASRConfig):
        super().__init__(config)
        self._asr_model = None
        self._vad_model = None
        self._punc_model = None
        self._audio_buffer: List[np.ndarray] = []
        self._vad_cache: Dict[str, Any] = {}
        self._current_text: str = ""
        self._last_vad_result = None

    def _load_models(self):
        try:
            from funasr_onnx import Paraformer, Fsmn_vad, Fsmn_vad_online
            from funasr_onnx import CT_Transformer

            logger.info("Loading FunASR ONNX models...")

            self._asr_model = Paraformer(
                model_dir=self.config.model_name,
                batch_size=1,
                quantize=True,
                device_id=-1 if self.config.device == "cpu" else 0,
                intra_op_num_threads=4
            )

            if self.config.use_vad:
                self._vad_model = Fsmn_vad_online(
                    model_dir=self.config.vad_model_name
                )

            if self.config.use_punc:
                self._punc_model = CT_Transformer(
                    model_dir=self.config.punc_model_name
                )

            logger.info("FunASR ONNX models loaded successfully")
        except ImportError as e:
            logger.error(f"Failed to import funasr-onnx: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise

    def start(self):
        super().start()
        if self._asr_model is None:
            self._load_models()
        self._audio_buffer = []
        self._vad_cache = {}
        self._current_text = ""

    def stop(self):
        super().stop()
        self._process_remaining_audio()

    def _process_remaining_audio(self):
        if self._audio_buffer and len(self._audio_buffer) > 0:
            combined_audio = np.concatenate(self._audio_buffer)
            if len(combined_audio) > 0:
                self._do_asr(combined_audio, is_final=True)

    def feed_audio(self, audio_data: np.ndarray):
        if not self._is_running:
            return

        with self._lock:
            audio_float = audio_data.astype(np.float32) / 32768.0
            self._audio_buffer.append(audio_float)

            vad_segments = None
            if self._vad_model:
                vad_segments = self._process_vad(audio_float)

            buffer_duration = len(self._audio_buffer) * self.config.chunk_duration_ms / 1000
            if vad_segments or buffer_duration > 3.0:
                combined_audio = np.concatenate(self._audio_buffer)
                self._audio_buffer = [audio_float]
                self._do_asr(combined_audio, is_final=vad_segments is not None)

    def _process_vad(self, audio_data: np.ndarray) -> Optional[List[Dict]]:
        if not self._vad_model:
            return None

        try:
            is_final = False
            if 'in_cache' not in self._vad_cache:
                self._vad_cache['in_cache'] = []
            if 'sample_offset' not in self._vad_cache:
                self._vad_cache['sample_offset'] = 0

            self._vad_cache['is_final'] = is_final

            segments = self._vad_model(
                audio_in=audio_data,
                param_dict=self._vad_cache
            )

            if segments:
                logger.info(f"VAD detected segments: {segments}")
                return segments

        except Exception as e:
            logger.error(f"VAD processing error: {e}")

        return None

    def _do_asr(self, audio_data: np.ndarray, is_final: bool = False):
        try:
            if self._asr_model is None:
                return

            results = self._asr_model([audio_data])

            if results and len(results) > 0:
                text = results[0] if isinstance(results[0], str) else str(results[0])

                if self._punc_model and text.strip():
                    try:
                        text_with_punc = self._punc_model([text])
                        if text_with_punc and len(text_with_punc) > 0:
                            text = text_with_punc[0]
                    except Exception as e:
                        logger.warning(f"Punctuation error: {e}")

                if text.strip():
                    self._current_text = text
                    result = ASRResult(
                        text=text,
                        is_final=is_final,
                        is_stable=True
                    )
                    self._notify_result(result)

        except Exception as e:
            logger.error(f"ASR inference error: {e}")

    def reset(self):
        self._audio_buffer = []
        self._vad_cache = {}
        self._current_text = ""


class FunASRPytorchEngine(BaseASREngine):
    def __init__(self, config: ASRConfig):
        super().__init__(config)
        self._model = None
        self._audio_buffer: List[np.ndarray] = []

    def _load_model(self):
        try:
            from funasr import AutoModel

            logger.info("Loading FunASR PyTorch model...")

            model_kwargs = {
                "model": self.config.model_name,
                "device": self.config.device,
            }

            if self.config.use_vad:
                model_kwargs["vad_model"] = self.config.vad_model_name
                model_kwargs["vad_kwargs"] = {"max_single_segment_time": 30000}

            if self.config.use_punc:
                model_kwargs["punc_model"] = self.config.punc_model_name

            self._model = AutoModel(**model_kwargs)
            logger.info("FunASR PyTorch model loaded successfully")
        except ImportError as e:
            logger.error(f"Failed to import funasr: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def start(self):
        super().start()
        if self._model is None:
            self._load_model()
        self._audio_buffer = []

    def feed_audio(self, audio_data: np.ndarray):
        if not self._is_running:
            return

        with self._lock:
            audio_float = audio_data.astype(np.float32) / 32768.0
            self._audio_buffer.append(audio_float)

            buffer_duration = len(self._audio_buffer) * self.config.chunk_duration_ms / 1000

            if buffer_duration > 1.0:
                combined_audio = np.concatenate(self._audio_buffer)
                self._audio_buffer = []
                self._do_asr(combined_audio)

    def _do_asr(self, audio_data: np.ndarray):
        try:
            if self._model is None:
                return

            results = self._model.generate(input=audio_data)

            if results and len(results) > 0:
                text = results[0].get("text", "") if isinstance(results[0], dict) else str(results[0])

                if text.strip():
                    result = ASRResult(
                        text=text,
                        is_final=True,
                        is_stable=True
                    )
                    self._notify_result(result)

        except Exception as e:
            logger.error(f"ASR inference error: {e}")

    def reset(self):
        self._audio_buffer = []


class FunASRWebsocketEngine(BaseASREngine):
    def __init__(self, config: ASRConfig):
        super().__init__(config)
        self._ws = None
        self._recv_thread: Optional[threading.Thread] = None
        self._is_connected = False

    def _connect(self):
        try:
            import ssl
            from websocket import create_connection
            import json

            logger.info(f"Connecting to FunASR WebSocket: {self.config.websocket_uri}")

            ssl_context = ssl.SSLContext()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE

            self._ws = create_connection(
                self.config.websocket_uri,
                ssl=ssl_context,
                sslopt={"cert_reqs": ssl.CERT_NONE}
            )

            init_msg = json.dumps({
                "mode": "2pass",
                "chunk_size": [0, 10, 5],
                "encoder_chunk_look_back": 4,
                "decoder_chunk_look_back": 1,
                "chunk_interval": 10,
                "wav_name": "obs_subtitle",
                "is_speaking": True,
            })

            self._ws.send(init_msg)
            self._is_connected = True

            self._recv_thread = threading.Thread(target=self._receive_loop, daemon=True)
            self._recv_thread.start()

            logger.info("WebSocket connected successfully")
        except Exception as e:
            logger.error(f"WebSocket connection error: {e}")
            raise

    def _receive_loop(self):
        import json

        while self._is_running and self._is_connected:
            try:
                msg = self._ws.recv()
                if msg is None or len(msg) == 0:
                    continue

                data = json.loads(msg)
                text = data.get("text", "")
                is_final = data.get("is_final", False)

                if text.strip():
                    result = ASRResult(
                        text=text,
                        is_final=is_final,
                        is_stable=data.get("mode", "") == "2pass-offline"
                    )
                    self._notify_result(result)

            except Exception as e:
                if self._is_running:
                    logger.error(f"WebSocket receive error: {e}")
                break

    def start(self):
        super().start()
        if not self._is_connected:
            self._connect()

    def stop(self):
        super().stop()
        self._is_connected = False

        try:
            import json
            if self._ws:
                self._ws.send(json.dumps({"is_speaking": False}))
                self._ws.close()
        except Exception as e:
            logger.error(f"WebSocket close error: {e}")

        if self._recv_thread:
            self._recv_thread.join(timeout=2.0)

    def feed_audio(self, audio_data: np.ndarray):
        if not self._is_running or not self._is_connected:
            return

        try:
            from websocket import ABNF
            audio_bytes = audio_data.tobytes()
            self._ws.send(audio_bytes, ABNF.OPCODE_BINARY)
        except Exception as e:
            logger.error(f"WebSocket send error: {e}")

    def reset(self):
        pass


def create_asr_engine(config: Optional[ASRConfig] = None) -> BaseASREngine:
    if config is None:
        config = ASRConfig()

    if config.backend == ASRBackend.ONNX:
        return FunASRONNXEngine(config)
    elif config.backend == ASRBackend.PYTORCH:
        return FunASRPytorchEngine(config)
    elif config.backend == ASRBackend.WEBSOCKET:
        return FunASRWebsocketEngine(config)
    else:
        raise ValueError(f"Unknown backend: {config.backend}")
