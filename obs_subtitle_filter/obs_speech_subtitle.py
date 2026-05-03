"""
OBS 语音字幕滤镜 - 安全稳定版

这是一个 OBS Python 脚本，提供实时语音识别和字幕显示功能。
设计原则：
1. 绝对安全：不会导致 OBS 崩溃
2. 延迟初始化：只在需要时加载外部模块
3. 优雅错误处理：捕获所有异常
4. 资源安全：确保正确清理所有资源

使用方法：
1. 在 OBS 中打开 "工具 > 脚本"
2. 点击 "+" 添加此脚本
3. 配置音频源和字幕样式
4. 点击 "启用字幕" 开始识别

环境：Windows 11, Python 3.11
"""

import obspython as obs
import sys
import os
import threading
import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
import traceback

SCRIPT_NAME = "语音字幕滤镜"
SCRIPT_VERSION = "2.0.0 (安全版)"

_g_script_loaded = False
_g_pipeline = None
_g_settings = None
_g_lock = threading.Lock()
_g_initialized = False
_g_import_errors = []


@dataclass
class SubtitleStyle:
    font_name: str = "Microsoft YaHei"
    font_size: int = 48
    font_color: int = 0xFFFFFFFF
    background_color: int = 0xCC000000
    outline_color: int = 0xFF000000
    outline_size: int = 2
    alignment: int = 4
    opacity: int = 100
    x_offset: int = 0
    y_offset: int = 50


@dataclass
class ScriptSettings:
    enabled: bool = False
    audio_source_type: str = "microphone"
    audio_device_index: int = -1
    audio_device_name: str = ""
    asr_backend: str = "websocket"
    websocket_uri: str = "wss://www.funasr.com:10096/"
    model_name: str = "paraformer-zh"
    use_vad: bool = True
    use_punc: bool = True
    subtitle_source_name: str = "语音字幕"
    target_source_name: str = ""
    max_lines: int = 2
    line_duration: float = 3.0
    clear_on_silence: bool = True
    silence_duration: float = 2.0
    style: SubtitleStyle = field(default_factory=SubtitleStyle)
    device: str = "cpu"


class SafeModuleImporter:
    _instance = None
    _imported = False
    _asr_available = False
    _audio_capture_available = False
    
    ASRConfig = None
    ASRBackend = None
    ASRResult = None
    create_asr_engine = None
    BaseASREngine = None
    
    AudioCaptureConfig = None
    AudioSourceType = None
    create_audio_capture = None
    BaseAudioCapture = None
    PyAudioCapture = None
    SoundDeviceCapture = None

    @classmethod
    def _safe_import(cls):
        if cls._imported:
            return cls._asr_available and cls._audio_capture_available
        
        cls._imported = True
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        
        try:
            from asr_engine import (
                ASRConfig, ASRBackend, ASRResult,
                create_asr_engine, BaseASREngine
            )
            cls.ASRConfig = ASRConfig
            cls.ASRBackend = ASRBackend
            cls.ASRResult = ASRResult
            cls.create_asr_engine = create_asr_engine
            cls.BaseASREngine = BaseASREngine
            cls._asr_available = True
            _log("ASR 模块加载成功")
        except Exception as e:
            _log(f"ASR 模块加载失败: {e}")
            _g_import_errors.append(f"ASR 模块: {e}")
        
        try:
            from audio_capture import (
                AudioCaptureConfig, AudioSourceType,
                create_audio_capture, BaseAudioCapture,
                PyAudioCapture, SoundDeviceCapture
            )
            cls.AudioCaptureConfig = AudioCaptureConfig
            cls.AudioSourceType = AudioSourceType
            cls.create_audio_capture = create_audio_capture
            cls.BaseAudioCapture = BaseAudioCapture
            cls.PyAudioCapture = PyAudioCapture
            cls.SoundDeviceCapture = SoundDeviceCapture
            cls._audio_capture_available = True
            _log("音频捕获模块加载成功")
        except Exception as e:
            _log(f"音频捕获模块加载失败: {e}")
            _g_import_errors.append(f"音频捕获模块: {e}")
        
        return cls._asr_available and cls._audio_capture_available

    @classmethod
    def is_available(cls):
        return cls._safe_import()

    @classmethod
    def asr_available(cls):
        cls._safe_import()
        return cls._asr_available

    @classmethod
    def audio_capture_available(cls):
        cls._safe_import()
        return cls._audio_capture_available


def _log(message):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{SCRIPT_NAME}] [{timestamp}] {message}")


def _safe_call(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception as e:
        _log(f"错误: {e}")
        _log(traceback.format_exc())
        return None


class SubtitleManager:
    def __init__(self, settings: ScriptSettings):
        self.settings = settings
        self._subtitle_source = None
        self._subtitle_sceneitem = None
        self._current_text: str = ""
        self._text_history: List[str] = []
        self._last_update_time: float = 0

    def _get_or_create_subtitle_source(self):
        try:
            if self._subtitle_source:
                return self._subtitle_source

            source = obs.obs_get_source_by_name(self.settings.subtitle_source_name)

            if source is None:
                settings = obs.obs_data_create()
                obs.obs_data_set_string(settings, "text", "等待语音输入...")
                obs.obs_data_set_string(settings, "font", self.settings.style.font_name)
                obs.obs_data_set_int(settings, "size", self.settings.style.font_size)
                obs.obs_data_set_int(settings, "color", self.settings.style.font_color)
                obs.obs_data_set_int(settings, "bk_color", self.settings.style.background_color)
                obs.obs_data_set_int(settings, "outline", self.settings.style.outline_size)
                obs.obs_data_set_int(settings, "outline_color", self.settings.style.outline_color)
                obs.obs_data_set_int(settings, "opacity", self.settings.style.opacity)
                obs.obs_data_set_int(settings, "alignment", self.settings.style.alignment)

                source = obs.obs_source_create(
                    "text_ft2_source_v2",
                    self.settings.subtitle_source_name,
                    settings,
                    None
                )
                obs.obs_data_release(settings)
                _log(f"创建字幕源: {self.settings.subtitle_source_name}")

            self._subtitle_source = source
            return source
        except Exception as e:
            _log(f"创建字幕源失败: {e}")
            return None

    def _get_target_source_bounds(self):
        try:
            if not self.settings.target_source_name:
                return None
            
            target_source = obs.obs_get_source_by_name(self.settings.target_source_name)
            if target_source is None:
                return None
            
            current_scene = obs.obs_frontend_get_current_scene()
            if current_scene is None:
                obs.obs_source_release(target_source)
                return None
            
            scene = obs.obs_scene_from_source(current_scene)
            if scene is None:
                obs.obs_source_release(target_source)
                obs.obs_source_release(current_scene)
                return None
            
            scene_item = obs.obs_scene_find_source(scene, self.settings.target_source_name)
            if scene_item is None:
                obs.obs_source_release(target_source)
                obs.obs_source_release(current_scene)
                return None
            
            bounds = _safe_call(obs.obs_sceneitem_get_bounds, scene_item)
            pos = _safe_call(obs.obs_sceneitem_get_pos, scene_item)
            
            obs.obs_source_release(target_source)
            obs.obs_source_release(current_scene)
            
            return {
                'bounds': bounds,
                'pos': pos
            }
        except Exception as e:
            _log(f"获取目标源边界失败: {e}")
            return None

    def _add_to_current_scene(self):
        try:
            current_scene = obs.obs_frontend_get_current_scene()
            if current_scene is None:
                return

            scene = obs.obs_scene_from_source(current_scene)
            if scene is None:
                obs.obs_source_release(current_scene)
                return

            source = self._get_or_create_subtitle_source()
            if source is None:
                obs.obs_source_release(current_scene)
                return

            existing_item = obs.obs_scene_find_source(scene, self.settings.subtitle_source_name)
            if existing_item is not None:
                self._subtitle_sceneitem = existing_item
                obs.obs_source_release(current_scene)
                return

            self._subtitle_sceneitem = obs.obs_scene_add(scene, source)

            if self._subtitle_sceneitem:
                video_info = obs.obs_video_info()
                obs.obs_get_video_info(video_info)
                screen_width = video_info.base_width
                screen_height = video_info.base_height

                target_bounds = self._get_target_source_bounds()
                
                if target_bounds and target_bounds['pos']:
                    pos = obs.vec2()
                    pos.x = target_bounds['pos'].x + self.settings.style.x_offset
                    pos.y = target_bounds['pos'].y + target_bounds['bounds'].y - self.settings.style.y_offset
                else:
                    pos = obs.vec2()
                    pos.x = screen_width / 2 + self.settings.style.x_offset
                    pos.y = screen_height - self.settings.style.y_offset - self.settings.style.font_size
                
                obs.obs_sceneitem_set_pos(self._subtitle_sceneitem, pos)

                bounds = obs.vec2()
                if target_bounds and target_bounds['bounds']:
                    bounds.x = target_bounds['bounds'].x * 0.9
                else:
                    bounds.x = screen_width * 0.9
                bounds.y = 0
                obs.obs_sceneitem_set_bounds(self._subtitle_sceneitem, bounds)
                obs.obs_sceneitem_set_bounds_type(self._subtitle_sceneitem, obs.OBS_BOUNDS_SCALE_INNER)

                obs.obs_sceneitem_set_order(self._subtitle_sceneitem, obs.OBS_ORDER_MOVE_TOP)
                _log("字幕源已添加到场景")

            obs.obs_source_release(current_scene)
        except Exception as e:
            _log(f"添加字幕到场景失败: {e}")

    def update_subtitle(self, text: str, is_final: bool = False):
        try:
            if not text.strip():
                return

            if is_final:
                self._text_history.append(text)
                if len(self._text_history) > self.settings.max_lines:
                    self._text_history = self._text_history[-self.settings.max_lines:]
                display_text = "\n".join(self._text_history)
            else:
                display_text = text

            source = self._get_or_create_subtitle_source()
            if source is None:
                return

            settings = obs.obs_source_get_settings(source)
            if settings is None:
                return

            obs.obs_data_set_string(settings, "text", display_text)
            obs.obs_source_update(source, settings)
            obs.obs_data_release(settings)

            self._current_text = display_text
            self._last_update_time = time.time()
        except Exception as e:
            _log(f"更新字幕失败: {e}")

    def clear_subtitles(self):
        try:
            self._text_history = []
            self._current_text = ""

            source = self._get_or_create_subtitle_source()
            if source is None:
                return

            settings = obs.obs_source_get_settings(source)
            if settings is None:
                return

            obs.obs_data_set_string(settings, "text", "")
            obs.obs_source_update(source, settings)
            obs.obs_data_release(settings)
        except Exception as e:
            _log(f"清除字幕失败: {e}")

    def update_style(self):
        try:
            source = self._get_or_create_subtitle_source()
            if source is None:
                return

            settings = obs.obs_source_get_settings(source)
            if settings is None:
                return

            obs.obs_data_set_string(settings, "font", self.settings.style.font_name)
            obs.obs_data_set_int(settings, "size", self.settings.style.font_size)
            obs.obs_data_set_int(settings, "color", self.settings.style.font_color)
            obs.obs_data_set_int(settings, "bk_color", self.settings.style.background_color)
            obs.obs_data_set_int(settings, "outline", self.settings.style.outline_size)
            obs.obs_data_set_int(settings, "outline_color", self.settings.style.outline_color)
            obs.obs_data_set_int(settings, "opacity", self.settings.style.opacity)
            obs.obs_data_set_int(settings, "alignment", self.settings.style.alignment)

            obs.obs_source_update(source, settings)
            obs.obs_data_release(settings)
            _log("字幕样式已更新")
        except Exception as e:
            _log(f"更新字幕样式失败: {e}")

    def show(self):
        try:
            self._add_to_current_scene()
            if self._subtitle_source:
                obs.obs_source_set_enabled(self._subtitle_source, True)
        except Exception as e:
            _log(f"显示字幕失败: {e}")

    def hide(self):
        try:
            if self._subtitle_source:
                obs.obs_source_set_enabled(self._subtitle_source, False)
        except Exception as e:
            _log(f"隐藏字幕失败: {e}")

    def cleanup(self):
        try:
            if self._subtitle_source:
                obs.obs_source_release(self._subtitle_source)
                self._subtitle_source = None
            self._subtitle_sceneitem = None
            _log("字幕管理器已清理")
        except Exception as e:
            _log(f"清理字幕管理器失败: {e}")


class SpeechToSubtitlePipeline:
    def __init__(self, settings: ScriptSettings):
        self.settings = settings
        self._asr_engine = None
        self._audio_capture = None
        self._subtitle_manager: SubtitleManager = SubtitleManager(settings)
        self._is_running: bool = False
        self._lock: threading.Lock = threading.Lock()
        self._last_speech_time: float = 0
        self._silence_check_timer = None

    def _on_asr_result(self, result):
        try:
            self._last_speech_time = time.time()
            
            importer = SafeModuleImporter
            if importer.ASRResult is not None and isinstance(result, importer.ASRResult):
                self._subtitle_manager.update_subtitle(result.text, result.is_final)
            else:
                if hasattr(result, 'text') and hasattr(result, 'is_final'):
                    self._subtitle_manager.update_subtitle(result.text, result.is_final)
                elif isinstance(result, dict):
                    text = result.get('text', '')
                    is_final = result.get('is_final', False)
                    self._subtitle_manager.update_subtitle(text, is_final)
        except Exception as e:
            _log(f"处理 ASR 结果失败: {e}")

    def _on_audio_data(self, audio_data):
        try:
            if self._asr_engine and self._is_running:
                self._asr_engine.feed_audio(audio_data)
        except Exception as e:
            _log(f"处理音频数据失败: {e}")

    def _check_silence(self):
        try:
            if not self._is_running:
                return

            if self.settings.clear_on_silence:
                silence_time = time.time() - self._last_speech_time
                if silence_time >= self.settings.silence_duration:
                    self._subtitle_manager.clear_subtitles()
        except Exception as e:
            _log(f"静音检查失败: {e}")

    def start(self):
        importer = SafeModuleImporter
        
        with self._lock:
            if self._is_running:
                _log("管道已经在运行中")
                return False

            if not importer.asr_available():
                _log("错误: ASR 模块不可用，请检查依赖安装")
                return False

            if not importer.audio_capture_available():
                _log("错误: 音频捕获模块不可用，请检查依赖安装")
                return False

            try:
                self._is_running = True
                self._last_speech_time = time.time()

                asr_config = importer.ASRConfig(
                    backend=importer.ASRBackend(self.settings.asr_backend),
                    model_name=self.settings.model_name,
                    use_vad=self.settings.use_vad,
                    use_punc=self.settings.use_punc,
                    websocket_uri=self.settings.websocket_uri,
                    device=self.settings.device,
                )

                self._asr_engine = importer.create_asr_engine(asr_config)
                self._asr_engine.set_result_callback(self._on_asr_result)
                self._asr_engine.start()

                audio_source_type_map = {
                    "microphone": importer.AudioSourceType.MICROPHONE,
                    "system_audio": importer.AudioSourceType.SYSTEM_AUDIO,
                    "virtual_cable": importer.AudioSourceType.VIRTUAL_CABLE,
                }
                source_type = audio_source_type_map.get(
                    self.settings.audio_source_type,
                    importer.AudioSourceType.MICROPHONE
                )

                audio_config = importer.AudioCaptureConfig(
                    source_type=source_type,
                    device_index=self.settings.audio_device_index if self.settings.audio_device_index >= 0 else None,
                    device_name=self.settings.audio_device_name if self.settings.audio_device_name else None,
                )

                self._audio_capture = importer.create_audio_capture(audio_config)
                self._audio_capture.set_audio_callback(self._on_audio_data)
                self._audio_capture.start()

                self._subtitle_manager.show()
                self._subtitle_manager.update_style()

                def silence_check():
                    self._check_silence()

                obs.timer_add(silence_check, 500)
                self._silence_check_timer = silence_check

                _log("管道已启动")
                return True
            except Exception as e:
                _log(f"启动管道失败: {e}")
                _log(traceback.format_exc())
                self._is_running = False
                self.cleanup()
                return False

    def stop(self):
        with self._lock:
            if not self._is_running:
                return

            try:
                self._is_running = False

                if self._silence_check_timer:
                    obs.timer_remove(self._silence_check_timer)
                    self._silence_check_timer = None

                if self._audio_capture:
                    self._audio_capture.stop()
                    self._audio_capture = None

                if self._asr_engine:
                    self._asr_engine.stop()
                    self._asr_engine = None

                self._subtitle_manager.hide()
                _log("管道已停止")
            except Exception as e:
                _log(f"停止管道失败: {e}")

    def update_settings(self, settings: ScriptSettings):
        self.settings = settings
        self._subtitle_manager.settings = settings

        if self._is_running:
            self._subtitle_manager.update_style()

    def cleanup(self):
        try:
            self.stop()
            self._subtitle_manager.cleanup()
        except Exception as e:
            _log(f"清理管道失败: {e}")


def _create_default_settings():
    return ScriptSettings()


def script_description():
    desc = f"""
<h2>{SCRIPT_NAME}</h2>
<p>版本: {SCRIPT_VERSION}</p>
<p>实时语音识别并在视频上显示字幕。</p>

<h3>功能特性：</h3>
<ul>
    <li>支持多种音频源：麦克风、系统音频、虚拟线缆</li>
    <li>支持多种 ASR 后端：FunASR ONNX、PyTorch、WebSocket</li>
    <li>可自定义字幕样式：字体、大小、颜色、位置等</li>
    <li>支持附加到特定源：自动定位字幕位置</li>
</ul>

<h3>使用方法：</h3>
<ol>
    <li>配置音频源（默认使用系统麦克风）</li>
    <li>配置 ASR 引擎（默认使用 WebSocket 服务）</li>
    <li>选择目标源（可选，用于定位字幕位置）</li>
    <li>自定义字幕样式（可选）</li>
    <li>勾选"启用字幕"开始识别</li>
</ol>
"""
    if _g_import_errors:
        desc += f"""
<h3 style="color: red;">警告：模块加载失败</h3>
<ul style="color: red;">
"""
        for error in _g_import_errors:
            desc += f"<li>{error}</li>"
        desc += """
</ul>
<p>请安装依赖后重新加载脚本：</p>
<p><code>pip install pyaudio websocket-client</code></p>
"""
    return desc


def script_properties():
    props = obs.obs_properties_create()

    obs.obs_properties_add_bool(
        props, "enabled", "启用字幕"
    )

    audio_group = obs.obs_properties_create()
    obs.obs_properties_add_group(
        props, "audio_group", "音频源设置",
        obs.OBS_GROUP_NORMAL, audio_group
    )

    audio_source_type = obs.obs_properties_add_list(
        audio_group, "audio_source_type", "音频源类型",
        obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_STRING
    )
    obs.obs_property_list_add_string(audio_source_type, "系统麦克风", "microphone")
    obs.obs_property_list_add_string(audio_source_type, "系统音频", "system_audio")
    obs.obs_property_list_add_string(audio_source_type, "虚拟线缆", "virtual_cable")
    obs.obs_property_list_add_string(audio_source_type, "自定义设备", "custom_device")

    device_list = obs.obs_properties_add_list(
        audio_group, "audio_device", "音频设备",
        obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_INT
    )

    try:
        importer = SafeModuleImporter
        devices = []
        if importer.PyAudioCapture is not None:
            devices = importer.PyAudioCapture.list_available_devices()
        if not devices and importer.SoundDeviceCapture is not None:
            devices = importer.SoundDeviceCapture.list_available_devices()

        for device in devices:
            label = f"{device['name']} ({device['channels']}ch)"
            if device["is_default"]:
                label += " [默认]"
            obs.obs_property_list_add_int(device_list, label, device["index"])
    except Exception as e:
        _log(f"获取设备列表失败: {e}")

    obs.obs_property_list_add_int(device_list, "使用默认设备", -1)

    asr_group = obs.obs_properties_create()
    obs.obs_properties_add_group(
        props, "asr_group", "ASR 引擎设置",
        obs.OBS_GROUP_NORMAL, asr_group
    )

    asr_backend = obs.obs_properties_add_list(
        asr_group, "asr_backend", "ASR 后端",
        obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_STRING
    )
    obs.obs_property_list_add_string(asr_backend, "WebSocket (推荐，无需本地模型)", "websocket")
    obs.obs_property_list_add_string(asr_backend, "FunASR ONNX (本地推理)", "onnx")
    obs.obs_property_list_add_string(asr_backend, "FunASR PyTorch (本地推理)", "pytorch")

    obs.obs_properties_add_text(
        asr_group, "websocket_uri", "WebSocket 地址",
        obs.OBS_TEXT_DEFAULT
    )

    model_name = obs.obs_properties_add_list(
        asr_group, "model_name", "模型名称",
        obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_STRING
    )
    obs.obs_property_list_add_string(model_name, "paraformer-zh (中文)", "paraformer-zh")
    obs.obs_property_list_add_string(model_name, "paraformer-zh-large (大模型)", "paraformer-zh-large")
    obs.obs_property_list_add_string(model_name, "SenseVoiceSmall (多语言)", "SenseVoiceSmall")

    obs.obs_properties_add_bool(asr_group, "use_vad", "启用 VAD (语音活动检测)")
    obs.obs_properties_add_bool(asr_group, "use_punc", "启用标点符号恢复")

    device = obs.obs_properties_add_list(
        asr_group, "device", "计算设备",
        obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_STRING
    )
    obs.obs_property_list_add_string(device, "CPU", "cpu")
    obs.obs_property_list_add_string(device, "CUDA", "cuda:0")

    target_group = obs.obs_properties_create()
    obs.obs_properties_add_group(
        props, "target_group", "目标源设置 (可选)",
        obs.OBS_GROUP_NORMAL, target_group
    )

    target_source_list = obs.obs_properties_add_list(
        target_group, "target_source_name", "附加到源",
        obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_STRING
    )
    obs.obs_property_list_add_string(target_source_list, "无 (全屏)", "")

    try:
        sources = obs.obs_enum_sources()
        if sources:
            for source in sources:
                source_name = obs.obs_source_get_name(source)
                if source_name:
                    obs.obs_property_list_add_string(target_source_list, source_name, source_name)
            obs.source_list_release(sources)
    except Exception as e:
        _log(f"获取源列表失败: {e}")

    style_group = obs.obs_properties_create()
    obs.obs_properties_add_group(
        props, "style_group", "字幕样式设置",
        obs.OBS_GROUP_NORMAL, style_group
    )

    obs.obs_properties_add_text(
        style_group, "subtitle_source_name", "字幕源名称",
        obs.OBS_TEXT_DEFAULT
    )

    obs.obs_properties_add_text(
        style_group, "font_name", "字体名称",
        obs.OBS_TEXT_DEFAULT
    )

    obs.obs_properties_add_int(
        style_group, "font_size", "字体大小",
        12, 120, 2
    )

    obs.obs_properties_add_color(
        style_group, "font_color", "字体颜色"
    )

    obs.obs_properties_add_color(
        style_group, "background_color", "背景颜色"
    )

    obs.obs_properties_add_int(
        style_group, "outline_size", "描边大小",
        0, 10, 1
    )

    obs.obs_properties_add_color(
        style_group, "outline_color", "描边颜色"
    )

    alignment = obs.obs_properties_add_list(
        style_group, "alignment", "对齐方式",
        obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_INT
    )
    obs.obs_property_list_add_int(alignment, "左对齐", 0)
    obs.obs_property_list_add_int(alignment, "居中", 4)
    obs.obs_property_list_add_int(alignment, "右对齐", 8)

    obs.obs_properties_add_int(
        style_group, "opacity", "透明度 (%)",
        0, 100, 1
    )

    obs.obs_properties_add_int(
        style_group, "x_offset", "水平偏移 (像素)",
        -1000, 1000, 10
    )

    obs.obs_properties_add_int(
        style_group, "y_offset", "垂直偏移 (像素)",
        -1000, 1000, 10
    )

    behavior_group = obs.obs_properties_create()
    obs.obs_properties_add_group(
        props, "behavior_group", "行为设置",
        obs.OBS_GROUP_NORMAL, behavior_group
    )

    obs.obs_properties_add_int(
        behavior_group, "max_lines", "最大显示行数",
        1, 10, 1
    )

    obs.obs_properties_add_float(
        behavior_group, "line_duration", "每行显示时长 (秒)",
        1.0, 10.0, 0.5
    )

    obs.obs_properties_add_bool(
        behavior_group, "clear_on_silence", "静音时自动清除"
    )

    obs.obs_properties_add_float(
        behavior_group, "silence_duration", "静音时长阈值 (秒)",
        0.5, 10.0, 0.5
    )

    return props


def script_defaults(settings):
    try:
        obs.obs_data_set_default_bool(settings, "enabled", False)
        obs.obs_data_set_default_string(settings, "audio_source_type", "microphone")
        obs.obs_data_set_default_int(settings, "audio_device", -1)
        obs.obs_data_set_default_string(settings, "asr_backend", "websocket")
        obs.obs_data_set_default_string(settings, "websocket_uri", "wss://www.funasr.com:10096/")
        obs.obs_data_set_default_string(settings, "model_name", "paraformer-zh")
        obs.obs_data_set_default_bool(settings, "use_vad", True)
        obs.obs_data_set_default_bool(settings, "use_punc", True)
        obs.obs_data_set_default_string(settings, "device", "cpu")
        obs.obs_data_set_default_string(settings, "target_source_name", "")
        obs.obs_data_set_default_string(settings, "subtitle_source_name", "语音字幕")
        obs.obs_data_set_default_string(settings, "font_name", "Microsoft YaHei")
        obs.obs_data_set_default_int(settings, "font_size", 48)
        obs.obs_data_set_default_int(settings, "font_color", 0xFFFFFFFF)
        obs.obs_data_set_default_int(settings, "background_color", 0xCC000000)
        obs.obs_data_set_default_int(settings, "outline_size", 2)
        obs.obs_data_set_default_int(settings, "outline_color", 0xFF000000)
        obs.obs_data_set_default_int(settings, "alignment", 4)
        obs.obs_data_set_default_int(settings, "opacity", 100)
        obs.obs_data_set_default_int(settings, "x_offset", 0)
        obs.obs_data_set_default_int(settings, "y_offset", 50)
        obs.obs_data_set_default_int(settings, "max_lines", 2)
        obs.obs_data_set_default_double(settings, "line_duration", 3.0)
        obs.obs_data_set_default_bool(settings, "clear_on_silence", True)
        obs.obs_data_set_default_double(settings, "silence_duration", 2.0)
    except Exception as e:
        _log(f"设置默认值失败: {e}")


def _load_settings_from_obs(settings):
    try:
        s = ScriptSettings()
        s.enabled = obs.obs_data_get_bool(settings, "enabled")
        s.audio_source_type = obs.obs_data_get_string(settings, "audio_source_type")
        s.audio_device_index = obs.obs_data_get_int(settings, "audio_device")
        s.asr_backend = obs.obs_data_get_string(settings, "asr_backend")
        s.websocket_uri = obs.obs_data_get_string(settings, "websocket_uri")
        s.model_name = obs.obs_data_get_string(settings, "model_name")
        s.use_vad = obs.obs_data_get_bool(settings, "use_vad")
        s.use_punc = obs.obs_data_get_bool(settings, "use_punc")
        s.device = obs.obs_data_get_string(settings, "device")
        s.target_source_name = obs.obs_data_get_string(settings, "target_source_name")
        s.subtitle_source_name = obs.obs_data_get_string(settings, "subtitle_source_name")
        s.style.font_name = obs.obs_data_get_string(settings, "font_name")
        s.style.font_size = obs.obs_data_get_int(settings, "font_size")
        s.style.font_color = obs.obs_data_get_int(settings, "font_color")
        s.style.background_color = obs.obs_data_get_int(settings, "background_color")
        s.style.outline_size = obs.obs_data_get_int(settings, "outline_size")
        s.style.outline_color = obs.obs_data_get_int(settings, "outline_color")
        s.style.alignment = obs.obs_data_get_int(settings, "alignment")
        s.style.opacity = obs.obs_data_get_int(settings, "opacity")
        s.style.x_offset = obs.obs_data_get_int(settings, "x_offset")
        s.style.y_offset = obs.obs_data_get_int(settings, "y_offset")
        s.max_lines = obs.obs_data_get_int(settings, "max_lines")
        s.line_duration = obs.obs_data_get_double(settings, "line_duration")
        s.clear_on_silence = obs.obs_data_get_bool(settings, "clear_on_silence")
        s.silence_duration = obs.obs_data_get_double(settings, "silence_duration")
        return s
    except Exception as e:
        _log(f"加载设置失败: {e}")
        return ScriptSettings()


def script_update(settings):
    global _g_settings, _g_pipeline
    
    try:
        _g_settings = _load_settings_from_obs(settings)
        
        if _g_pipeline:
            _g_pipeline.update_settings(_g_settings)
            
            if _g_settings.enabled:
                if not _g_pipeline._is_running:
                    _g_pipeline.start()
            else:
                if _g_pipeline._is_running:
                    _g_pipeline.stop()
        else:
            if _g_settings.enabled:
                _g_pipeline = SpeechToSubtitlePipeline(_g_settings)
                _g_pipeline.start()
    except Exception as e:
        _log(f"更新设置失败: {e}")
        _log(traceback.format_exc())


def script_load(settings):
    global _g_script_loaded, _g_initialized
    
    try:
        _log("=" * 50)
        _log(f"{SCRIPT_NAME} v{SCRIPT_VERSION} 加载中...")
        _log("=" * 50)
        
        _g_script_loaded = True
        
        _safe_call(SafeModuleImporter._safe_import)
        
        if _g_import_errors:
            _log("警告: 部分模块加载失败")
            for error in _g_import_errors:
                _log(f"  - {error}")
        else:
            _log("所有模块加载成功")
        
        script_update(settings)
        
        _g_initialized = True
        _log("脚本初始化完成")
    except Exception as e:
        _log(f"脚本加载失败: {e}")
        _log(traceback.format_exc())


def script_unload():
    global _g_script_loaded, _g_pipeline, _g_initialized
    
    try:
        _log("=" * 50)
        _log(f"{SCRIPT_NAME} 卸载中...")
        _log("=" * 50)
        
        if _g_pipeline:
            _g_pipeline.cleanup()
            _g_pipeline = None
        
        _g_initialized = False
        _g_script_loaded = False
        
        _log("脚本已完全卸载")
    except Exception as e:
        _log(f"脚本卸载失败: {e}")
        _log(traceback.format_exc())
