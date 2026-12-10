"""WhisperAPI 请求参数与默认值的单元测试（无需网络）。

覆盖 whisper-api 通道的服务端 VAD 默认开启行为：
长静音被送入模型时，未启用 VAD 会产生幻觉文本，并把后续语音误判为
另一种语言（Whisper 对整段音频只做一次语言判定）。
"""

from unittest.mock import MagicMock, patch

from videocaptioner.core.asr.whisper_api import WhisperAPI
from videocaptioner.core.entities import TranscribeConfig


def _make_asr(**kwargs) -> WhisperAPI:
    """构造一个不会真正请求服务的 WhisperAPI 实例。"""
    defaults = dict(
        audio_input=b"\x00" * 32,
        whisper_model="whisper-1",
        language="",
        prompt="",
        base_url="http://example.invalid/v1",
        api_key="test-key",
        use_cache=False,
    )
    defaults.update(kwargs)
    with patch.object(WhisperAPI, "_get_audio_duration", return_value=1.0):
        return WhisperAPI(**defaults)


def test_vad_enabled_by_default():
    """默认配置下服务端 VAD 应开启，避免长静音触发幻觉。"""
    assert TranscribeConfig().whisper_api_vad_filter is True


def test_vad_body_sent_when_enabled():
    """开启 VAD 时请求体携带 chunking_strategy(server_vad)。"""
    asr = _make_asr(vad_filter=True, vad_threshold=0.5, vad_silence_duration_ms=500)
    asr.client = MagicMock()
    asr.client.audio.transcriptions.create.return_value.to_dict.return_value = {
        "segments": []
    }

    asr._submit()

    _, kwargs = asr.client.audio.transcriptions.create.call_args
    assert kwargs["extra_body"] == {
        "chunking_strategy": {
            "type": "server_vad",
            "threshold": 0.5,
            "silence_duration_ms": 500,
        }
    }


def test_vad_body_absent_when_disabled():
    """关闭 VAD 时不应发送 extra_body，保持与旧版服务端兼容。"""
    asr = _make_asr(vad_filter=False)
    asr.client = MagicMock()
    asr.client.audio.transcriptions.create.return_value.to_dict.return_value = {
        "segments": []
    }

    asr._submit()

    _, kwargs = asr.client.audio.transcriptions.create.call_args
    assert "extra_body" not in kwargs


def test_auto_language_omits_language_param():
    """language 为空串表示自动检测，请求中不应出现 language 字段。"""
    asr = _make_asr(language="")
    asr.client = MagicMock()
    asr.client.audio.transcriptions.create.return_value.to_dict.return_value = {
        "segments": []
    }

    asr._submit()

    _, kwargs = asr.client.audio.transcriptions.create.call_args
    assert "language" not in kwargs


def test_cache_key_includes_vad_settings():
    """缓存键必须包含 VAD 参数，否则改配置会命中旧结果。"""
    off = _make_asr(vad_filter=False)._get_key()
    on = _make_asr(vad_filter=True)._get_key()
    assert off != on
    assert "vad0.5-500" in on


def test_cache_key_includes_prompt():
    """缓存键必须包含 prompt，否则带 prompt 的结果会污染无 prompt 的请求。"""
    a = _make_asr(prompt="")._get_key()
    b = _make_asr(prompt="自定义提示")._get_key()
    assert a != b
