from typing import Any, Callable, List, Optional, Union

from openai import OpenAI

from videocaptioner.core.llm.client import normalize_base_url

from ..utils.logger import setup_logger
from .asr_data import ASRDataSeg
from .base import BaseASR

logger = setup_logger("whisper_api")


class WhisperAPI(BaseASR):
    """OpenAI-compatible Whisper API implementation.

    Supports any OpenAI-compatible ASR API endpoint.
    """

    def __init__(
        self,
        audio_input: Union[str, bytes],
        whisper_model: str,
        need_word_time_stamp: bool = False,
        language: str = "zh",
        prompt: str = "",
        base_url: str = "",
        api_key: str = "",
        use_cache: bool = False,
        vad_filter: bool = False,
        vad_threshold: float = 0.5,
        vad_silence_duration_ms: int = 500,
    ):
        """Initialize Whisper API.

        Args:
            audio_input: Path to audio file or raw audio bytes
            whisper_model: Model name
            need_word_time_stamp: Return word-level timestamps
            language: Language code (default: zh)
            prompt: Initial prompt for model
            base_url: API base URL
            api_key: API key
            use_cache: Enable caching
            vad_filter: Ask the server to merge speech by VAD instead of cutting
                on every silence. Only effective on servers implementing it.
            vad_threshold: VAD speech probability threshold.
            vad_silence_duration_ms: Silence needed to close a speech segment.
        """
        super().__init__(audio_input, use_cache)

        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key.strip()

        if not self.base_url or not self.api_key:
            raise ValueError("Whisper BASE_URL and API_KEY must be set")

        self.model = whisper_model
        self.language = language
        self.prompt = prompt
        self.need_word_time_stamp = need_word_time_stamp
        self.vad_filter = vad_filter
        self.vad_threshold = vad_threshold
        self.vad_silence_duration_ms = vad_silence_duration_ms

        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def _run(
        self, callback: Optional[Callable[[int, str], None]] = None, **kwargs: Any
    ) -> dict:
        """Execute ASR via API."""
        return self._submit()

    def _make_segments(self, resp_data: dict) -> List[ASRDataSeg]:
        """Convert API response to segments."""
        if self.need_word_time_stamp and "words" in resp_data:
            return [
                ASRDataSeg(
                    text=word["word"],
                    start_time=int(float(word["start"]) * 1000),
                    end_time=int(float(word["end"]) * 1000),
                )
                for word in resp_data["words"]
            ]
        else:
            return [
                ASRDataSeg(
                    text=seg["text"].strip(),
                    start_time=int(float(seg["start"]) * 1000),
                    end_time=int(float(seg["end"]) * 1000),
                )
                for seg in resp_data["segments"]
            ]

    def _get_key(self) -> str:
        """Get cache key including model, language and VAD settings."""
        vad = (f"-vad{self.vad_threshold:g}-{self.vad_silence_duration_ms}"
               if self.vad_filter else "")
        return f"{self.crc32_hex}-{self.model}-{self.language}-{self.prompt}{vad}"

    def _submit(self) -> dict:
        """Submit audio for transcription."""
        try:
            if self.language == "zh" and not self.prompt:
                self.prompt = "你好，我们需要使用简体中文，以下是普通话的句子"

            if not self.base_url:
                raise ValueError("Whisper BASE_URL must be set")

            api_kwargs: dict[str, Any] = {
                "model": self.model,
                "response_format": "verbose_json",
                "file": ("audio.mp3", self.file_binary or b"", "audio/mp3"),
                "prompt": self.prompt,
                "timestamp_granularities": ["word", "segment"],
            }
            # 空字符串表示自动检测，不传 language 参数让 API 自行判断
            if self.language:
                api_kwargs["language"] = self.language

            if self.vad_filter:
                # OpenAI SDK 只透传已知字段，服务端扩展参数须经由 extra_body。
                # server_vad 由支持它的实现（如 whisper-asr-webservice）消费；
                # 不支持的服务端会忽略未知字段，不影响原有行为。
                api_kwargs["extra_body"] = {
                    "chunking_strategy": {
                        "type": "server_vad",
                        "threshold": self.vad_threshold,
                        "silence_duration_ms": self.vad_silence_duration_ms,
                    }
                }

            completion = self.client.audio.transcriptions.create(**api_kwargs)
            if isinstance(completion, str):
                raise ValueError(
                    "WhisperAPI returned type error, please check your base URL."
                )
            return completion.to_dict()
        except Exception:
            logger.exception("WhisperAPI failed")
            raise
