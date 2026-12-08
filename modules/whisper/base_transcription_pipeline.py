import os
import uuid
import whisper
import ctranslate2
import gradio as gr
import torchaudio
from abc import ABC, abstractmethod
from typing import BinaryIO, Union, Tuple, List, Callable, Optional, Dict
import numpy as np
from datetime import datetime
from faster_whisper.vad import VadOptions
import gc
from copy import deepcopy
import time
import threading

from modules.uvr.music_separator import MusicSeparator
from modules.utils.paths import (WHISPER_MODELS_DIR, DIARIZATION_MODELS_DIR, OUTPUT_DIR, DEFAULT_PARAMETERS_CONFIG_PATH,
                                 UVR_MODELS_DIR)
from modules.utils.constants import *
from modules.utils.logger import get_logger
from modules.utils.subtitle_manager import *
from modules.utils.youtube_manager import get_ytdata, get_ytaudio
from modules.utils.rutube_manager import get_rutube_metas, get_rutube_audio
from modules.utils.files_manager import get_media_files, format_gradio_files, load_yaml, save_yaml, read_file
from modules.utils.audio_manager import validate_audio
from modules.whisper.data_classes import *
from modules.diarize.diarizer import Diarizer
from modules.vad.silero_vad import SileroVAD


logger = get_logger()


class RealtimeSession:
    """Per-browser realtime mic session (isolated transcript + audio buffer)."""

    __slots__ = (
        "lock",
        "committed",
        "partial",
        "silent_chunks",
        "busy",
        "audio",
        "committed_samples",
        "last_active",
    )

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.committed = ""
        self.partial = ""
        self.silent_chunks = 0
        self.busy = False
        self.audio = np.zeros(0, dtype=np.float32)
        self.committed_samples = 0
        self.last_active = time.time()

    def touch(self) -> None:
        self.last_active = time.time()

    def reset_transcript(self) -> None:
        self.committed = ""
        self.partial = ""
        self.silent_chunks = 0
        self.busy = False
        self.audio = np.zeros(0, dtype=np.float32)
        self.committed_samples = 0
        self.touch()


class BaseTranscriptionPipeline(ABC):
    # Shared across pipeline instances in this process so GigaAM/Whisper switch
    # keeps the same browser session, and multiple users stay isolated by id.
    _rt_sessions: Dict[str, RealtimeSession] = {}
    _rt_sessions_lock = threading.Lock()
    _rt_infer_sema: Optional[threading.Semaphore] = None
    _rt_infer_sema_lock = threading.Lock()
    _rt_session_ttl_sec = float(os.environ.get("WHISPER_RT_SESSION_TTL", "1800"))

    def __init__(self,
                 model_dir: str = WHISPER_MODELS_DIR,
                 diarization_model_dir: str = DIARIZATION_MODELS_DIR,
                 uvr_model_dir: str = UVR_MODELS_DIR,
                 output_dir: str = OUTPUT_DIR,
                 ):
        self.model_dir = model_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        self.diarizer = Diarizer(
            model_dir=diarization_model_dir
        )
        self.vad = SileroVAD()
        self.music_separator = MusicSeparator(
            model_dir=uvr_model_dir,
            output_dir=os.path.join(output_dir, "UVR")
        )

        self.model = None
        self.current_model_size = None
        self.available_models = whisper.available_models()
        self.available_langs = sorted(list(whisper.tokenizer.LANGUAGES.values()))
        self.device = self.get_device()
        self.available_compute_types = self.get_available_compute_type()
        self.current_compute_type = self.get_compute_type()
        # Serialize model load/infer on this backend (weights are not thread-safe).
        self._rt_model_lock = threading.Lock()
        self._ensure_rt_infer_sema()

    @abstractmethod
    def transcribe(self,
                   audio: Union[str, BinaryIO, np.ndarray],
                   progress: gr.Progress = gr.Progress(),
                   progress_callback: Optional[Callable] = None,
                   *whisper_params,
                   ):
        """Inference whisper model to transcribe"""
        pass

    @abstractmethod
    def update_model(self,
                     model_size: str,
                     compute_type: str,
                     progress: gr.Progress = gr.Progress()
                     ):
        """Initialize whisper model"""
        pass

    def run(self,
            audio: Union[str, BinaryIO, np.ndarray],
            progress: gr.Progress = gr.Progress(),
            file_format: str = "SRT",
            add_timestamp: bool = True,
            progress_callback: Optional[Callable] = None,
            *pipeline_params,
            ) -> Tuple[List[Segment], float]:
        """
        Run transcription with conditional pre-processing and post-processing.
        The VAD will be performed to remove noise from the audio input in pre-processing, if enabled.
        The diarization will be performed in post-processing, if enabled.
        Due to the integration with gradio, the parameters have to be specified with a `*` wildcard.

        Parameters
        ----------
        audio: Union[str, BinaryIO, np.ndarray]
            Audio input. This can be file path or binary type.
        progress: gr.Progress
            Indicator to show progress directly in gradio.
        file_format: str
            Subtitle file format between ["SRT", "WebVTT", "txt", "lrc"]
        add_timestamp: bool
            Whether to add a timestamp at the end of the filename.
        progress_callback: Optional[Callable]
            callback function to show progress. Can be used to update progress in the backend.

        *pipeline_params: tuple
            Parameters for the transcription pipeline. This will be dealt with "TranscriptionPipelineParams" data class.
            This must be provided as a List with * wildcard because of the integration with gradio.
            See more info at : https://github.com/gradio-app/gradio/issues/2471

        Returns
        ----------
        segments_result: List[Segment]
            list of Segment that includes start, end timestamps and transcribed text
        elapsed_time: float
            elapsed time for running
        """
        start_time = time.time()

        if not validate_audio(audio):
            return [Segment()], 0

        params = TranscriptionPipelineParams.from_list(list(pipeline_params))
        params = self.validate_gradio_values(params)
        bgm_params, vad_params, whisper_params, diarization_params = params.bgm_separation, params.vad, params.whisper, params.diarization

        if bgm_params.is_separate_bgm:
            music, audio, _ = self.music_separator.separate(
                audio=audio,
                model_name=bgm_params.uvr_model_size,
                device=bgm_params.uvr_device,
                segment_size=bgm_params.segment_size,
                save_file=bgm_params.save_file,
                progress=progress
            )

            if audio.ndim >= 2:
                audio = audio.mean(axis=1)
                if self.music_separator.audio_info is None:
                    origin_sample_rate = 16000
                else:
                    origin_sample_rate = self.music_separator.audio_info.sample_rate
                audio = self.resample_audio(audio=audio, original_sample_rate=origin_sample_rate)

            if bgm_params.enable_offload:
                self.music_separator.offload()
            elapsed_time_bgm_sep = time.time() - start_time

        origin_audio = deepcopy(audio)

        if vad_params.vad_filter:
            progress(0.05, desc="Filtering silent parts from audio..")
            vad_options = VadOptions(
                threshold=vad_params.threshold,
                min_speech_duration_ms=vad_params.min_speech_duration_ms,
                max_speech_duration_s=vad_params.max_speech_duration_s,
                min_silence_duration_ms=vad_params.min_silence_duration_ms,
                speech_pad_ms=vad_params.speech_pad_ms
            )

            vad_processed, speech_chunks = self.vad.run(
                audio=audio,
                vad_parameters=vad_options,
                progress=progress
            )

            if vad_processed.size > 0:
                audio = vad_processed
            else:
                vad_params.vad_filter = False

        result, elapsed_time_transcription = self.transcribe(
            audio,
            progress,
            progress_callback,
            *whisper_params.to_list()
        )
        if whisper_params.enable_offload:
            self.offload()

        if vad_params.vad_filter:
            restored_result = self.vad.restore_speech_timestamps(
                segments=result,
                speech_chunks=speech_chunks,
            )
            if restored_result:
                result = restored_result
            else:
                logger.info("VAD detected no speech segments in the audio.")

        if diarization_params.is_diarize:
            progress(0.99, desc="Diarizing speakers..")
            result, elapsed_time_diarization = self.diarizer.run(
                audio=origin_audio,
                use_auth_token=diarization_params.hf_token if diarization_params.hf_token else os.environ.get("HF_TOKEN"),
                transcribed_result=result,
                device=diarization_params.diarization_device
            )
            if diarization_params.enable_offload:
                self.diarizer.offload()

        self.cache_parameters(
            params=params,
            file_format=file_format,
            add_timestamp=add_timestamp
        )

        if not result:
            logger.info(f"Whisper did not detected any speech segments in the audio.")
            result = [Segment()]

        progress(1.0, desc="Finished.")
        total_elapsed_time = time.time() - start_time
        return result, total_elapsed_time

    def transcribe_file(self,
                        files: Optional[List] = None,
                        input_folder_path: Optional[str] = None,
                        include_subdirectory: Optional[str] = None,
                        save_same_dir: Optional[str] = None,
                        file_format: str = "SRT",
                        add_timestamp: bool = True,
                        progress=gr.Progress(),
                        *pipeline_params,
                        ) -> Tuple[str, List]:
        """
        Write subtitle file from Files

        Parameters
        ----------
        files: list
            List of files to transcribe from gr.Files()
        input_folder_path: Optional[str]
            Input folder path to transcribe from gr.Textbox(). If this is provided, `files` will be ignored and
            this will be used instead.
        include_subdirectory: Optional[str]
            When using `input_folder_path`, whether to include all files in the subdirectory or not
        save_same_dir: Optional[str]
            When using `input_folder_path`, whether to save output in the same directory as inputs or not, in addition
            to the original output directory. This feature is only available when using `input_folder_path`, because
            gradio only allows to use cached file path in the function yet.
        file_format: str
            Subtitle File format to write from gr.Dropdown(). Supported format: [SRT, WebVTT, txt]
        add_timestamp: bool
            Boolean value from gr.Checkbox() that determines whether to add a timestamp at the end of the subtitle filename.
        progress: gr.Progress
            Indicator to show progress directly in gradio.
        *pipeline_params: tuple
            Parameters for the transcription pipeline. This will be dealt with "TranscriptionPipelineParams" data class

        Returns
        ----------
        result_str:
            Result of transcription to return to gr.Textbox()
        result_file_path:
            Output file path to return to gr.Files()
        """
        try:
            params = TranscriptionPipelineParams.from_list(list(pipeline_params))
            writer_options = {
                "highlight_words": True if params.whisper.word_timestamps else False
            }

            if input_folder_path:
                files = get_media_files(input_folder_path, include_sub_directory=include_subdirectory)
            if isinstance(files, str):
                files = [files]
            if files and isinstance(files[0], gr.utils.NamedString):
                files = [file.name for file in files]

            files_info = {}
            for file in files:
                transcribed_segments, time_for_task = self.run(
                    file,
                    progress,
                    file_format,
                    add_timestamp,
                    None,
                    *pipeline_params,
                )

                file_name, file_ext = os.path.splitext(os.path.basename(file))
                if save_same_dir and input_folder_path:
                    output_dir = os.path.dirname(file)
                    subtitle, file_path = generate_file(
                        output_dir=output_dir,
                        output_file_name=file_name,
                        output_format=file_format,
                        result=transcribed_segments,
                        add_timestamp=add_timestamp,
                        **writer_options
                    )

                subtitle, file_path = generate_file(
                    output_dir=self.output_dir,
                    output_file_name=file_name,
                    output_format=file_format,
                    result=transcribed_segments,
                    add_timestamp=add_timestamp,
                    **writer_options
                )
                files_info[file_name] = {"subtitle": read_file(file_path), "time_for_task": time_for_task, "path": file_path}

            total_result = ''
            total_time = 0
            for file_name, info in files_info.items():
                total_result += '------------------------------------\n'
                total_result += f'{file_name}\n\n'
                total_result += f'{info["subtitle"]}'
                total_time += info["time_for_task"]

            result_str = f"Done in {self.format_time(total_time)}! Subtitle is in the outputs folder.\n\n{total_result}"
            result_file_path: List[str] = [os.path.abspath(info["path"]) for info in files_info.values()]

            return result_str, result_file_path

        except Exception as e:
            raise RuntimeError(f"Error transcribing file: {e}") from e

    def transcribe_mic(self,
                       mic_audio: str,
                       file_format: str = "SRT",
                       add_timestamp: bool = True,
                       progress=gr.Progress(),
                       *pipeline_params,
                       ) -> Tuple[str, List[str]]:
        """
        Write subtitle file from microphone.

        Returns
        -------
        Tuple[str, List[str]]
            (result_str for gr.Textbox(), list of output file paths for gr.Files())
        """
        if mic_audio is None or (isinstance(mic_audio, str) and not mic_audio.strip()):
            return "No recording yet — press Record, speak, then Stop, then GENERATE.", []

        try:
            params = TranscriptionPipelineParams.from_list(list(pipeline_params))
            writer_options = {
                "highlight_words": True if params.whisper.word_timestamps else False
            }

            progress(0.05, desc="Loading Audio..")
            transcribed_segments, time_for_task = self.run(
                mic_audio,
                progress,
                file_format,
                add_timestamp,
                None,
                *pipeline_params,
            )
            progress(1, desc="Completed!")

            file_name = "Mic"
            subtitle, file_path = generate_file(
                output_dir=self.output_dir,
                output_file_name=file_name,
                output_format=file_format,
                result=transcribed_segments,
                add_timestamp=add_timestamp,
                **writer_options
            )

            result_str = f"Done in {self.format_time(time_for_task)}! Subtitle file is in the outputs folder.\n\n{subtitle}"
            paths: List[str] = [os.path.abspath(file_path)] if file_path else []
            return result_str, paths
        except Exception as e:
            raise RuntimeError(f"Error transcribing mic: {e}") from e

    @classmethod
    def _ensure_rt_infer_sema(cls) -> None:
        if cls._rt_infer_sema is not None:
            return
        with cls._rt_infer_sema_lock:
            if cls._rt_infer_sema is None:
                # Default 1: one ASR job at a time (GPU-safe). Raise via env if needed.
                n = max(1, int(os.environ.get("WHISPER_RT_MAX_PARALLEL", "1")))
                cls._rt_infer_sema = threading.Semaphore(n)
                logger.info("Realtime ASR parallel slots: %s", n)

    @classmethod
    def _rt_purge_stale_sessions(cls) -> None:
        ttl = cls._rt_session_ttl_sec
        now = time.time()
        with cls._rt_sessions_lock:
            dead = [sid for sid, s in cls._rt_sessions.items() if (now - s.last_active) > ttl]
            for sid in dead:
                cls._rt_sessions.pop(sid, None)
        if dead:
            logger.info("Purged %s idle realtime session(s)", len(dead))

    @classmethod
    def _rt_get_or_create_session(cls, session_id: Optional[str]) -> Tuple[str, RealtimeSession]:
        cls._rt_purge_stale_sessions()
        with cls._rt_sessions_lock:
            if session_id and session_id in cls._rt_sessions:
                sess = cls._rt_sessions[session_id]
                sess.touch()
                return session_id, sess
            new_id = uuid.uuid4().hex
            sess = RealtimeSession()
            cls._rt_sessions[new_id] = sess
            logger.info(
                "Realtime session created id=%s active=%s",
                new_id[:8],
                len(cls._rt_sessions),
            )
            return new_id, sess

    @classmethod
    def _rt_drop_session(cls, session_id: Optional[str]) -> None:
        if not session_id:
            return
        with cls._rt_sessions_lock:
            cls._rt_sessions.pop(session_id, None)

    def preload_realtime_model(
        self,
        model_size: str,
        progress: gr.Progress = gr.Progress(track_tqdm=True),
    ) -> str:
        """Load ASR weights into memory before live recording starts."""
        compute_type = getattr(self, "current_compute_type", "float16") or "float16"
        with self._rt_model_lock:
            self.update_model(model_size, compute_type, progress)
        device = getattr(self, "device", "unknown")
        return f"Model ready: {model_size} (device={device})"

    def clear_realtime_transcript(self, stream_state: Optional[dict] = None) -> Tuple[Optional[dict], str]:
        """Reset this browser session's realtime transcript (Clear button)."""
        session_id = None
        if isinstance(stream_state, dict):
            session_id = stream_state.get("session_id")
        self._rt_drop_session(session_id)
        return None, ""

    @staticmethod
    def _rt_display_text(committed: str, partial: str) -> str:
        committed = (committed or "").strip()
        partial = (partial or "").strip()
        if not committed:
            return partial
        if not partial:
            return committed
        # Avoid "hello hello" when partial already ends the committed string.
        if committed.endswith(partial):
            return committed
        if partial.startswith(committed):
            return partial
        return f"{committed} {partial}".strip()

    @staticmethod
    def _rt_commit_partial(sess: RealtimeSession) -> int:
        """
        Append current partial to committed and mark all current audio as committed.
        Returns the new committed_samples cursor.
        """
        partial = (sess.partial or "").strip()
        if partial:
            committed = (sess.committed or "").strip()
            if not committed:
                sess.committed = partial
            elif committed.endswith(partial):
                pass
            elif partial.startswith(committed):
                sess.committed = partial
            else:
                sess.committed = f"{committed} {partial}".strip()
        sess.partial = ""
        return int(sess.audio.shape[0])

    def transcribe_mic_realtime(
        self,
        new_chunk,
        stream_state: Optional[dict],
        model_size: str = "large-v2",
        lang=None,
        is_translate: bool = False,
    ) -> Tuple[Optional[dict], str]:
        """
        Incremental microphone transcription for Gradio ``Audio.stream``.

        Must return quickly: if this handler blocks, Gradio drops live chunks.
        Each browser tab has its own ``RealtimeSession`` (multi-user safe).
        ASR jobs are limited by ``WHISPER_RT_MAX_PARALLEL`` (default 1).

        Returns ``(state, transcript)`` where state only carries ``session_id``.
        """
        import torch

        prev_id = stream_state.get("session_id") if isinstance(stream_state, dict) else None
        session_id, sess = self._rt_get_or_create_session(prev_id)
        client_state = {"session_id": session_id}

        def _current_display() -> str:
            with sess.lock:
                return self._rt_display_text(sess.committed, sess.partial)

        if new_chunk is None:
            return client_state, _current_display()

        # Gradio may yield (sample_rate, ndarray) or a temporary filepath per chunk.
        sr = 16000
        data = None
        if isinstance(new_chunk, (tuple, list)) and len(new_chunk) == 2:
            sr, data = new_chunk
        elif isinstance(new_chunk, str) and os.path.isfile(new_chunk):
            try:
                import soundfile as sf
                data, sr = sf.read(new_chunk, always_2d=False)
            except Exception as e:
                logger.warning("Failed to read streamed audio chunk: %s", e)
                return client_state, _current_display()
        elif isinstance(new_chunk, np.ndarray):
            data = new_chunk
        else:
            logger.warning("Unexpected realtime chunk type: %s", type(new_chunk))
            return client_state, _current_display()

        if data is None:
            return client_state, _current_display()

        y = np.asarray(data)
        if y.size == 0:
            return client_state, _current_display()
        if y.ndim > 1:
            y = y.mean(axis=1)
        # Scale integer PCM to float, but do NOT peak-normalize per chunk.
        if np.issubdtype(y.dtype, np.integer):
            y = y.astype(np.float32) / float(np.iinfo(y.dtype).max)
        else:
            y = y.astype(np.float32)

        raw_peak = float(np.max(np.abs(y))) if y.size else 0.0

        target_sr = 16000
        if int(sr) != target_sr:
            wav = torch.from_numpy(y).unsqueeze(0)
            y = torchaudio.functional.resample(wav, int(sr), target_sr).squeeze(0).numpy()

        chunk_sec = float(y.shape[0]) / float(target_sr)

        with sess.lock:
            busy = sess.busy
            logger.info(
                "Realtime mic chunk session=%s sr=%s samples=%s (%.2fs) peak=%.4f busy=%s",
                session_id[:8],
                sr,
                y.shape[0],
                chunk_sec,
                raw_peak,
                busy,
            )

            # Chunks >> stream_every are usually the full recording flushed on Stop.
            if chunk_sec > 3.0:
                self._rt_commit_partial(sess)
                sess.audio = y.copy()
                sess.committed_samples = 0
            else:
                sess.audio = (
                    np.concatenate([sess.audio, y]) if sess.audio.size else y.copy()
                )

            # Silence → finalize partial so the next phrase starts fresh.
            silence_peak = 0.02
            if raw_peak < silence_peak:
                sess.silent_chunks += 1
            else:
                sess.silent_chunks = 0
            if sess.silent_chunks >= 2 and sess.partial:
                sess.committed_samples = self._rt_commit_partial(sess)

            force_commit_sec = 15.0
            uncommitted_len = int(sess.audio.shape[0]) - int(sess.committed_samples)
            if sess.partial and uncommitted_len >= int(force_commit_sec * target_sr):
                sess.committed_samples = self._rt_commit_partial(sess)

            # Bound memory; NEVER drop audio that still only exists as partial text.
            max_buffer_sec = 60.0
            max_len = int(max_buffer_sec * target_sr)
            if sess.audio.shape[0] > max_len:
                if sess.partial:
                    sess.committed_samples = self._rt_commit_partial(sess)
                drop = sess.audio.shape[0] - max_len
                sess.audio = sess.audio[drop:]
                sess.committed_samples = max(0, sess.committed_samples - drop)

            sess.committed_samples = min(sess.committed_samples, int(sess.audio.shape[0]))
            uncommitted = sess.audio[sess.committed_samples:].copy()
            display = self._rt_display_text(sess.committed, sess.partial)
            sess.touch()

        min_sec = 0.8
        if uncommitted.shape[0] < int(min_sec * target_sr):
            return client_state, display

        lang_value = None
        if lang is not None:
            lang_str = lang.unwrap() if hasattr(lang, "unwrap") else str(lang)
            if lang_str and lang_str != AUTOMATIC_DETECTION.unwrap():
                lang_value = lang_str

        whisper_params = WhisperParams(
            model_size=model_size or "large-v2",
            lang=lang_value,
            is_translate=bool(is_translate),
            enable_offload=False,
            compute_type=getattr(self, "current_compute_type", "float16") or "float16",
        )
        whisper_list = whisper_params.to_list()
        audio_copy = uncommitted

        start_worker = False
        with sess.lock:
            if not sess.busy:
                sess.busy = True
                start_worker = True

        if start_worker:
            def _worker(
                local_sess: RealtimeSession = sess,
                local_audio=audio_copy,
                local_params=whisper_list,
                local_sid: str = session_id,
            ):
                try:
                    self._ensure_rt_infer_sema()
                    with self._rt_infer_sema:
                        with self._rt_model_lock:
                            segments, _elapsed = self.transcribe(
                                local_audio,
                                gr.Progress(track_tqdm=False),
                                None,
                                *local_params,
                            )
                    text = " ".join(
                        (seg.text or "").strip()
                        for seg in segments
                        if getattr(seg, "text", None)
                    ).strip()
                    with local_sess.lock:
                        if text:
                            local_sess.partial = text
                            logger.info(
                                "Realtime partial session=%s (%s chars); committed=%s",
                                local_sid[:8],
                                len(text),
                                len(local_sess.committed),
                            )
                        local_sess.touch()
                except Exception as e:
                    logger.exception(
                        "Realtime mic transcription failed session=%s: %s",
                        local_sid[:8],
                        e,
                    )
                finally:
                    with local_sess.lock:
                        local_sess.busy = False

            threading.Thread(target=_worker, daemon=True).start()

        return client_state, _current_display()

    def transcribe_youtube(self,
                           youtube_link: str,
                           file_format: str = "SRT",
                           add_timestamp: bool = True,
                           progress=gr.Progress(),
                           *pipeline_params,
                           ) -> Tuple[str, str]:
        """
        Write subtitle file from Youtube

        Parameters
        ----------
        youtube_link: str
            URL of the Youtube video to transcribe from gr.Textbox()
        file_format: str
            Subtitle File format to write from gr.Dropdown(). Supported format: [SRT, WebVTT, txt]
        add_timestamp: bool
            Boolean value from gr.Checkbox() that determines whether to add a timestamp at the end of the filename.
        progress: gr.Progress
            Indicator to show progress directly in gradio.
        *pipeline_params: tuple
            Parameters related with whisper. This will be dealt with "WhisperParameters" data class

        Returns
        ----------
        result_str:
            Result of transcription to return to gr.Textbox()
        result_file_path:
            Output file path to return to gr.Files()
        """
        try:
            params = TranscriptionPipelineParams.from_list(list(pipeline_params))
            writer_options = {
                "highlight_words": True if params.whisper.word_timestamps else False
            }

            progress(0.05, desc="Loading Audio from Youtube..")
            yt = get_ytdata(youtube_link)
            audio = get_ytaudio(yt)

            transcribed_segments, time_for_task = self.run(
                audio,
                progress,
                file_format,
                add_timestamp,
                None,
                *pipeline_params,
            )

            progress(1, desc="Completed!")

            file_name = safe_filename(yt.title)
            subtitle, file_path = generate_file(
                output_dir=self.output_dir,
                output_file_name=file_name,
                output_format=file_format,
                result=transcribed_segments,
                add_timestamp=add_timestamp,
                **writer_options
            )

            result_str = f"Done in {self.format_time(time_for_task)}! Subtitle file is in the outputs folder.\n\n{subtitle}"

            if os.path.exists(audio):
                os.remove(audio)

            return result_str, file_path

        except Exception as e:
            raise RuntimeError(f"Error transcribing youtube: {e}") from e

    def transcribe_rutube(self,
                         rutube_link: str,
                         file_format: str = "SRT",
                         add_timestamp: bool = True,
                         progress=gr.Progress(),
                         *pipeline_params,
                         ) -> Tuple[str, List[str]]:
        """
        Write subtitle file from Rutube video.

        Returns
        -------
        Tuple[str, List[str]]
            (result_str for gr.Textbox(), list of output file paths for gr.Files())
        """
        try:
            params = TranscriptionPipelineParams.from_list(list(pipeline_params))
            writer_options = {
                "highlight_words": True if params.whisper.word_timestamps else False
            }

            progress(0.05, desc="Loading Audio from Rutube..")
            audio = get_rutube_audio(rutube_link)
            if not audio or not os.path.isfile(audio):
                raise RuntimeError("Failed to get audio from Rutube link")

            transcribed_segments, time_for_task = self.run(
                audio,
                progress,
                file_format,
                add_timestamp,
                None,
                *pipeline_params,
            )

            progress(1, desc="Completed!")
            try:
                _, title, _ = get_rutube_metas(rutube_link)
            except Exception:
                title = "Rutube"
            file_name = safe_filename(title) if title else "Rutube"

            subtitle, file_path = generate_file(
                output_dir=self.output_dir,
                output_file_name=file_name,
                output_format=file_format,
                result=transcribed_segments,
                add_timestamp=add_timestamp,
                **writer_options
            )

            result_str = f"Done in {self.format_time(time_for_task)}! Subtitle file is in the outputs folder.\n\n{subtitle}"

            if os.path.exists(audio):
                os.remove(audio)

            paths: List[str] = [os.path.abspath(file_path)] if file_path else []
            return result_str, paths

        except Exception as e:
            raise RuntimeError(f"Error transcribing rutube: {e}") from e

    def get_compute_type(self):
        if "float16" in self.available_compute_types:
            return "float16"
        if "float32" in self.available_compute_types:
            return "float32"
        else:
            return self.available_compute_types[0]

    def get_available_compute_type(self):
        if self.device == "cuda":
            return list(ctranslate2.get_supported_compute_types("cuda"))
        else:
            return list(ctranslate2.get_supported_compute_types("cpu"))

    def offload(self):
        """Offload the model and free up the memory"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_max_memory_allocated()
        if self.device == "xpu":
            torch.xpu.empty_cache()
            torch.xpu.reset_accumulated_memory_stats()
            torch.xpu.reset_peak_memory_stats()
        gc.collect()

    @staticmethod
    def format_time(elapsed_time: float) -> str:
        """
        Get {hours} {minutes} {seconds} time format string

        Parameters
        ----------
        elapsed_time: str
            Elapsed time for transcription

        Returns
        ----------
        Time format string
        """
        hours, rem = divmod(elapsed_time, 3600)
        minutes, seconds = divmod(rem, 60)

        time_str = ""
        if hours:
            time_str += f"{hours} hours "
        if minutes:
            time_str += f"{minutes} minutes "
        seconds = round(seconds)
        time_str += f"{seconds} seconds"

        return time_str.strip()

    @staticmethod
    def get_device():
        if torch.cuda.is_available():
            return "cuda"
        if torch.xpu.is_available():
            return "xpu"
        elif torch.backends.mps.is_available():
            if not BaseTranscriptionPipeline.is_sparse_api_supported():
                # Device `SparseMPS` is not supported for now. See : https://github.com/pytorch/pytorch/issues/87886
                return "cpu"
            return "mps"
        else:
            return "cpu"

    @staticmethod
    def is_sparse_api_supported():
        if not torch.backends.mps.is_available():
            return False

        try:
            device = torch.device("mps")
            sparse_tensor = torch.sparse_coo_tensor(
                indices=torch.tensor([[0, 1], [2, 3]]),
                values=torch.tensor([1, 2]),
                size=(4, 4),
                device=device
            )
            return True
        except RuntimeError:
            return False

    @staticmethod
    def remove_input_files(file_paths: List[str]):
        """Remove gradio cached files"""
        if not file_paths:
            return

        for file_path in file_paths:
            if file_path and os.path.exists(file_path):
                os.remove(file_path)

    @staticmethod
    def validate_gradio_values(params: TranscriptionPipelineParams):
        """
        Validate gradio specific values that can't be displayed as None in the UI.
        Related issue : https://github.com/gradio-app/gradio/issues/8723
        """
        if params.whisper.lang is None:
            pass
        elif params.whisper.lang == AUTOMATIC_DETECTION:
            params.whisper.lang = None
        else:
            language_code_dict = {value: key for key, value in whisper.tokenizer.LANGUAGES.items()}
            params.whisper.lang = language_code_dict[params.whisper.lang]

        if params.whisper.initial_prompt == GRADIO_NONE_STR:
            params.whisper.initial_prompt = None
        if params.whisper.prefix == GRADIO_NONE_STR:
            params.whisper.prefix = None
        if params.whisper.hotwords == GRADIO_NONE_STR:
            params.whisper.hotwords = None
        if params.whisper.max_new_tokens == GRADIO_NONE_NUMBER_MIN:
            params.whisper.max_new_tokens = None
        if params.whisper.hallucination_silence_threshold == GRADIO_NONE_NUMBER_MIN:
            params.whisper.hallucination_silence_threshold = None
        if params.whisper.language_detection_threshold == GRADIO_NONE_NUMBER_MIN:
            params.whisper.language_detection_threshold = None
        if params.vad.max_speech_duration_s == GRADIO_NONE_NUMBER_MAX:
            params.vad.max_speech_duration_s = float('inf')
        return params

    @staticmethod
    def cache_parameters(
        params: TranscriptionPipelineParams,
        file_format: str = "SRT",
        add_timestamp: bool = True
    ):
        """Cache parameters to the yaml file"""
        cached_params = load_yaml(DEFAULT_PARAMETERS_CONFIG_PATH)
        param_to_cache = params.to_dict()

        cached_yaml = {**cached_params, **param_to_cache}
        cached_yaml["whisper"]["add_timestamp"] = add_timestamp
        cached_yaml["whisper"]["file_format"] = file_format

        supress_token = cached_yaml["whisper"].get("suppress_tokens", None)
        if supress_token and isinstance(supress_token, list):
            cached_yaml["whisper"]["suppress_tokens"] = str(supress_token)

        if cached_yaml["whisper"].get("lang", None) is None:
            cached_yaml["whisper"]["lang"] = AUTOMATIC_DETECTION.unwrap()
        else:
            language_dict = whisper.tokenizer.LANGUAGES
            cached_yaml["whisper"]["lang"] = language_dict[cached_yaml["whisper"]["lang"]]

        if cached_yaml["vad"].get("max_speech_duration_s", float('inf')) == float('inf'):
            cached_yaml["vad"]["max_speech_duration_s"] = GRADIO_NONE_NUMBER_MAX

        if cached_yaml is not None and cached_yaml:
            save_yaml(cached_yaml, DEFAULT_PARAMETERS_CONFIG_PATH)

    @staticmethod
    def resample_audio(audio: Union[str, np.ndarray],
                       new_sample_rate: int = 16000,
                       original_sample_rate: Optional[int] = None,) -> np.ndarray:
        """Resamples audio to 16k sample rate, standard on Whisper model"""
        if isinstance(audio, str):
            audio, original_sample_rate = torchaudio.load(audio)
        else:
            if original_sample_rate is None:
                raise ValueError("original_sample_rate must be provided when audio is numpy array.")
            audio = torch.from_numpy(audio)
        resampler = torchaudio.transforms.Resample(orig_freq=original_sample_rate, new_freq=new_sample_rate)
        resampled_audio = resampler(audio).numpy()
        return resampled_audio
