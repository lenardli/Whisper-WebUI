"""
GigaAM-v3 (ai-sage/GigaAM-v3) inference for transcription.
Uses Hugging Face Transformers with trust_remote_code; supports file and microphone input.
"""
import os
from load_dotenv import load_dotenv
import time
import tempfile
from typing import BinaryIO, Union, Tuple, List, Callable, Optional
import numpy as np
import gradio as gr

from modules.utils.paths import DIARIZATION_MODELS_DIR, UVR_MODELS_DIR, OUTPUT_DIR
from modules.whisper.data_classes import Segment, WhisperParams
from modules.whisper.base_transcription_pipeline import BaseTranscriptionPipeline
from modules.utils.logger import get_logger

logger = get_logger()

load_dotenv()

HF_TOKEN = os.environ.get("HF_TOKEN") or ""
GIGAAM_MODEL_ID = "ai-sage/GigaAM-v3"
GIGAAM_REVISION = "e2e_rnnt"
GIGAAM_SHORTFORM_LIMIT_SEC = 25.0


class GigaAMInference(BaseTranscriptionPipeline):
    """Transcription pipeline using ai-sage/GigaAM-v3 (Hugging Face)."""

    def __init__(self,
                 model_dir: str = None,
                 diarization_model_dir: str = DIARIZATION_MODELS_DIR,
                 uvr_model_dir: str = UVR_MODELS_DIR,
                 output_dir: str = OUTPUT_DIR,
                 ):
        # GigaAM doesn't use local model_dir for weights (uses HF cache)
        if model_dir is None:
            model_dir = os.path.join(output_dir, "gigaam_models")
        super().__init__(
            model_dir=model_dir,
            diarization_model_dir=diarization_model_dir,
            uvr_model_dir=uvr_model_dir,
            output_dir=output_dir
        )
        self._gigaam_model = None
        self.available_models = [GIGAAM_MODEL_ID]
        self.current_model_size = None
        self.current_compute_type = "float32"

    def transcribe(self,
                   audio: Union[str, BinaryIO, np.ndarray],
                   progress: gr.Progress = gr.Progress(),
                   progress_callback: Optional[Callable] = None,
                   *whisper_params,
                   ) -> Tuple[List[Segment], float]:
        start_time = time.time()
        params = WhisperParams.from_list(list(whisper_params))

        if self._gigaam_model is None or self.current_model_size != params.model_size:
            self.update_model(params.model_size, params.compute_type or "float32", progress)

        # Avoid progress(0)/near-zero: Gradio keeps showing 0% for the whole blocking load.
        self._report_progress(progress, progress_callback, 0.05, "Loading audio..")
        audio_path, cleanup_temp = self._audio_to_path(audio)
        if audio_path is None:
            return [Segment()], 0.0

        try:
            self._report_progress(progress, progress_callback, 0.08, "Reading audio duration..")
            duration = self._get_audio_duration(audio_path)
            use_longform = (
                hasattr(self._gigaam_model, "transcribe_longform")
                and duration > GIGAAM_SHORTFORM_LIMIT_SEC
            )
            if use_longform:
                segments_result = self._transcribe_longform_checked(
                    audio_path, progress, progress_callback
                )
            else:
                self._report_progress(progress, progress_callback, 0.15, "Transcribing..")
                try:
                    text = self._gigaam_infer(lambda: self._gigaam_model.transcribe(audio_path))
                except ValueError as e:
                    # Audio exceeded shortform limit, but duration detection failed.
                    if "transcribe_longform" in str(e) and hasattr(
                        self._gigaam_model, "transcribe_longform"
                    ):
                        segments_result = self._transcribe_longform_checked(
                            audio_path, progress, progress_callback
                        )
                    else:
                        raise
                else:
                    if isinstance(text, str) and text.strip():
                        segments_result = [Segment(
                            start=0.0,
                            end=float(duration) if duration > 0 else 0.0,
                            text=text.strip()
                        )]
                    else:
                        segments_result = [Segment(text="")]
                    self._report_progress(progress, progress_callback, 1.0, "Transcribing..")
        except Exception as e:
            logger.exception("GigaAM transcription failed: %s", e)
            raise RuntimeError(f"GigaAM transcription failed: {e}") from e
        finally:
            if cleanup_temp and audio_path and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except OSError:
                    pass

        elapsed = time.time() - start_time
        return segments_result, elapsed

    @staticmethod
    def _gigaam_infer(fn: Callable):
        """
        Run GigaAM under no_grad but outside torch.inference_mode.

        Gradio / HF may leave inference_mode enabled; GigaAM rotary embeddings then
        raise: "Inference tensors cannot be saved for backward".
        """
        import torch

        with torch.inference_mode(False):
            with torch.no_grad():
                return fn()

    @staticmethod
    def _report_progress(
        progress: gr.Progress,
        progress_callback: Optional[Callable],
        value: float,
        desc: str,
    ) -> None:
        value = min(max(float(value), 0.0), 1.0)
        progress(value, desc=desc)
        if progress_callback is not None:
            progress_callback(value)

    @staticmethod
    def _get_audio_duration(audio_path: str) -> float:
        try:
            import soundfile as sf
            info = sf.info(audio_path)
            if info.duration and info.duration > 0:
                return float(info.duration)
        except Exception:
            pass
        try:
            import torchaudio
            waveform, sr = torchaudio.load(audio_path)
            if sr > 0:
                return float(waveform.shape[-1]) / float(sr)
        except Exception:
            pass
        return 0.0

    def _ensure_hf_token_for_longform(self) -> str:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or HF_TOKEN
        if not token:
            raise RuntimeError(
                "Для длинных аудио (>25с) GigaAM нужен HF_TOKEN с доступом к "
                "pyannote/segmentation-3.0. Примите условия на "
                "https://huggingface.co/pyannote/segmentation-3.0 и передайте "
                "токен через .env или: docker run -e HF_TOKEN=hf_xxx ..."
            )
        os.environ["HF_TOKEN"] = token
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", token)
        return token

    def _transcribe_longform_checked(
        self,
        audio_path: str,
        progress: gr.Progress,
        progress_callback: Optional[Callable],
    ) -> List[Segment]:
        self._ensure_hf_token_for_longform()
        return self._transcribe_longform_with_progress(
            audio_path, progress, progress_callback
        )

    def _transcribe_longform_with_progress(
        self,
        audio_path: str,
        progress: gr.Progress,
        progress_callback: Optional[Callable],
    ) -> List[Segment]:
        """
        Mirror GigaAM transcribe_longform, but report Gradio progress per segment.
        The upstream API only returns after all segments are done, so a direct call
        leaves the UI stuck at 0%.
        """
        import sys
        import torch

        self._report_progress(progress, progress_callback, 0.1, "Segmenting audio..")

        mod = sys.modules.get(type(self._gigaam_model).__module__)
        segment_audio_file = getattr(mod, "segment_audio_file", None) if mod else None
        sample_rate = getattr(mod, "SAMPLE_RATE", 16000) if mod else 16000
        inner = getattr(self._gigaam_model, "model", None)

        if segment_audio_file is None or inner is None:
            # Fallback: black-box longform without mid-progress.
            self._report_progress(progress, progress_callback, 0.2, "Transcribing..")
            utterances = self._gigaam_infer(
                lambda: self._gigaam_model.transcribe_longform(audio_path)
            )
            return self._utterances_to_segments(utterances, progress, progress_callback)

        device = getattr(inner, "_device", next(self._gigaam_model.parameters()).device)
        dtype = getattr(inner, "_dtype", next(self._gigaam_model.parameters()).dtype)
        # VAD/segmentation can take a long time; keep desc distinct from "Loading audio".
        self._report_progress(progress, progress_callback, 0.12, "Segmenting audio (VAD)..")
        segments, boundaries = self._gigaam_infer(
            lambda: segment_audio_file(
                audio_path,
                sample_rate,
                device=device,
            )
        )
        self._report_progress(
            progress,
            progress_callback,
            0.2,
            f"Segmented into {len(segments)} parts..",
        )

        total = max(len(segments), 1)
        segments_result: List[Segment] = []
        for i, (segment, segment_boundaries) in enumerate(zip(segments, boundaries)):
            # clone() → normal tensor (not inference tensor) before GigaAM forward.
            wav = segment.detach().to(device=device, dtype=dtype).clone().unsqueeze(0)
            length = torch.tensor([wav.shape[-1]], device=device, dtype=torch.long)

            def _forward(w=wav, ln=length):
                encoded, encoded_len = inner.forward(w, ln)
                return inner.decoding.decode(inner.head, encoded, encoded_len)[0]

            text = self._gigaam_infer(_forward)
            start_s, end_s = (
                segment_boundaries if len(segment_boundaries) >= 2 else (0.0, 0.0)
            )
            segments_result.append(Segment(
                id=i,
                start=float(start_s),
                end=float(end_s),
                text=text.strip() if isinstance(text, str) and text.strip() else "",
            ))
            # Keep a small headroom for the final "Finished." step in the pipeline.
            progress_n = 0.1 + 0.85 * ((i + 1) / total)
            self._report_progress(
                progress,
                progress_callback,
                progress_n,
                f"Transcribing.. ({i + 1}/{total})",
            )

        self._report_progress(progress, progress_callback, 0.95, "Transcribing..")
        return segments_result

    def _utterances_to_segments(
        self,
        utterances,
        progress: gr.Progress,
        progress_callback: Optional[Callable],
    ) -> List[Segment]:
        segments_result: List[Segment] = []
        total = max(len(utterances), 1)
        for i, utt in enumerate(utterances):
            text = utt.get("transcription", "") if isinstance(utt, dict) else ""
            boundaries = utt.get("boundaries", (0.0, 0.0)) if isinstance(utt, dict) else (0.0, 0.0)
            start_s, end_s = boundaries if len(boundaries) >= 2 else (0.0, 0.0)
            segments_result.append(Segment(
                id=i,
                start=float(start_s),
                end=float(end_s),
                text=text.strip() if text else "",
            ))
            self._report_progress(
                progress,
                progress_callback,
                (i + 1) / total,
                f"Transcribing.. ({i + 1}/{total})",
            )
        return segments_result

    def _audio_to_path(self, audio: Union[str, BinaryIO, np.ndarray]) -> Tuple[Optional[str], bool]:
        """Convert audio input to a file path for GigaAM (it expects path). Returns (path, cleanup_temp)."""
        if isinstance(audio, str) and os.path.isfile(audio):
            return audio, False
        if isinstance(audio, np.ndarray):
            import soundfile as sf
            fd, path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            try:
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                sf.write(path, audio, 16000)
                return path, True
            except Exception as e:
                logger.warning("Failed to write temp audio for GigaAM: %s", e)
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                return None, False
        return None, False

    def update_model(self,
                     model_size: str,
                     compute_type: str,
                     progress: gr.Progress = gr.Progress(track_tqdm=True)):
        if model_size != GIGAAM_MODEL_ID:
            return
        try:
            from concurrent.futures import ThreadPoolExecutor
            from huggingface_hub import snapshot_download
            from transformers import AutoModel
            import torch

            # GigaAM longform/VAD pipeline ожидает HF_TOKEN как строку;
            # пустое значение допустимо, если токен не задан.
            if "HF_TOKEN" not in os.environ:
                os.environ["HF_TOKEN"] = HF_TOKEN
            device = "cuda" if torch.cuda.is_available() else "cpu"

            # Stage 1: ensure weights are in HF cache (tqdm tracked when downloading).
            progress(0.1, desc="Downloading / verifying GigaAM-v3..")
            snapshot_download(
                repo_id=GIGAAM_MODEL_ID,
                revision=GIGAAM_REVISION,
                token=os.environ.get("HF_TOKEN") or None,
            )

            # Stage 2: load into memory. from_pretrained blocks with no callbacks when
            # cached, so pulse progress from this Gradio worker thread while it runs.
            progress(0.35, desc="Loading GigaAM-v3 into memory..")

            def _load():
                return AutoModel.from_pretrained(
                    GIGAAM_MODEL_ID,
                    revision=GIGAAM_REVISION,
                    trust_remote_code=True,
                )

            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_load)
                pulse = 0.35
                while not future.done():
                    pulse = min(pulse + 0.03, 0.75)
                    progress(pulse, desc=f"Loading GigaAM-v3 into memory.. ({int(pulse * 100)}%)")
                    # Short sleeps so the UI can refresh; load continues in the worker.
                    time.sleep(0.8)
                model = future.result()

            progress(0.8, desc=f"Moving GigaAM-v3 to {device}..")
            self._gigaam_model = model.to(device)
            self._gigaam_model = self._gigaam_model.float()
            self._gigaam_model.eval()
            for p in self._gigaam_model.parameters():
                p.requires_grad_(False)
            self.current_model_size = GIGAAM_MODEL_ID
            self.current_compute_type = compute_type
            progress(0.95, desc="GigaAM-v3 loaded")
            logger.info("GigaAM-v3 loaded successfully on %s.", device)
        except Exception as e:
            logger.exception("Failed to load GigaAM-v3: %s", e)
            raise RuntimeError(f"Failed to load GigaAM-v3: {e}") from e

    def offload(self):
        """Offload the model and free memory."""
        if self._gigaam_model is not None:
            del self._gigaam_model
            self._gigaam_model = None
        import gc
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
