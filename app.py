import os
import argparse
import platform
import subprocess
import shutil
import time
import uuid
import threading
from typing import Optional
import gradio as gr
from gradio_i18n import Translate, gettext as _
import yaml

from modules.utils.paths import (FASTER_WHISPER_MODELS_DIR, DIARIZATION_MODELS_DIR, OUTPUT_DIR, WHISPER_MODELS_DIR,
                                 INSANELY_FAST_WHISPER_MODELS_DIR, NLLB_MODELS_DIR, DEFAULT_PARAMETERS_CONFIG_PATH,
                                 UVR_MODELS_DIR, I18N_YAML_PATH)
from modules.utils.files_manager import load_yaml, MEDIA_EXTENSION
from modules.whisper.whisper_factory import WhisperFactory
from modules.translation.nllb_inference import NLLBInference
from modules.ui.htmls import *
from modules.utils.cli_manager import str2bool
from modules.utils.youtube_manager import get_ytmetas
from modules.utils.rutube_manager import get_rutube_metas
from modules.translation.deepl_api import DeepLAPI
from modules.whisper.data_classes import *
from modules.utils.logger import get_logger


logger = get_logger()


def _clean_old_download_copies(directory: str, max_age_sec: int = 300) -> None:
    """Remove temporary download copies older than max_age_sec in directory.
    Handles both legacy 'download_*' files and uuid-named subdirs containing the copy."""
    if not os.path.isdir(directory):
        return
    now = time.time()
    try:
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            if os.path.isfile(path) and name.startswith("download_") and (now - os.path.getmtime(path)) > max_age_sec:
                try:
                    os.remove(path)
                except OSError:
                    pass
            elif os.path.isdir(path) and len(name) == 32 and all(c in "0123456789abcdef" for c in name.lower()):
                if (now - os.path.getmtime(path)) > max_age_sec:
                    try:
                        shutil.rmtree(path, ignore_errors=True)
                    except OSError:
                        pass
    except OSError:
        pass


class App:
    def __init__(self, args):
        self.args = args
        # Serve result files directly from output_dir (no cache copy) to reduce download timeouts
        output_dir_abs = os.path.abspath(args.output_dir)
        gr.set_static_paths(paths=[output_dir_abs])
        # Check every 1 hour (3600) for cached files and delete them if older than 1 day (86400)
        self.app = gr.Blocks(css=CSS, theme=self.args.theme, delete_cache=(3600, 86400))
        self.whisper_inf = WhisperFactory.create_whisper_inference(
            whisper_type=self.args.whisper_type,
            whisper_model_dir=self.args.whisper_model_dir,
            faster_whisper_model_dir=self.args.faster_whisper_model_dir,
            insanely_fast_whisper_model_dir=self.args.insanely_fast_whisper_model_dir,
            uvr_model_dir=self.args.uvr_model_dir,
            output_dir=self.args.output_dir,
        )
        self.nllb_inf = NLLBInference(
            model_dir=self.args.nllb_model_dir,
            output_dir=os.path.join(self.args.output_dir, "translations")
        )
        self.deepl_api = DeepLAPI(
            output_dir=os.path.join(self.args.output_dir, "translations")
        )
        self.i18n = load_yaml(I18N_YAML_PATH)
        self.default_params = load_yaml(DEFAULT_PARAMETERS_CONFIG_PATH)
        logger.info(f"Use \"{self.args.whisper_type}\" implementation\n"
                    f"Device \"{self.whisper_inf.device}\" is detected")
        # Realtime: load default model in background so users never press "Load".
        self._rt_model_status = "Loading realtime model…"
        self._start_realtime_model_preload(
            self.default_params.get("whisper", {}).get("model_size") or "large-v2"
        )

    def _start_realtime_model_preload(self, model_size: str) -> None:
        """Warm ASR weights once at startup / on model change (non-blocking)."""

        def _worker(size: str = model_size) -> None:
            self._rt_model_status = f"Loading realtime model: {size}…"
            logger.info("Realtime model preload started: %s", size)
            try:
                self._rt_model_status = self.whisper_inf.preload_realtime_model(size)
                logger.info("Realtime model preload done: %s", self._rt_model_status)
            except Exception as e:
                self._rt_model_status = f"Realtime model load failed: {e}"
                logger.exception("Realtime model preload failed: %s", e)

        threading.Thread(target=_worker, daemon=True).start()

    def get_realtime_model_status(self) -> str:
        return self._rt_model_status

    def on_realtime_model_change(self, model_size: str) -> str:
        """Dropdown change → preload new weights; status updates immediately."""
        size = (model_size or "").strip() or "large-v2"
        self._start_realtime_model_preload(size)
        return self._rt_model_status

    def create_pipeline_inputs(self):
        whisper_params = self.default_params["whisper"]
        vad_params = self.default_params["vad"]
        diarization_params = self.default_params["diarization"]
        uvr_params = self.default_params["bgm_separation"]

        with gr.Row():
            dd_model = gr.Dropdown(choices=self.whisper_inf.available_models, value=whisper_params["model_size"],
                                   label=_("Model"), allow_custom_value=True)
            dd_lang = gr.Dropdown(choices=self.whisper_inf.available_langs + [AUTOMATIC_DETECTION],
                                  value=AUTOMATIC_DETECTION if whisper_params["lang"] == AUTOMATIC_DETECTION.unwrap()
                                  else whisper_params["lang"], label=_("Language"))
            dd_file_format = gr.Dropdown(choices=["SRT", "WebVTT", "txt", "LRC"], value=whisper_params["file_format"], label=_("File Format"))
        with gr.Row():
            cb_translate = gr.Checkbox(value=whisper_params["is_translate"], label=_("Translate to English?"),
                                       interactive=True)
        with gr.Row():
            cb_timestamp = gr.Checkbox(value=whisper_params["add_timestamp"],
                                       label=_("Add a timestamp to the end of the filename"),
                                       interactive=True)

        with gr.Accordion(_("Advanced Parameters"), open=False):
            whisper_inputs = WhisperParams.to_gradio_inputs(defaults=whisper_params, only_advanced=True,
                                                            whisper_type=self.args.whisper_type,
                                                            available_compute_types=self.whisper_inf.available_compute_types,
                                                            compute_type=self.whisper_inf.current_compute_type)

        with gr.Accordion(_("Background Noise Remover Filter"), open=False):
            uvr_inputs = BGMSeparationParams.to_gradio_input(defaults=uvr_params,
                                                             available_models=self.whisper_inf.music_separator.available_models,
                                                             available_devices=self.whisper_inf.music_separator.available_devices,
                                                             device=self.whisper_inf.music_separator.device)

        with gr.Accordion(_("Voice Detection Filter"), open=False):
            vad_inputs = VadParams.to_gradio_inputs(defaults=vad_params)

        with gr.Accordion(_("Diarization"), open=False):
            diarization_inputs = DiarizationParams.to_gradio_inputs(defaults=diarization_params,
                                                                    available_devices=self.whisper_inf.diarizer.available_device,
                                                                    device=self.whisper_inf.diarizer.device)

        pipeline_inputs = [dd_model, dd_lang, cb_translate] + whisper_inputs + vad_inputs + diarization_inputs + uvr_inputs

        return (
            pipeline_inputs,
            dd_file_format,
            cb_timestamp
        )

    def launch(self):
        translation_params = self.default_params["translation"]
        deepl_params = translation_params["deepl"]
        nllb_params = translation_params["nllb"]
        uvr_params = self.default_params["bgm_separation"]

        with self.app:
            lang = gr.Radio(choices=list(self.i18n.keys()),
                            label=_("Language"), interactive=True,
                            visible=False,  # Set it by development purpose.
                            value="ru"  # Set default language to Russian
                            )
            with Translate(self.i18n, lang=lang):  # Set Russian as default language via Radio default value
                with gr.Tabs():
                    with gr.TabItem(_("File")):  # tab1
                        with gr.Column():
                            input_file = gr.Files(type="filepath", label=_("Upload File here"), file_types=MEDIA_EXTENSION)
                            tb_input_folder = gr.Textbox(label="Input Folder Path (Optional)",
                                                         info="Optional: Specify the folder path where the input files are located, if you prefer to use local files instead of uploading them."
                                                              " Leave this field empty if you do not wish to use a local path.",
                                                         visible=self.args.colab,
                                                         value="")
                            cb_include_subdirectory = gr.Checkbox(label="Include Subdirectory Files",
                                                                  info="When using Input Folder Path above, whether to include all files in the subdirectory or not.",
                                                                  visible=self.args.colab,
                                                                  value=False)
                            cb_save_same_dir = gr.Checkbox(label="Save outputs at same directory",
                                                           info="When using Input Folder Path above, whether to save output in the same directory as inputs or not, in addition to the original"
                                                                " output directory.",
                                                           visible=self.args.colab,
                                                           value=True)
                        pipeline_params, dd_file_format, cb_timestamp = self.create_pipeline_inputs()

                        with gr.Row():
                            btn_run = gr.Button(_("GENERATE SUBTITLE FILE"), variant="primary")
                        with gr.Row():
                            tb_indicator = gr.Textbox(label=_("Output"), scale=5)
                            files_subtitles = gr.Files(label=_("Downloadable output file"), scale=3, interactive=False)
                            btn_openfolder = gr.DownloadButton(
                                value=App.first_file_for_download,
                                inputs=[files_subtitles],
                                label='📂',
                                scale=1,
                            )

                        params = [input_file, tb_input_folder, cb_include_subdirectory, cb_save_same_dir,
                                  dd_file_format, cb_timestamp]
                        params = params + pipeline_params
                        btn_run.click(fn=self.whisper_inf.transcribe_file,
                                      inputs=params,
                                      outputs=[tb_indicator, files_subtitles])

                    with gr.TabItem(_("Rutube")):  # tab2
                        with gr.Row():
                            tb_rutubelink = gr.Textbox(label=_("Rutube Link"))
                        with gr.Row(equal_height=True):
                            with gr.Column():
                                img_thumbnail = gr.Image(label=_("Rutube Thumbnail"))
                            with gr.Column():
                                tb_title = gr.Label(label=_("Rutube Title"))
                                tb_description = gr.Textbox(label=_("Rutube Description"), max_lines=15)

                        pipeline_params, dd_file_format, cb_timestamp = self.create_pipeline_inputs()

                        with gr.Row():
                            btn_run = gr.Button(_("GENERATE SUBTITLE FILE"), variant="primary")
                        with gr.Row():
                            tb_indicator = gr.Textbox(label=_("Output"), scale=5)
                            files_subtitles = gr.Files(label=_("Downloadable output file"), scale=3, interactive=False)
                            btn_openfolder = gr.DownloadButton(
                                value=App.first_file_for_download,
                                inputs=[files_subtitles],
                                label='📂',
                                scale=1,
                            )

                        params = [tb_rutubelink, dd_file_format, cb_timestamp]

                        btn_run.click(fn=self.whisper_inf.transcribe_rutube,
                                      inputs=params + pipeline_params,
                                      outputs=[tb_indicator, files_subtitles])
                        tb_rutubelink.change(get_rutube_metas, inputs=[tb_rutubelink],
                                             outputs=[img_thumbnail, tb_title, tb_description])

                    with gr.TabItem(_("Mic")):  # tab3
                        # Keep BOTH sections always mounted. Hiding the streaming Audio in
                        # visible=False Group makes Gradio fall back to "send on Stop" recording.
                        gr.Markdown("### В реальном времени")
                        mic_stream_state = gr.State(None)
                        with gr.Row():
                            dd_model_rt = gr.Dropdown(
                                choices=self.whisper_inf.available_models,
                                value=self.default_params["whisper"]["model_size"],
                                label=_("Model"),
                                allow_custom_value=True,
                            )
                            dd_lang_rt = gr.Dropdown(
                                choices=self.whisper_inf.available_langs + [AUTOMATIC_DETECTION],
                                value=(
                                    AUTOMATIC_DETECTION
                                    if self.default_params["whisper"]["lang"] == AUTOMATIC_DETECTION.unwrap()
                                    else self.default_params["whisper"]["lang"]
                                ),
                                label=_("Language"),
                            )
                            cb_translate_rt = gr.Checkbox(
                                value=self.default_params["whisper"]["is_translate"],
                                label=_("Translate to English?"),
                            )
                        with gr.Row():
                            tb_rt_status = gr.Textbox(
                                label=_("Realtime model status"),
                                value=self._rt_model_status,
                                interactive=False,
                            )
                        with gr.Row():
                            # streaming=True required for chunked mic. Hide Gradio waveform
                            # (noise-floor paint) and StreamingBar via CSS on #mic_realtime.
                            mic_stream = gr.Audio(
                                sources=["microphone"],
                                streaming=True,
                                type="numpy",
                                label=_("Live Microphone"),
                                interactive=True,
                                show_download_button=False,
                                elem_id="mic_realtime",
                                waveform_options=gr.WaveformOptions(
                                    show_recording_waveform=False,
                                ),
                            )
                        with gr.Row():
                            tb_live = gr.Textbox(
                                label=_("Live Transcription"),
                                lines=8,
                                interactive=False,
                            )
                        with gr.Row():
                            btn_clear_live = gr.Button(_("Clear Live Transcript"))

                        # Model loads at server start + again when dropdown changes.
                        dd_model_rt.change(
                            fn=self.on_realtime_model_change,
                            inputs=[dd_model_rt],
                            outputs=[tb_rt_status],
                        )
                        self.app.load(
                            fn=self.get_realtime_model_status,
                            inputs=None,
                            outputs=[tb_rt_status],
                        )
                        # Poll so "Loading…" flips to "Model ready" without a page refresh.
                        gr.Timer(2.0).tick(
                            fn=self.get_realtime_model_status,
                            outputs=[tb_rt_status],
                        )
                        mic_stream.stream(
                            fn=self.whisper_inf.transcribe_mic_realtime,
                            inputs=[
                                mic_stream,
                                mic_stream_state,
                                dd_model_rt,
                                dd_lang_rt,
                                cb_translate_rt,
                            ],
                            outputs=[mic_stream_state, tb_live],
                            stream_every=0.5,
                            time_limit=600,
                            show_progress="hidden",
                            concurrency_limit=8,
                        )
                        btn_clear_live.click(
                            fn=self.whisper_inf.clear_realtime_transcript,
                            inputs=[mic_stream_state],
                            outputs=[mic_stream_state, tb_live],
                        )

                        gr.Markdown("### Запись")
                        with gr.Row():
                            mic_input = gr.Microphone(
                                label=_("Record with Mic"),
                                type="filepath",
                                interactive=True,
                                show_download_button=True,
                            )

                        pipeline_params, dd_file_format, cb_timestamp = self.create_pipeline_inputs()

                        with gr.Row():
                            btn_run = gr.Button(_("GENERATE SUBTITLE FILE"), variant="primary")
                        with gr.Row():
                            tb_indicator = gr.Textbox(label=_("Output"), scale=5)
                            files_subtitles = gr.Files(
                                label=_("Downloadable output file"),
                                scale=3,
                                interactive=False,
                            )
                            btn_openfolder = gr.DownloadButton(
                                value=App.first_file_for_download,
                                inputs=[files_subtitles],
                                label='📂',
                                scale=1,
                            )

                        params = [mic_input, dd_file_format, cb_timestamp]
                        btn_run.click(
                            fn=self.whisper_inf.transcribe_mic,
                            inputs=params + pipeline_params,
                            outputs=[tb_indicator, files_subtitles],
                        )

                    with gr.TabItem(_("T2T Translation")):  # tab 4
                        with gr.Row():
                            file_subs = gr.Files(type="filepath", label=_("Upload Subtitle Files to translate here"))

                        with gr.TabItem(_("DeepL API")):  # sub tab1
                            with gr.Row():
                                tb_api_key = gr.Textbox(label=_("Your Auth Key (API KEY)"),
                                                        value=deepl_params["api_key"])
                            with gr.Row():
                                dd_source_lang = gr.Dropdown(label=_("Source Language"),
                                                             value=AUTOMATIC_DETECTION if deepl_params["source_lang"] == AUTOMATIC_DETECTION.unwrap()
                                                             else deepl_params["source_lang"],
                                                             choices=list(self.deepl_api.available_source_langs.keys()))
                                dd_target_lang = gr.Dropdown(label=_("Target Language"),
                                                             value=deepl_params["target_lang"],
                                                             choices=list(self.deepl_api.available_target_langs.keys()))
                            with gr.Row():
                                cb_is_pro = gr.Checkbox(label=_("Pro User?"), value=deepl_params["is_pro"])
                            with gr.Row():
                                cb_timestamp = gr.Checkbox(value=translation_params["add_timestamp"],
                                                           label=_("Add a timestamp to the end of the filename"),
                                                           interactive=True)
                            with gr.Row():
                                btn_run = gr.Button(_("TRANSLATE SUBTITLE FILE"), variant="primary")
                            with gr.Row():
                                tb_indicator = gr.Textbox(label=_("Output"), scale=5)
                                files_subtitles = gr.Files(label=_("Downloadable output file"), scale=3, interactive=False)
                                btn_openfolder = gr.DownloadButton(
                                    value=App.first_file_for_download,
                                    inputs=[files_subtitles],
                                    label='📂',
                                    scale=1,
                                )

                        btn_run.click(fn=self.deepl_api.translate_deepl,
                                      inputs=[tb_api_key, file_subs, dd_source_lang, dd_target_lang,
                                              cb_is_pro, cb_timestamp],
                                      outputs=[tb_indicator, files_subtitles])

                        with gr.TabItem(_("NLLB")):  # sub tab2
                            with gr.Row():
                                dd_model_size = gr.Dropdown(label=_("Model"), value=nllb_params["model_size"],
                                                            choices=self.nllb_inf.available_models)
                                dd_source_lang = gr.Dropdown(label=_("Source Language"),
                                                             value=nllb_params["source_lang"],
                                                             choices=self.nllb_inf.available_source_langs)
                                dd_target_lang = gr.Dropdown(label=_("Target Language"),
                                                             value=nllb_params["target_lang"],
                                                             choices=self.nllb_inf.available_target_langs)
                            with gr.Row():
                                nb_max_length = gr.Number(label="Max Length Per Line", value=nllb_params["max_length"],
                                                          precision=0)
                            with gr.Row():
                                cb_timestamp = gr.Checkbox(value=translation_params["add_timestamp"],
                                                           label=_("Add a timestamp to the end of the filename"),
                                                           interactive=True)
                            with gr.Row():
                                btn_run = gr.Button(_("TRANSLATE SUBTITLE FILE"), variant="primary")
                            with gr.Row():
                                tb_indicator = gr.Textbox(label=_("Output"), scale=5)
                                files_subtitles = gr.Files(label=_("Downloadable output file"), scale=3, interactive=False)
                                btn_openfolder = gr.DownloadButton(
                                    value=App.first_file_for_download,
                                    inputs=[files_subtitles],
                                    label='📂',
                                    scale=1,
                                )
                            with gr.Column():
                                md_vram_table = gr.HTML(NLLB_VRAM_TABLE, elem_id="md_nllb_vram_table")

                        btn_run.click(fn=self.nllb_inf.translate_file,
                                      inputs=[file_subs, dd_model_size, dd_source_lang, dd_target_lang,
                                              nb_max_length, cb_timestamp],
                                      outputs=[tb_indicator, files_subtitles])

                    with gr.TabItem(_("BGM Separation")):
                        files_audio = gr.Files(type="filepath", label=_("Upload Audio Files to separate background noise"))
                        dd_uvr_device = gr.Dropdown(label=_("Device"), value=self.whisper_inf.music_separator.device,
                                                    choices=self.whisper_inf.music_separator.available_devices)
                        dd_uvr_model_size = gr.Dropdown(label=_("Model"), value=uvr_params["uvr_model_size"],
                                                        choices=self.whisper_inf.music_separator.available_models)
                        nb_uvr_segment_size = gr.Number(label="Segment Size", value=uvr_params["segment_size"],
                                                        precision=0)
                        cb_uvr_save_file = gr.Checkbox(label=_("Save separated files to output"),
                                                       value=True, visible=False)
                        btn_run = gr.Button(_("SEPARATE BACKGROUND NOISE"), variant="primary")
                        state_instrumental_path = gr.State(value=None)
                        state_vocals_path = gr.State(value=None)
                        with gr.Column():
                            with gr.Row():
                                ad_instrumental = gr.Audio(label=_("Background"), scale=8, interactive=False)
                                btn_download_instrumental = gr.DownloadButton(
                                    value=App.path_from_state_for_download,
                                    inputs=[state_instrumental_path],
                                    label='📂',
                                    scale=1,
                                )
                            with gr.Row():
                                ad_vocals = gr.Audio(label=_("Voice"), scale=8, interactive=False)
                                btn_download_vocals = gr.DownloadButton(
                                    value=App.path_from_state_for_download,
                                    inputs=[state_vocals_path],
                                    label='📂',
                                    scale=1,
                                )

                        def bgm_separation_outputs(*args):
                            paths = self.whisper_inf.music_separator.separate_files(*args)
                            if not paths or len(paths) < 2:
                                return None, None, None, None
                            return paths[0], paths[1], paths[0], paths[1]

                        btn_run.click(fn=bgm_separation_outputs,
                                      inputs=[files_audio, dd_uvr_model_size, dd_uvr_device, nb_uvr_segment_size,
                                              cb_uvr_save_file],
                                      outputs=[ad_instrumental, ad_vocals, state_instrumental_path, state_vocals_path])

        # Launch the app with optional gradio settings
        args = self.args
        # Allow several realtime mic streams + other tabs without starving the queue.
        self.app.queue(
            api_open=args.api_open,
            default_concurrency_limit=8,
        ).launch(
            share=args.share,
            server_name=args.server_name,
            server_port=args.server_port,
            auth=(args.username, args.password) if args.username and args.password else None,
            root_path=args.root_path,
            inbrowser=args.inbrowser,
            ssl_verify=args.ssl_verify,
            ssl_keyfile=args.ssl_keyfile,
            ssl_keyfile_password=args.ssl_keyfile_password,
            ssl_certfile=args.ssl_certfile,
            allowed_paths=(
                eval(args.allowed_paths)
                if args.allowed_paths
                else [os.path.abspath(args.output_dir)]
            ),
            show_api=False  # Hide "Использовать через API" link
        )

    @staticmethod
    def _path_for_download(path: str) -> Optional[str]:
        """Copy file to a unique path but keep original basename so the downloaded file has the same name as the source."""
        if not path or not os.path.isfile(path):
            return None
        base = os.path.basename(path)
        parent = os.path.dirname(path)
        download_dir = os.path.join(parent, ".download_cache")
        try:
            os.makedirs(download_dir, exist_ok=True)
        except OSError:
            download_dir = parent
        unique_subdir = os.path.join(download_dir, uuid.uuid4().hex)
        try:
            os.makedirs(unique_subdir, exist_ok=True)
            dest = os.path.join(unique_subdir, base)
            shutil.copy2(path, dest)
            _clean_old_download_copies(download_dir, max_age_sec=300)
            return dest
        except OSError:
            return path

    @staticmethod
    def first_file_for_download(files_value) -> Optional[str]:
        """Get first file path from gr.Files value for DownloadButton. Returns path to a fresh copy for each download."""
        if not files_value:
            return None
        first = files_value[0] if isinstance(files_value, list) else files_value
        path = None
        if isinstance(first, str) and os.path.isfile(first):
            path = first
        elif isinstance(first, dict):
            path = first.get("path") or first.get("name")
            if not path or not os.path.isfile(path):
                path = None
        return App._path_for_download(path) if path else None

    @staticmethod
    def audio_file_for_download(audio_value) -> Optional[str]:
        """Get file path from gr.Audio value for DownloadButton. Returns path to a fresh copy for each download."""
        if not audio_value:
            return None
        path = None
        if isinstance(audio_value, str) and os.path.isfile(audio_value):
            path = audio_value
        elif isinstance(audio_value, dict):
            path = audio_value.get("path") or audio_value.get("name")
            if not path or not os.path.isfile(path):
                path = None
        return App._path_for_download(path) if path else None

    @staticmethod
    def path_from_state_for_download(path_value) -> Optional[str]:
        """Get file path from gr.State (path string) for DownloadButton. Used for BGM separation downloads."""
        if not path_value or not isinstance(path_value, str) or not os.path.isfile(path_value):
            return None
        return App._path_for_download(path_value)

    @staticmethod
    def open_folder(folder_path: str) -> None:
        """Open the output folder in the system file manager. Uses absolute path."""
        path = os.path.abspath(folder_path)
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            logger.info("The directory path %s has newly created.", path)
        if os.name == "nt":
            os.startfile(path)
        elif platform.system() == "Darwin":
            subprocess.run(["open", path], check=False)
        else:
            subprocess.run(["xdg-open", path], check=False)


parser = argparse.ArgumentParser()
parser.add_argument('--whisper_type', type=str, default=WhisperImpl.FASTER_WHISPER.value,
                    choices=[item.value for item in WhisperImpl],
                    help='A type of the whisper implementation (Github repo name)')
parser.add_argument('--share', type=str2bool, default=False, nargs='?', const=True, help='Gradio share value')
parser.add_argument('--server_name', type=str, default=None, help='Gradio server host')
parser.add_argument('--server_port', type=int, default=None, help='Gradio server port')
parser.add_argument('--root_path', type=str, default=None, help='Gradio root path')
parser.add_argument('--username', type=str, default=None, help='Gradio authentication username')
parser.add_argument('--password', type=str, default=None, help='Gradio authentication password')
parser.add_argument('--theme', type=str, default=None, help='Gradio Blocks theme')
parser.add_argument('--colab', type=str2bool, default=False, nargs='?', const=True, help='Is colab user or not')
parser.add_argument('--api_open', type=str2bool, default=False, nargs='?', const=True,
                    help='Enable api or not in Gradio')
parser.add_argument('--allowed_paths', type=str, default=None, help='Gradio allowed paths')
parser.add_argument('--inbrowser', type=str2bool, default=True, nargs='?', const=True,
                    help='Whether to automatically start Gradio app or not')
parser.add_argument('--ssl_verify', type=str2bool, default=True, nargs='?', const=True,
                    help='Whether to verify SSL or not')
parser.add_argument('--ssl_keyfile', type=str, default=None, help='SSL Key file location')
parser.add_argument('--ssl_keyfile_password', type=str, default=None, help='SSL Key file password')
parser.add_argument('--ssl_certfile', type=str, default=None, help='SSL cert file location')
parser.add_argument('--whisper_model_dir', type=str, default=WHISPER_MODELS_DIR,
                    help='Directory path of the whisper model')
parser.add_argument('--faster_whisper_model_dir', type=str, default=FASTER_WHISPER_MODELS_DIR,
                    help='Directory path of the faster-whisper model')
parser.add_argument('--insanely_fast_whisper_model_dir', type=str,
                    default=INSANELY_FAST_WHISPER_MODELS_DIR,
                    help='Directory path of the insanely-fast-whisper model')
parser.add_argument('--diarization_model_dir', type=str, default=DIARIZATION_MODELS_DIR,
                    help='Directory path of the diarization model')
parser.add_argument('--nllb_model_dir', type=str, default=NLLB_MODELS_DIR,
                    help='Directory path of the Facebook NLLB model')
parser.add_argument('--uvr_model_dir', type=str, default=UVR_MODELS_DIR,
                    help='Directory path of the UVR model')
parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR, help='Directory path of the outputs')
_args = parser.parse_args()

if __name__ == "__main__":
    app = App(args=_args)
    app.launch()
