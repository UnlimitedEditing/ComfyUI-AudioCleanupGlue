"""
ComfyUI-AudioCleanupGlue
------------------------
Two lightweight glue nodes for a Graydient audio-remaster pipeline:

- AudioCleanupLoadMediaFromURL: accepts EITHER an audio URL or a video URL in a
  single `url` field, downloads it, uses ffprobe to detect whether a video
  stream is present, and extracts JUST the audio track via ffmpeg (no frame
  decode — cheap). Outputs a native ComfyUI AUDIO, the original downloaded
  media path (needed later for remux), and a has_video flag.

- AudioCleanupRemuxOrSave: takes a cleaned AUDIO plus the loader's source_path
  and has_video flag. If has_video, muxes the cleaned audio back onto the
  ORIGINAL video via ffmpeg stream-copy (-c:v copy, no re-encode). If not,
  just finalizes/saves the cleaned audio. Always returns a single STRING path.

Follows the same "download to temp file, no VALIDATE_INPUTS blocking" pattern
as ComfyUI-TripoSG's LoadImageFromURL / LoadVideoFromURL / LoadAudioFromURLStereo
(see D:\\ComfyUI-TripoSG\\nodes.py). ffmpeg must be on PATH — same assumption
those nodes already make.

AUDIO type shape follows ComfyUI core / ComfyUI-TripoSG convention:
    {"waveform": torch.Tensor[1, channels, samples], "sample_rate": int}
"""

import os
import shutil
import subprocess
import tempfile

import numpy as np
import torch

import folder_paths


def _run(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stderr.decode(errors='replace')}"
        )
    return proc


def _has_video_stream(path: str) -> bool:
    """Use ffprobe to check for a video stream without decoding any frames."""
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            path,
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return proc.returncode == 0 and b"video" in proc.stdout


class AudioCleanupLoadMediaFromURL:
    """Download a URL that may be audio OR video, and load just the audio track
    as a native AUDIO output — never decodes video frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"default": ""}),
                "sample_rate": ("INT", {"default": 44100, "min": 8000, "max": 192000, "step": 1}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING", "BOOLEAN")
    RETURN_NAMES = ("audio", "source_path", "has_video")
    FUNCTION = "load"
    CATEGORY = "AudioCleanup"

    def load(self, url, sample_rate=44100):
        import requests

        url_clean = url.strip()
        if not url_clean:
            # No URL supplied — return 1s of silence so the graph doesn't crash.
            silent = np.zeros((1, 2, sample_rate), dtype=np.float32)
            return (
                {"waveform": torch.from_numpy(silent), "sample_rate": sample_rate},
                "",
                False,
            )

        # Persistent (not auto-deleted) temp dir — RemuxOrSaveAudio needs
        # source_path to still exist later in the same job.
        work_dir = tempfile.mkdtemp(prefix="audiocleanup_")
        ext = os.path.splitext(url_clean.split("?")[0])[-1] or ".bin"
        src_path = os.path.join(work_dir, f"source{ext}")

        resp = requests.get(url_clean, timeout=120, stream=True)
        resp.raise_for_status()
        with open(src_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                fh.write(chunk)

        has_video = _has_video_stream(src_path)

        # Extract audio-only via ffmpeg — `-vn` drops video without decoding
        # any frames, so this is cheap even for large/long source videos.
        wav_path = os.path.join(work_dir, "extracted.wav")
        _run([
            "ffmpeg", "-y", "-v", "error", "-i", src_path,
            "-vn", "-acodec", "pcm_s16le",
            "-ar", str(sample_rate), "-ac", "2",
            wav_path,
        ])

        # Decode the wav straight to a tensor (avoid a torchaudio/soundfile
        # dependency for this simple PCM case — mirrors LoadAudioFromURLStereo).
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", wav_path,
                "-f", "s16le", "-acodec", "pcm_s16le",
                "-ar", str(sample_rate), "-ac", "2", "-",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to decode extracted audio: {proc.stderr.decode(errors='replace')}")

        arr = np.frombuffer(proc.stdout, dtype="<i2").astype("float32") / 32768.0
        arr = arr.reshape(-1, 2).T  # [channels=2, samples]
        waveform = torch.from_numpy(arr.copy()).unsqueeze(0)  # [1, 2, samples]

        return (
            {"waveform": waveform, "sample_rate": sample_rate},
            src_path,
            has_video,
        )


class AudioCleanupRemuxOrSave:
    """If has_video: mux cleaned AUDIO back onto the original video via ffmpeg
    stream-copy (no frame re-encode). If not: just save the cleaned audio.
    Always returns a single STRING output path either way."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "source_path": ("STRING", {"default": ""}),
                "has_video": ("BOOLEAN", {"default": False}),
                "filename_prefix": ("STRING", {"default": "audio_cleanup/output"}),
                "audio_format": (["wav", "mp3"], {"default": "wav"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    FUNCTION = "process"
    CATEGORY = "AudioCleanup"
    OUTPUT_NODE = True

    def process(self, audio, source_path, has_video, filename_prefix, audio_format="wav"):
        save_dir = folder_paths.get_output_directory()
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix, save_dir
        )

        waveform = audio["waveform"]
        sample_rate = audio["sample_rate"]
        # waveform: [1, channels, samples] -> [samples, channels] int16 PCM
        wav = waveform[0].detach().cpu().numpy()
        wav = np.clip(wav, -1.0, 1.0)
        pcm = (wav.T * 32767.0).astype("<i2")  # [samples, channels]

        tmp_clean_wav = os.path.join(tempfile.mkdtemp(prefix="audiocleanup_out_"), "clean.wav")
        _write_wav(tmp_clean_wav, pcm, sample_rate, channels=wav.shape[0])

        if has_video and source_path and os.path.isfile(source_path):
            out_name = f"{filename}_{counter:05}_.mp4"
            out_path = os.path.join(full_output_folder, out_name)
            os.makedirs(full_output_folder, exist_ok=True)
            # Pure stream-copy on video — no frame decode/re-encode, cheap.
            _run([
                "ffmpeg", "-y", "-v", "error",
                "-i", source_path, "-i", tmp_clean_wav,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                out_path,
            ])
            rel = str(os.path.join(subfolder, out_name))
            return (rel,)

        # Audio-only path (no original video, or video track missing/lost).
        ext = "wav" if audio_format == "wav" else "mp3"
        out_name = f"{filename}_{counter:05}_.{ext}"
        out_path = os.path.join(full_output_folder, out_name)
        os.makedirs(full_output_folder, exist_ok=True)
        if audio_format == "wav":
            shutil.copyfile(tmp_clean_wav, out_path)
        else:
            _run(["ffmpeg", "-y", "-v", "error", "-i", tmp_clean_wav, "-b:a", "320k", out_path])

        rel = str(os.path.join(subfolder, out_name))
        return (rel,)


def _write_wav(path, pcm_int16, sample_rate, channels):
    """Minimal dependency-free WAV writer for interleaved int16 PCM."""
    import struct
    import wave

    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())


NODE_CLASS_MAPPINGS = {
    "AudioCleanupLoadMediaFromURL": AudioCleanupLoadMediaFromURL,
    "AudioCleanupRemuxOrSave": AudioCleanupRemuxOrSave,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AudioCleanupLoadMediaFromURL": "Load Media From URL (Audio Cleanup)",
    "AudioCleanupRemuxOrSave": "Remux or Save Audio (Audio Cleanup)",
}
