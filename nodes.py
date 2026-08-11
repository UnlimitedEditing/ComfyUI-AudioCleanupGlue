"""
ComfyUI-AudioCleanupGlue
------------------------
Two lightweight glue nodes for a Graydient audio-remaster pipeline. Fixed
video-in, video-out — Graydient's job routing doesn't like a workflow whose
input/output type varies at runtime, so this no longer branches on whether
the source has a video track. If you need to remaster a bare audio file
(no video), use a plain audio workflow instead of this one.

- AudioCleanupLoadVideoAudioFromURL: accepts EITHER an http(s) URL or a bare
  filename (Graydient maps both `init_video_url` and `init_video_filename`
  onto this same widget — a filename means Graydient already staged the file
  locally via its own upload/download step, not that we should fetch it).
  Downloads or resolves it, then extracts JUST the audio track via ffmpeg
  (`-vn`, no frame decode — cheap even for long clips). Outputs a native
  ComfyUI AUDIO plus the local video path (needed later for remux).

- AudioCleanupRemux: takes a cleaned AUDIO plus the loader's source_path and
  muxes the cleaned audio back onto the ORIGINAL video via ffmpeg
  stream-copy (-c:v copy, no re-encode). Always returns a single video path.

Follows the same "download to temp file, no VALIDATE_INPUTS blocking" pattern
as ComfyUI-TripoSG's LoadImageFromURL / LoadVideoFromURL (see
D:\\ComfyUI-TripoSG\\nodes.py). ffmpeg must be on PATH — same assumption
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


class AudioCleanupLoadVideoAudioFromURL:
    """Download a video URL and load just its audio track as a native AUDIO
    output — never decodes video frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": ("STRING", {"default": ""}),
                "sample_rate": ("INT", {"default": 44100, "min": 8000, "max": 192000, "step": 1}),
            }
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "source_path")
    FUNCTION = "load"
    CATEGORY = "AudioCleanup"

    def load(self, url, sample_rate=44100):
        import requests

        url_clean = (url or "").strip()
        if not url_clean:
            raise RuntimeError("AudioCleanupLoadVideoAudioFromURL: no url/filename supplied")

        # Persistent (not auto-deleted) temp dir — AudioCleanupRemux needs
        # source_path to still exist later in the same job.
        work_dir = tempfile.mkdtemp(prefix="audiocleanup_")

        if url_clean.lower().startswith(("http://", "https://")):
            ext = os.path.splitext(url_clean.split("?")[0])[-1] or ".mp4"
            src_path = os.path.join(work_dir, f"source{ext}")
            resp = requests.get(url_clean, timeout=120, stream=True)
            resp.raise_for_status()
            with open(src_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    fh.write(chunk)
        else:
            # Bare filename — Graydient already staged this file locally
            # (init_video_filename path) rather than handing us a URL to
            # fetch. Resolve it the same way ComfyUI resolves any uploaded
            # asset ("name [input]" annotations included).
            resolved = folder_paths.get_annotated_filepath(url_clean)
            if not resolved or not os.path.isfile(resolved):
                raise RuntimeError(
                    f"AudioCleanupLoadVideoAudioFromURL: local file not found for '{url_clean}' "
                    f"(resolved to '{resolved}')"
                )
            ext = os.path.splitext(resolved)[-1] or ".mp4"
            src_path = os.path.join(work_dir, f"source{ext}")
            shutil.copyfile(resolved, src_path)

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
        )


class AudioCleanupRemux:
    """Mux cleaned AUDIO back onto the original video via ffmpeg stream-copy
    (no frame re-encode). Always returns a single video path."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "source_path": ("STRING", {"default": ""}),
                "filename_prefix": ("STRING", {"default": "audio_cleanup/output"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    FUNCTION = "process"
    CATEGORY = "AudioCleanup"
    OUTPUT_NODE = True

    def process(self, audio, source_path, filename_prefix):
        if not source_path or not os.path.isfile(source_path):
            raise RuntimeError(f"AudioCleanupRemux: source video not found at '{source_path}'")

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


def _write_wav(path, pcm_int16, sample_rate, channels):
    """Minimal dependency-free WAV writer for interleaved int16 PCM."""
    import wave

    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())


NODE_CLASS_MAPPINGS = {
    "AudioCleanupLoadVideoAudioFromURL": AudioCleanupLoadVideoAudioFromURL,
    "AudioCleanupRemux": AudioCleanupRemux,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AudioCleanupLoadVideoAudioFromURL": "Load Video Audio From URL (Audio Cleanup)",
    "AudioCleanupRemux": "Remux Cleaned Audio Onto Video (Audio Cleanup)",
}
