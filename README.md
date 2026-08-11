# ComfyUI-AudioCleanupGlue

Two glue nodes for a Graydient audio remaster/clean-up workflow. Neither an
existing node repo covers "detect audio-vs-video from a single URL and
extract audio-only without decoding frames" or "conditionally stream-copy
remux vs. plain audio save" — everything else in the target workflow
(denoise, super-resolution, enhance, loudness normalize) is delegated to
existing maintained repos:

- `lucasgattas/ComfyUI-Egregora-Audio-Super-Resolution`
- `Urabewe/ComfyUI-AudioTools`

## Nodes

### AudioCleanupLoadMediaFromURL
Accepts a single `url` STRING widget — an audio file URL OR a video file
URL. Downloads it, runs `ffprobe` to detect a video stream, then extracts
just the audio track with `ffmpeg -vn` (no frame decode). Outputs:

- `audio` (AUDIO) — native ComfyUI waveform/sample_rate dict
- `source_path` (STRING) — path to the originally downloaded file (needed
  later for remux)
- `has_video` (BOOLEAN) — whether the source had a video stream

### AudioCleanupRemuxOrSave
Takes the cleaned `audio`, plus `source_path` and `has_video` from the
loader. If `has_video` is true, muxes the cleaned audio back onto the
ORIGINAL video via `ffmpeg -c:v copy` (pure stream copy, no re-encode). If
false, saves the cleaned audio directly (wav or mp3). Always returns one
STRING file path.

## Requirements

- `ffmpeg` and `ffprobe` on PATH (already assumed by other nodes in this
  project family, e.g. `ComfyUI-TripoSG`'s `LoadVideoFromURL` /
  `LoadAudioFromURLStereo`)
- Python: `requests`, `numpy`, `torch` (see `requirements.txt`)

## Status

Local-only as of authoring — not yet pushed to a GitHub repo under
`UnlimitedEditing`. A Graydient workflow's `requirements.github` list needs
a real hosted URL for this repo before it can deploy; `gen_audio_cleanup.py`
currently only lists this as `D:\ComfyUI-AudioCleanupGlue` — replace with the
GitHub URL once pushed.
