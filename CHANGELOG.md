# Changelog

## 2.3.0 — 2026-08-25

A redesigned Settings window, and the app says more about what it is doing
while it works.

### New

- The most used choices in Settings are written in prose that states
  what will happen. Click any underlined phrase to see the
  alternatives, described in plain words, with a recommended choice marked
  where there is one.
- "Reset to recommended" returns the transcription choices in Settings to the
  values HebrewScribe ships with.
- A new option, off by default, replaces transcripts already in the output
  folder. Leave it off and re-running a file saves alongside the earlier
  transcript under a new name, as before.

### Improved

- When large folders are added in the background, the window stays responsive
  while HebrewScribe looks through them, and the button shows that a scan is
  running.
- The file list fits the audio queue panel at the default window size, so the
  File column shows more of each name.
- Scrollbars appear only while part of a list or a window sits out of view.
- Text fields, checkboxes and scrollbars have clearer outlines throughout the
  app.
- The two collapsed sections in Settings name what they hold: "Fine-tune
  (advanced)" and "Troubleshooting & storage".
- The processing-device and precision choices say "Automatic", in the same
  plain words as the rest of Settings.
- A finished batch sounds a short tone when the HebrewScribe window is in
  front, and shows a desktop notification when it is not.
- Escape and Return close the Settings window and the computer check's report.
  Escape during a transcription asks first, so a stray keypress cannot end a
  running batch.
- Quitting while dictated text is unsaved asks first.
- The computer check reports each step as it runs, including the progress of
  the test model download on the first run.
- Speaker identification names every stage of its pass as it works, and says
  why a file could not be read.
- The diagnostic log folder is readable only by your own user account. The log
  lists the names of the files it processed, so on a shared computer it stays
  private to you.

### Fixed

- Speed and the estimated time remaining stay accurate across a pause.
- Hebrew file names read correctly in the current-file panel, the activity
  list, the status line and the dialogs.
- Time estimates and audio totals follow the length of the sound in a video,
  which matters for screen recordings and camera clips whose picture runs
  longer than their audio.
- Removing files from the queue during a run keeps the batch counter and the
  progress bar in step with what is left to do.
- An NVIDIA graphics card is read correctly, so its details appear in Settings
  and processing uses the batch size the card can handle.
- The temporary audio created while transcribing is removed as soon as each
  file is finished.
- Choosing an output folder that cannot be written to explains what is wrong.
- A shortened failure message ends in an ellipsis, so it is clear there is more
  to read.
- A file is checked for a readable audio track on every installation that has
  FFmpeg available, including installations from source that use FFmpeg from
  the system.
- "Open model folder" works as soon as a model has been downloaded.
- Recovering from a damaged model removes only a folder inside HebrewScribe's
  own model caches. A model folder you keep and manage yourself is left alone,
  and the app explains how to clear it by hand.
- Live dictation that cannot start — no microphone permission, or a model that
  will not load — says what happened and returns the main window to you.
- Live dictation stops transcribing once speech stops, however long the
  preceding passage ran without a break.

## 2.2.0 — 2026-08-18

A much faster Hebrew model, and speaker labels that appear while the
transcript streams.

### New

- Speaker labels now appear in the Live preview while the transcript streams,
  so you can follow who is speaking as the file is processed. Speaker
  identification runs first, before transcription: for the length of that pass
  the preview shows the current phase and then the number of speakers found,
  and the transcript arrives already labelled.

### Improved

- Hebrew now uses ivrit.ai's turbo model, on ivrit.ai's recommendation: a
  1.6 GB download instead of 3.1 GB, and close to four times faster on the same
  audio and settings. It is the only model HebrewScribe uses for Hebrew.
- The previous Hebrew model is no longer downloaded. If it is already on your
  computer, HebrewScribe offers to remove it the first time it fetches the new
  one, and reports the space freed. You can also keep it and delete it later
  from the model folder in Advanced Settings.

### Fixed

- "Identify speakers" could be ticked while dictating, although live dictation
  has no speaker pass. It is now cleared and greyed out while the microphone is
  live, and your setting comes back when dictation ends.

### Compatibility

- The Windows installer is smaller. The bundled FFmpeg no longer includes
  components HebrewScribe does not use.

## 2.1.1 — 2026-08-16

Fixes to seven video formats, to model downloads, and to long-file
conversion.

### Improved

- The main window names the model it will use and its download size, instead
  of only mentioning it in a tooltip, and asks once before a first download.
- Controls that can't be used during a run (Add, Clear, reorder, Retry,
  Advanced Settings) are now consistently unavailable and say why.
- The file being transcribed right now can no longer be removed from the
  queue. Waiting files can still be removed at any time during a run.
- "Open output folder" is disabled until there is an output folder to open.
- Assorted wording fixes: no more "1 file(s)", one name for Clear session,
  speaker labels described accurately for Hebrew.

### Fixed

- Seven video formats now work properly (MOV, AVI, WMV, MPG, M4V, 3GP, FLV) —
  21 formats total; audio is extracted from video automatically, as before.
- Converting a long file could leave a partial result behind that was then
  reused on the next attempt. The run reported success while only the
  converted fragment had been transcribed. A conversion is now reused only
  once it has finished.
- An interrupted model download was treated as complete, so the next run
  failed to load the model. The download now resumes, and a truncated model
  file is discarded before retrying.
- A model file that is merely locked by another program no longer causes the
  cached model to be deleted and downloaded again.
- Pausing a run and then pressing "Stop after current" left it paused forever.
  Stop now ends a paused run.
- After stopping live recording, the status could stay on a red
  "Transcribing…" indefinitely.
- "Retry failed" while a job was running cleared the stored error messages and
  disturbed the running batch. It now declines and keeps them.

## 2.1.0 — 2026-08-15

Speaker identification and live recording arrive, alongside a visual refresh.

### New

- **Speaker diarization**: new "Identify speakers" checkbox labels each
  transcript line by speaker (e.g., `Speaker 1:`, and in Hebrew: `דובר 1:`)
  in txt/srt outputs; JSON carries raw speaker ids and display labels.
  Powered by pyannote.audio (speaker-diarization-community-1), fully offline —
  the Windows installer bundles the ~33 MB speaker model; source installs
  download it on first use. Advanced Settings gains a "Number of speakers"
  hint (0 = auto) and, on macOS, a processing-device choice (Apple Silicon
  GPU acceleration via MPS, or CPU).
- Word-level speaker attribution: segments that span a speaker change are
  split at the change (requires word timestamps; enabled automatically when
  diarization is on — expect roughly 10-30% slower transcription).
- **Live recording**: transcribe straight from the
  microphone — speak, and each phrase appears in the app within a few
  seconds, also fully offline (voice activity detection segments the speech
  locally). Copy or save the text when you stop. Off by default: tick
  "Enable live recording (experimental)" in Advanced Settings to show
  the Record button.

### Improved

- Live preview refresh: once speaker identification finishes for a file, the
  Live preview pane is replaced with the final speaker-labeled transcript —
  exactly what the .txt output will contain. (During transcription the
  preview streams unlabeled text as before; speakers are computed only after
  the whole file is heard.)
- Visual refresh: modern checkboxes and flat control styling; aligned layout
  grid; readable live-transcript and preview typography; smarter queue table
  (content-fit columns, filename ellipsis, better time estimates,
  the active row is highlighted); correct right-to-left rendering of Hebrew
  punctuation and filenames everywhere (preview, dictation, queue, banner);
  the dictation panel widens automatically while recording and uses a red
  "recording" status language.

### Fixed

- The Windows taskbar now shows batch progress.
- "Cancel" pressed while paused no longer starts the next file before taking
  effect.
- Batch summary counts no longer mix per-run and whole-session totals on
  "Continue" runs; adding files mid-run is now blocked with a message.
- Progress bars can no longer briefly jump backwards; some tooltips and
  dialogs (About, self-test report, Advanced Settings) stay on-screen near
  screen edges and no longer open with clipped buttons.
- With two app instances running, log rotation no longer silently stops the
  file log.

### Compatibility

- The Windows installer grows by roughly 160 MB (bundled PyTorch CPU
  runtime; 318 MB total, up from 155 MB). Source installs now require
  Python 3.10+ (3.9 is end-of-life).
- macOS: diarization-capable builds are Apple-Silicon-only (PyTorch no longer
  ships Intel-Mac wheels).

## 2.0.0 — 2026-04-09

- Initial public release. Fully redesigned engine and layout.

## 1.0.0

- Initial internal release.
