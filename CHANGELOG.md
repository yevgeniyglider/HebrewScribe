# Changelog

## 2.2.0 (2026-08-18)

- Hebrew now uses ivrit.ai's turbo model, on ivrit.ai's recommendation: a
  1.6 GB download instead of 3.1 GB, and close to four times faster on the same
  audio and settings. It is the only model HebrewScribe uses for Hebrew.
- The previous Hebrew model is no longer downloaded. If it is already on your
  computer, HebrewScribe offers to remove it the first time it fetches the new
  one, and reports the space freed. You can also keep it and delete it later
  from the model folder in Advanced Settings.
- Speaker labels now appear in the Live preview while the transcript streams,
  so you can follow who is speaking as the file is processed. Speaker
  identification runs first, before transcription: for the length of that pass
  the preview shows the current phase and then the number of speakers found,
  and the transcript arrives already labelled.
- The Windows installer is smaller. The bundled FFmpeg no longer includes
  components HebrewScribe does not use.
- Fixed: "Identify speakers" could be ticked while dictating, although live
  dictation has no speaker pass. It is now cleared and greyed out while the
  microphone is live, and your setting comes back when dictation ends.

## 2.1.1 (2026-08-16)

- Seven more video formats accepted (MOV, AVI, WMV, MPG, M4V, 3GP, FLV) —
  21 formats total; audio is extracted from video automatically, as before.
- Fixed: converting a long file could leave a partial result behind that was
  then reused on the next attempt. The run reported success while only the
  converted fragment had been transcribed. A conversion is now reused only
  once it has finished.
- Fixed: an interrupted model download was treated as complete, so the next
  run failed to load the model. The download now resumes, and a truncated
  model file is discarded before retrying.
- Fixed: a model file that is merely locked by another program no longer
  causes the cached model to be deleted and downloaded again.
- Fixed: pausing a run and then pressing "Stop after current" left it paused
  forever. Stop now ends a paused run.
- Fixed: after stopping live recording, the status could stay on a red
  "Transcribing…" indefinitely.
- The file being transcribed right now can no longer be removed from the
  queue — it used to vanish from the list while transcription carried on
  invisibly and still wrote its output. Waiting files can still be removed at
  any time during a run.
- Fixed: "Retry failed" while a job was running cleared the stored error
  messages and disturbed the running batch. It now declines and keeps them.
- The main window names the model it will use and its download size, instead
  of only mentioning it in a tooltip, and asks once before a first download.
- Controls that can't be used during a run (Add, Clear, reorder, Retry,
  Advanced Settings) are now consistently unavailable and say why.
- "Open output folder" is disabled until there is an output folder to open.
- Assorted wording fixes: no more "1 file(s)", one name for Clear session,
  speaker labels described accurately for Hebrew.

## 2.1.0 (2026-08-15)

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
- Live preview refresh: once speaker identification finishes for a file, the
  Live preview pane is replaced with the final speaker-labeled transcript —
  exactly what the .txt output will contain. (During transcription the
  preview streams unlabeled text as before; speakers are computed only after
  the whole file is heard.)
- **Live recording**: transcribe straight from the
  microphone — speak, and each phrase appears in the app within a few
  seconds, also fully offline (voice activity detection segments the speech
  locally). Copy or save the text when you stop. Off by default: tick
  "Enable live recording (experimental)" in Advanced Settings to show
  the Record button.
- The Windows installer grows by roughly 160 MB (bundled PyTorch CPU
  runtime; 318 MB total, up from 155 MB). Source installs now require
  Python 3.10+ (3.9 is end-of-life).
- macOS: diarization-capable builds are Apple-Silicon-only (PyTorch no longer
  ships Intel-Mac wheels).
- Fixed: Windows taskbar progress overlay bug - the taskbar now shows batch progress.
- Fixed: "Cancel" pressed while paused no longer starts the next file before
  taking effect.
- Fixed: batch summary counts no longer mix per-run and whole-session totals
  on "Continue" runs; adding files mid-run is now blocked with a message.
- Fixed: progress bars can no longer briefly jump backwards; some tooltips and
  dialogs that had bugs (About, self-test report, Advanced Settings) stay on-screen near
  screen edges and no longer open with clipped buttons.
- Fixed: with two app instances running, log rotation no longer silently
  stops the file log.
- Visual refresh: modern checkboxes and flat control styling; aligned layout
  grid; readable live-transcript and preview typography; smarter queue table
  (content-fit columns, filename ellipsis, better time estimates,
  the active row is highlighted); correct right-to-left rendering of Hebrew
  punctuation and filenames everywhere (preview, dictation, queue, banner);
  the dictation panel widens automatically while recording and uses a red
  "recording" status language.

## 2.0.0 (2026-04-09)

- Initial public release. Fully redesigned engine and layout.

## 1.0.0

- Initial internal release.