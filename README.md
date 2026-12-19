# Telegram Voice-to-Text Bot

A self-hosted Telegram bot that turns speech from voice messages and round video notes into text using whisper.cpp, with optional translation powered by M2M100. Speech recognition, translation, and optional video descriptions run locally on the host machine, without paid AI APIs.

## What it does

- Transcribes Telegram voice messages and round video notes in private chats. Ordinary video attachments are not supported.
- Automatically detects the spoken language, or lets users select English, Polish, Ukrainian.
- Optionally translates speech from voice messages and round video notes between these four languages.
- Optionally offers “Describe video” for round video notes, using eight sampled frames and a local vision model. Descriptions are in English, may contain mistakes, and can miss brief actions. The model stays loaded between descriptions and unloads before speech processing.
- Provides a “Show original” button to view the transcript after translating a voice message or round video note.
- Reports “No speech was detected” for silent recordings and still offers video descriptions when enabled.
- Keeps newly displayed “Describe video” buttons usable after temporary Telegram delivery errors, and allows retrying if the request acknowledgement fails.
- Supports recordings up to 10 minutes and 20 MB.
- Lets users choose their mode and languages through commands and buttons.
- Supports restricted access through a user allowlist or access for everyone.

Temporary media files are deleted after processing. Messages and replies remain in Telegram, and user preferences reset when the bot restarts.

The project also includes a command-line tool for transcribing local audio files.
