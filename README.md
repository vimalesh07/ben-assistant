# BEN 🤖

A local-first voice assistant for Windows, written in Python. Speak (or type) a command and BEN does it.

This is the **basic edition** of the project.

## What it can do

| Say | What happens |
|---|---|
| `Ben, are you there?` | Answers you |
| `Ben, what time is it?` | Tells the time |
| `Ben, what is the battery percentage?` | Reads your battery |
| `Ben, search Google for quantum computing` | Opens the search in Chrome |
| `Ben, play Arcade` | Finds and plays the song in Spotify |
| `Ben, give me the top 3 news stories in the world` | Reads the headlines |

There are also commands for apps, volume, timers, files, YouTube and WhatsApp Desktop.

## You need

- Windows 10 or 11
- Python 3.10
- Google Chrome and the Spotify **desktop app** (for those commands)
- A microphone (for voice mode)

## Install

```powershell
git clone https://github.com/vimalesh07/ben-assistant.git
cd ben-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[voice]"
```

## Run

```powershell
python run_ben.py                                 # desktop app
python -m ben_assistant.main --voice              # voice mode
python -m ben_assistant.main --interactive        # type commands
python -m ben_assistant.main --text "what time is it"
```

The first voice run downloads the Whisper `base` speech model. If BEN picks the wrong microphone, run `--list-mics`, then add `--mic-device <number>`.

## Optional: open conversation

Install [Ollama](https://ollama.com), then:

```powershell
ollama pull llama3.2
python -m ben_assistant.main --voice --brain ollama --brain-model llama3.2
```

## Settings

`.env.example` lists the available options. Set them as Windows environment variables; BEN does not load a `.env` file by itself.

## Privacy

- Speech recognition runs on your computer.
- News, web research, weather and browser commands use the internet. Weather may estimate your location from your IP address.
- BEN keeps its memory in `ben_assistant/memory.json` and its logs in `logs/`. Git ignores both, so don't share them.

## Not included

Guided movie booking and the UI source code are not part of this basic edition. The desktop UI is included prebuilt.
