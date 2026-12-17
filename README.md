<div align="center">
  <img src="https://raw.githubusercontent.com/CyprianFusi/ai-voice-fraud-detection/main/assets/binati_logo.png" alt="BINATI AI Logo" width="75"/><strong></strong>

# AI-Powered Voice Fraud and Social Engineering Detection

Independent defensive research prototype, not affiliated with TrueSpeech. Not a validated fraud detector.

  _By **Cyprian Fusi @ BINATI AInalytics**_
</div>

## Screenshots

![Start screen of the Voice Fraud Research Demonstrator](assets/ui_1.png)
*Start screen: research-use disclaimer, adjustable review threshold (default 0.50), German text input with "Analyse text", and a consent checkbox that must be ticked before WAV upload (max. 60 s) is enabled.*

![Text analysis result](assets/ui_2.png)
*Text mode: a synthetic German annotation ("Unangemessener Zeitdruck...") is scored per indicator. Urgency scores about 0.92, above the 0.50 threshold, so the status is `review`. The other four indicators stay near 0.15.*

![Audio analysis, window 0](assets/ui_3.png)
*Audio mode, first window (0-8 s): after consent, a WAV file is transcribed locally and scored. Sensitive-request scores about 0.80 and the window is flagged `review`. Per-window processing time is reported.*

![Audio analysis, window 1](assets/ui_4.png)
*Audio mode, second overlapping window (4-10 s): sensitive-request again leads (about 0.60), showing how scores vary between the overlapping 8 s windows (4 s hop) of one recording.*

## Quick start (Windows PowerShell)
```powershell
conda create -n voice-fraud python=3.11 -y
conda activate voice-fraud
python -m pip install -r requirements.txt
python run.py
python -m pytest -q
python -m pip install -r requirements-audio.txt
```
Download the multilingual ASR model once on a connected machine (no user audio is transmitted by this command):
```powershell
python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')"
python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```
The app subsequently requests cached model files only. For stronger isolation disconnect networking after installation. Use consented WAV files up to 60 seconds. No application-level audio or transcript persistence; framework memory, browser and OS caches are not guaranteed to be erased. Do not expose the app to a network. No microphone or PBX integration.

## Architecture
WAV -> mono/16 kHz -> overlapping 8 s windows (4 s hop) -> local German ASR -> character TF-IDF / one-vs-rest logistic regression -> per-window review indicators. Text mode bypasses ASR. Scores are uncalibrated and not fraud probabilities. No indicator detected does not mean safe. Optional telephone bandpass and noise simulation are available in audio.py, not applied by default. No codec simulation or voice cloning.

## Evaluation
36 hand-written abstract German risk annotations and benign examples, 24 training and 12 held out by index. These are not actual dialogue transcripts, and labels are single-positive or all-negative. The baseline performs poorly on unseen phrases (macro F1 0.1333); it is a pipeline smoke test, not evidence of detection capability. See results/metrics.json. No real calls, ASR accuracy or hardware latency evaluation. Batch timing measures classifier only. Four core tests passed locally. Audio model and UI not exercised here. Do not load untrusted joblib files. The UI trains the same baseline in memory rather than loading the exported model.

## Research roadmap
Collect ethically approved, consented German dialogue data with benign hard negatives and independently annotated multi-label examples. Split by speaker, conversation and scenario family; measure inter-annotator agreement, WER, macro F1, false alarms per hour, time to first alert and calibration. Compare word/character baseline with pretrained German encoder and LoRA; evaluate quantized ASR and classifier variants on target hardware, reporting peak memory and real-time factor. Add bounded live audio buffering only after consent and privacy review. No attack script generation or impersonation tooling is included.

## References
- https://www.unibw.de/code-events/code2026/innot/pitch04
- https://github.com/SYSTRAN/faster-whisper
- https://huggingface.co/docs/transformers/peft
