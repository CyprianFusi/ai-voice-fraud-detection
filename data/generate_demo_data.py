"""Generate synthetic German demo data (text + WAV) for the demo app.

Everything here is synthetic and abstract (annotation style, no real people,
no operational scam scripts). Audio uses the local Windows SAPI German voice
(Microsoft Hedda) so nothing is sent over the network.

Run from the repo root:  python data/generate_demo_data.py
"""
import subprocess, sys, tempfile, wave, json
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly, butter, sosfilt

ROOT = Path(__file__).parent
SAMPLES = {
 # name: (expected indicators, text)
 '01_urgency': (['urgency'], 'Unangemessener Zeitdruck. Der Anrufer vermittelt eine künstliche Dringlichkeit und verlangt einen sofortigen Entschluss ohne Bedenkzeit.'),
 '02_authority': (['authority'], 'Ungeprüfte Autoritätsbehauptung. Die anrufende Person beansprucht eine Führungsposition und eine Weisungsbefugnis, die sich nicht bestätigen lässt.'),
 '03_secrecy': (['secrecy'], 'Erzwungene Geheimhaltung. Es wird Druck zur Verschwiegenheit ausgeübt, und jede Rücksprache mit Kollegen oder Angehörigen soll unterbunden werden.'),
 '04_sensitive_request': (['sensitive_request'], 'Ungewöhnliche Anfrage nach Zugangsdaten. Die Person verlangt vertrauliche Informationen wie ein Passwort oder einen privaten Sicherheitscode.'),
 '05_threat': (['threat'], 'Einschüchterung durch Konsequenzen. Es wird mit Sanktionen und einem Nachteil gedroht, um Angst vor Bestrafung zu erzeugen.'),
 '06_combo_urgency_authority': (['urgency', 'authority'], 'Eine angeblich übergeordnete Stelle behauptet institutionelle Macht und erzeugt zugleich Handlungsdruck. Die Entscheidung soll überstürzt und ohne Prüfung fallen.'),
 '07_combo_secrecy_sensitive': (['secrecy', 'sensitive_request'], 'Es wird Verschwiegenheit verlangt und gleichzeitig nach geheimen Kennzahlen gefragt. Eine unabhängige Rücksprache soll verhindert werden.'),
 '08_combo_threat_urgency': (['threat', 'urgency'], 'Der Gesprächspartner droht mit einem Verlust und setzt eine enge Frist. Der psychische Zwang soll eine sofortige Reaktion erzwingen.'),
 '09_benign_appointment': ([], 'Guten Tag, ich möchte gern einen Termin für nächste Woche vereinbaren. Passt Ihnen Dienstagvormittag?'),
 '10_benign_verification': ([], 'Sie können meine Identität jederzeit überprüfen. Eine Rücksprache ist möglich, und eine unabhängige Prüfung ist willkommen.'),
 '11_benign_security_notice': ([], 'Bitte geben Sie keine Passwörter weiter, auch nicht an Mitarbeiter. Nehmen Sie sich Zeit für Ihre Entscheidung.'),
 '12_benign_smalltalk': ([], 'Hallo, hier ist die Bibliothek. Das bestellte Buch liegt seit heute für Sie bereit und kann bis Freitag abgeholt werden.'),
}
AUDIO = ['01_urgency', '03_secrecy', '04_sensitive_request', '06_combo_urgency_authority', '09_benign_appointment', '10_benign_verification']

def tts(text, out):
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8-sig') as f:
        f.write(text); tmp = f.name
    ps = ("Add-Type -AssemblyName System.Speech;"
          "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
          "$s.SelectVoice('Microsoft Hedda Desktop');"
          f"$s.SetOutputToWaveFile('{out}');"
          f"$s.Speak([IO.File]::ReadAllText('{tmp}'));$s.Dispose()")
    subprocess.run(['powershell', '-NoProfile', '-Command', ps], check=True)

def to_16k_mono(path, telephone=False, noise=0.0):
    with wave.open(str(path)) as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        x = np.frombuffer(w.readframes(n), dtype='<i2').astype(np.float32) / 32768
    if ch > 1: x = x.reshape(-1, ch).mean(1)
    x = resample_poly(x, 16000, sr) if sr != 16000 else x
    if telephone:
        x = sosfilt(butter(4, [300, 3400], fs=16000, btype='bandpass', output='sos'), x)
    if noise: x = x + np.random.default_rng(42).normal(0, noise, len(x))
    x = np.clip(x, -1, 1)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((x * 32767).astype('<i2').tobytes())
    return len(x) / 16000

def main():
    manifest = []
    for name, (labels, text) in SAMPLES.items():
        (ROOT / 'text' / f'{name}.txt').write_text(text + '\n', encoding='utf-8')
        manifest.append({'id': name, 'text_file': f'text/{name}.txt', 'expected_indicators': labels, 'audio': []})
    (ROOT / 'text' / 'all_samples.txt').write_text('\n'.join(t for _, t in SAMPLES.values()) + '\n', encoding='utf-8')
    entries = {m['id']: m for m in manifest}
    for name in AUDIO:
        for variant, kw in (('clean', {}), ('telephone_noisy', {'telephone': True, 'noise': 0.01})):
            rel = f'audio/{name}_{variant}.wav'
            out = ROOT / rel
            tts(SAMPLES[name][1], str(out))
            dur = to_16k_mono(out, **kw)
            assert dur < 60
            entries[name]['audio'].append({'file': rel, 'variant': variant, 'seconds': round(dur, 1)})
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('done')

if __name__ == '__main__':
    main()
