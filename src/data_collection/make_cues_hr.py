"""Generate the Croatian spoken cues once, with the Windows voice "Microsoft Matej".

    python src\\data_collection\\make_cues_hr.py            (writes data\\cues_hr\\)

Writes one <cue_id>.wav per protocol cue plus cues.json ({cue_id: Croatian text}).
record_session.py --cue-audio-dir data\\cues_hr then plays these files and shows the
Croatian text on screen. The translations are the ones approved by the ethics
committee (appendix 4 of the application). Matej is a OneCore voice, which the
older System.Speech API cannot see, so this uses the Windows.Media API.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_collection.protocol import build_session
from data_collection.record_session import cue_id

ROOT = SRC.parent

CROATIAN = {
    "Sit as you would drive. Press space when ready.": "Sjednite kao za vožnju.",
    "Look straight at the road and keep still.": "Gledajte ravno na cestu i mirujte.",
    "Now look at the road and behave naturally. Blink as you normally do.":
        "Sada gledajte cestu i ponašajte se prirodno. Trepćite kao inače.",
    "Next, the speedometer.": "Sljedeće: brzinomjer.",
    "Next, the left side mirror.": "Sljedeće: lijevi bočni retrovizor.",
    "Next, the right side mirror.": "Sljedeće: desni bočni retrovizor.",
    "Next, the rear-view mirror.": "Sljedeće: unutarnji retrovizor.",
    "Next, the center screen.": "Sljedeće: središnji zaslon.",
    "Next, your phone, in your lap.": "Sljedeće: Vaš mobitel u krilu.",
    "Next, close your eyes at the high tone.": "Sljedeće: zatvorite oči na visoki ton.",
    "Cover your left eye with your left hand. Keep both eyes open.":
        "Prekrijte lijevo oko lijevom rukom. Držite oba oka otvorena.",
    "Cover your right eye with your right hand. Keep both eyes open.":
        "Prekrijte desno oko desnom rukom. Držite oba oka otvorena.",
    "Hold your phone in front of your left eye. Keep both eyes open.":
        "Držite mobitel ispred lijevog oka. Držite oba oka otvorena.",
    "Hold your phone in front of your right eye. Keep both eyes open.":
        "Držite mobitel ispred desnog oka. Držite oba oka otvorena.",
    "Keep covering. Close both eyes at the high tone.": "Nastavite prekrivati. Zatvorite oba oka na visoki ton.",
    "Lower your hand and look at the road.": "Spustite ruku i gledajte cestu.",
    "Put the phone back in your lap and look at the road.": "Vratite mobitel u krilo i gledajte cestu.",
    "Cover both eyes with your hands.": "Prekrijte oba oka rukama.",
    "Lower your hands and look at the road.": "Spustite ruke i gledajte cestu.",
    "Look over your left shoulder.": "Pogledajte preko lijevog ramena.",
    "Look over your right shoulder.": "Pogledajte preko desnog ramena.",
    "Look back at the road.": "Ponovno pogledajte cestu.",
    "Please put on the sunglasses. Press space when ready.": "Molimo stavite sunčane naočale.",
    "Look at the road and behave naturally.": "Gledajte cestu i ponašajte se prirodno.",
    "Please take off the sunglasses. Press space when ready.": "Molimo skinite sunčane naočale.",
    "Thank you, the recording is complete.": "Hvala, snimanje je završeno.",
}

_WINRT_SCRIPT = r"""
param([string]$jobs, [string]$voice)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$t) { $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(-1) | Out-Null; $task.Result }
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$selected = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.DisplayName -like "*$voice*" } | Select-Object -First 1
if (-not $selected) { throw "Voice '$voice' is not installed." }
$synth.Voice = $selected
foreach ($job in (Get-Content -Raw -Encoding UTF8 $jobs | ConvertFrom-Json)) {
    $stream = Await ($synth.SynthesizeTextToStreamAsync($job.text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
    $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
    $size = [uint32]$stream.Size
    $null = Await ($reader.LoadAsync($size)) ([uint32])
    $bytes = New-Object byte[] $size
    $reader.ReadBytes($bytes)
    [System.IO.File]::WriteAllBytes($job.path, $bytes)
}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "cues_hr")
    parser.add_argument("--voice", default="Matej")
    args = parser.parse_args()

    cues = {s.cue for quick in (False, True) for s in build_session(0, quick=quick) if s.cue}
    missing = sorted(cues - set(CROATIAN))
    if missing:
        raise SystemExit("No Croatian translation for:\n  " + "\n  ".join(missing))

    args.output.mkdir(parents=True, exist_ok=True)
    texts = {cue_id(cue): CROATIAN[cue] for cue in sorted(cues)}
    with tempfile.TemporaryDirectory() as temporary:
        script, jobs = Path(temporary) / "speak.ps1", Path(temporary) / "jobs.json"
        script.write_text(_WINRT_SCRIPT, encoding="utf-8-sig")
        jobs.write_text(json.dumps([{"text": t, "path": str((args.output / f"{cid}.wav").resolve())}
                                    for cid, t in texts.items()], ensure_ascii=False), encoding="utf-8")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                        "-jobs", str(jobs), "-voice", args.voice], check=True, timeout=600)
    (args.output / "cues.json").write_text(json.dumps(texts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SUCCESS] {len(texts)} Croatian cues in {args.output.resolve()}")


if __name__ == "__main__":
    main()
