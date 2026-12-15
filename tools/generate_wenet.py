"""Generate unreviewed full-sentence WenetSpeech-Yue candidates for Voice Lab.

Run with Python 3.10 in the CosyVoice environment documented in README.md.
Reference WAVs must be recordings you have permission to use.
"""
import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cosyvoice", required=True, type=Path, help="Local CosyVoice checkout")
    parser.add_argument("--requests", required=True, type=Path, help="Voice Lab exported JSON")
    parser.add_argument("--reference", required=True, type=Path, help="Consented Cantonese reference WAV")
    parser.add_argument("--speaker", help="Only generate for this game character")
    parser.add_argument("--model", default="ASLP-lab/Cosyvoice2-Yue")
    parser.add_argument("--model-dir", type=Path, help="Local model weights downloaded from Hugging Face")
    parser.add_argument("--raw-text", action="store_true", help="Use already-spelled-out dialogue without external text normalization resources")
    parser.add_argument("--limit", default=3, type=int)
    parser.add_argument("--takes", default=2, type=int)
    parser.add_argument("--output", default=Path("wenet-candidates"), type=Path)
    args = parser.parse_args()
    root = args.cosyvoice.resolve()
    sys.path[:0] = [str(root), str(root / "third_party" / "Matcha-TTS")]
    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import CosyVoice2
    from cosyvoice.utils.file_utils import load_wav
    requests = json.loads(args.requests.read_text(encoding="utf-8"))["requests"]
    requests = [r for r in requests if r.get("text") and r.get("speaker")
                and (args.speaker is None or r["speaker"] == args.speaker)]
    if not requests or args.limit < 1 or args.takes < 1:
        parser.error("No requests selected or invalid limit/takes")
    if not args.reference.is_file():
        parser.error("Reference recording not found")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.raw_text:
        # The pinned CosyVoice frontend initializes its optional normalizers
        # eagerly, even when inference uses text_frontend=False.
        # Avoid that network dependency only for explicitly prepared text.
        import cosyvoice.cli.frontend as frontend
        class DisabledNormalizer:
            def __init__(self, *args, **kwargs):
                pass
            def normalize(self, text):
                raise RuntimeError("Raw-text mode requires text_frontend=False")
        frontend.use_ttsfrd = False
        frontend.ZhNormalizer = DisabledNormalizer
        frontend.EnNormalizer = DisabledNormalizer
        print("Raw-text mode: no ModelScope normalizer download.", flush=True)
    model = CosyVoice2(str(args.model_dir.resolve()) if args.model_dir else args.model, load_jit=False, load_trt=False, fp16=False)
    prompt = load_wav(str(args.reference.resolve()), 16000)
    pack = {"version": 1, "candidates": []}
    for req in requests[:args.limit]:
        text, speaker = req["text"], req["speaker"]
        for take in range(1, args.takes + 1):
            ident = hashlib.sha256((speaker + text + args.model).encode()).hexdigest()[:16]
            path = output / f"{ident}-{take}.wav"
            # Use the model's Cantonese instruction, not artificial pitch shifts.
            with torch.inference_mode():
                parts = [x["tts_speech"].detach().cpu() for x in
                         model.inference_instruct2(text, "用粤语说这句话", prompt, stream=False, text_frontend=not args.raw_text)]
            if not parts:
                raise RuntimeError(f"No speech generated for {speaker}: {text}")
            waveform = torch.cat(parts, dim=-1)
            torchaudio.save(str(path), waveform, model.sample_rate)
            pack["candidates"].append({"speaker": speaker, "text": text,
                "model": args.model, "take": f"take {take}",
                "src": "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii"),
                "approved": False})
            (output / "candidates.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
            print(f"Generated {path}", flush=True)
    print("Import candidates.json into Voice Lab. All clips require native-speaker review.")

if __name__ == "__main__":
    main()
