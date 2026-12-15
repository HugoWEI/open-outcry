"""Generate synthetic Cantonese reference candidates, without human recordings.
Adapted from the direct inference route in the ASLP-lab/WenetSpeech-Yue-TTS demo.
Private non-commercial evaluation: HKUSTAudio/xcodec2-hf weights are CC-BY-NC-4.0.
"""
import argparse
import re
from pathlib import Path
import torch
import soundfile as sf
from transformers import AutoModelForCausalLM, AutoTokenizer, Xcodec2Model, set_seed

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--text", default="早晨呀，今日天气几好喎。不如我哋饮杯咖啡，阵间再一齐出去行吓啦。")
    p.add_argument("--seed", type=int, default=1040)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model_id = "ASLP-lab/LLasa-1B-Yue-Update"
    codec_id = "HKUSTAudio/xcodec2-hf"
    assert torch.cuda.is_available(), "Enable GPU first."
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
    codec = Xcodec2Model.from_pretrained(codec_id).cuda().eval()
    text = a.text
    chat = [
        {"role": "user", "content": "Convert the text to speech:<|TEXT_UNDERSTANDING_START|>" + text + "<|TEXT_UNDERSTANDING_END|>"},
        {"role": "assistant", "content": "<|SPEECH_GENERATION_START|>"}
    ]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, continue_final_message=True)
    ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
    end = tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
    for i in range(1, a.count + 1):
        set_seed(a.seed+i)
        with torch.inference_mode():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=800,
                eos_token_id=end, pad_token_id=end, do_sample=True, top_p=1.0,
                temperature=0.8, repetition_penalty=1.1)
            tokens = tokenizer.convert_ids_to_tokens(out[0, ids.shape[1]:].tolist())
            codes = [int(m.group(1)) for t in tokens if (m := re.fullmatch(r"<\|s_(\d+)\|>", t))]
            if not codes:
                print(f"Reference {i} failed: no speech tokens"); continue
            audio_codes = torch.tensor(codes, device="cuda", dtype=torch.long)[None, None, :]
            wave = codec.decode(audio_codes).audio_values[0, 0].float().cpu().numpy()
        duration = len(wave)/16000
        if not 3 <= duration <= 16:
            print(f"Reference {i} rejected: {duration:.1f} sec"); continue
        path = a.out / f"reference-{i:02d}.wav"
        sf.write(path, wave, 16000)
        print(f"Generated {path}: {duration:.1f} sec", flush=True)

if __name__ == "__main__":
    main()
