# Local WenetSpeech-Yue speech generation

The model is ASLP-lab/Cosyvoice2-Yue (Apache-2.0 model card). This is an experimental generator, not a validated pronunciation engine. The script has not been run with model weights in the assistant environment. A local NVIDIA GPU is recommended; CPU may be slow or unsupported by particular dependencies. Use Linux or WSL2 for the documented installation. No paid API is required, but you need compute, disk space and internet for the model download.

1. Follow the [official model installation instructions](https://huggingface.co/ASLP-lab/Cosyvoice2-Yue) to clone CosyVoice recursively and set up its Python 3.10 environment. If the latest CosyVoice API differs from the model card, use a compatible CosyVoice2 version. Do not install the entire WenetSpeech-Yue corpus.
2. Open the game Voice Lab and export ratings + test sentences as JSON.
3. Prepare a short, clean Cantonese reference WAV from a speaker who explicitly permits the intended voice generation and distribution. Keep the reference file private. Use separate permitted references for different characters.
4. From your game repository, in the CosyVoice environment, run:

```bash
python tools/generate_wenet.py --cosyvoice /path/to/CosyVoice --requests /path/to/open-outcry-voice-lab.json --reference /path/to/reference.wav --speaker Mei --limit 3 --takes 2
```

5. In Voice Lab, under Generated game sentences, import `wenet-candidates/candidates.json` and compare against device speech. The pack is for local audition only and contains embedded audio. Rate the tones, naturalness and clarity. It does not change career progress.
6. Repeat with another permitted reference for another character, or use `--model ASLP-lab/Cosyvoice2-Yue-ZoengJyutGaai` to evaluate the storytelling-tuned model. Review all takes. No generated sample is approved automatically.
7. For approved clips, see [VOICE_PACK.md](../VOICE_PACK.md) to publish reviewed audio. Check the source voice permissions before publishing. Do not commit raw reference recordings or unapproved audio.

GitHub Pages is static hosting; it cannot execute Python model inference. The public research demo is available for listening, but its official hosted generator has reported a runtime error. Generate locally and publish approved clips to avoid ongoing server cost.
