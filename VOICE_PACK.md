# Reviewed Cantonese audio

The game can play full-sentence recordings before falling back to device speech. No paid API is needed. The public voice-pack.json starts empty; the game does not claim that its existing synthesized voices are pronunciation references.

## Review workflow

1. In Settings → Reviewed Cantonese audio, export the sentences heard so far. The export contains exact speaker/text pairs, including randomized tickets.
2. Record consenting native Hong Kong Cantonese speakers, or generate candidate whole sentences locally using a model such as [WenetSpeech-Yue TTS](https://huggingface.co/ASLP-lab/WSYue-TTS). [Listen to model demos](https://aslp-lab.github.io/WenetSpeech-Yue/) before selecting a model. Review the model's license and reference-audio permissions before distribution.
3. Have a fluent speaker verify every sentence, lexical tone, colloquial phrasing, English code-switch, number, and sentence-level intonation. Reject or re-record incorrect clips. Do not mark AI-generated audio approved solely because the model generated it.
4. Put the approved audio files in audio/ and list each in voice-pack.json. The speaker and text must exactly match the exported request (outer whitespace is ignored). Example structure, with no actual clip supplied:

```json
{"version":1,"clips":[{"speaker":"Mei","text":"早晨呀！你飲咗咖啡未呀？今日個市好似幾靜喎。","src":"audio/mei-001.mp3","approved":true}]}
```

5. Commit the manifest and audio files to GitHub Pages. Alternatively, import a version-1 JSON pack in the game for the current browser session; it may contain embedded base64 audio data URLs for local testing. Do not commit any private recording without permission.

The review-only switch displays transcripts rather than using unverified synthesis for unavailable audio. Never confuse a slowed or pitch-shifted device voice with a validated pronunciation model. The intended learning method is listening, repeating full utterances and then comparing with the reviewed recording.
