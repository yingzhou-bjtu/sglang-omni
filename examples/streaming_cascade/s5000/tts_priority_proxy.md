# S5000 cascade helpers

## TTS priority proxy

`tts_priority_proxy.py` sits in front of a loopback TTS service and a dedicated
loopback SGLang server. The first speech request in each continuous speech
period pauses generation in place for at most 1.25 seconds, lets TTS produce its
first audio burst, then resumes chat decoding. Further speech requests in that
same active period do not pause the LLM again. A later speech period after all
speech requests drain gets one fresh priority burst.

```bash
python examples/streaming_cascade/s5000/tts_priority_proxy.py \
    --port 8006 \
    --tts-url http://127.0.0.1:8005 \
    --llm-url http://127.0.0.1:8000
```

Both origins must be plain HTTP loopback origins and must be different
services. The proxy forwards only `/v1/audio/speech` and `/v1/models`, preserves
streamed response bodies, and resumes the LLM when a client disconnects or the
proxy is cancelled. Tune both windows only from measured first-PCM and decoding
progress results.
