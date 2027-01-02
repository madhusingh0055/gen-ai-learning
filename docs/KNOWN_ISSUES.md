# Known Issues & Environment Limitations

1. **Windows Application Control DLL blocks:** `jiter`, `grpcio/cygrpc`, and `ormsgpack` (imported by `langgraph` and `langchain_mcp_adapters`) are blocked by OS policy on this dev host. `capstone/app.py` avoids importing `ormsgpack` at startup so the unified API runs cleanly.
2. **CPU-only host (7.79 GB total RAM, ~0.97 GB free):** GPU QLoRA/fine-tuning and heavy packages (`torch`, `ragas`, `deepeval`, `pandas`) are intentionally not installed locally.
3. **No local Docker / `kubectl` / Helm:** Container builds and Kubernetes rollouts are statically validated (`13/13` YAML valid) and ready for CI or Linux hosts.
4. **Live NVIDIA NIM / STT / TTS / VLM calls:** Not executed offline; deterministic tests use explicit mocks and honest capability errors.
5. **Pre-existing `session29.md`:** Emptied externally in local editor; intentionally left untouched (restore with `git checkout -- session29.md`).
