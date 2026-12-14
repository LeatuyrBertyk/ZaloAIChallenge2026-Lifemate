"""Zalo AI Challenge 2026 - LifeMate Voice-to-Action Agentic AI Package.

Core runtime modules:
- `lifemate.asr`: Dual-ASR engine (Whisper-large-v3-turbo + PhoWhisper-medium) with transcript healing.
- `lifemate.prompting`: Dynamic tool filtering, temporal anchor tables, and multi-turn prompt construction.
- `lifemate.agent`: Multi-step tool-calling agent runtime with precision-safe guardrails and LLM backends.
- `lifemate.lora_utils`: Pure-PyTorch LoRA injection, serialization, merging, and in-place adapter swapping.
"""

__version__ = "1.0.0"
