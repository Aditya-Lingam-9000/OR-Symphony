"""
Surgical State Engine — the central orchestrator for OR-Symphony.

Combines:
  - RollingBuffer (Phase 3) — transcript accumulation + aging
  - EventExtractor (Phase 3) — rule-based event detection
  - LLMEngine (Phase 4) — MedGemma / mock inference
  - PromptTemplates (Phase 4) — structured prompt construction

The StateEngine is the single interface that downstream consumers
(FastAPI in Phase 5, React frontend in Phase 6) interact with.

Usage:
    engine = StateEngine()                    # mock mode (local dev)
    engine = StateEngine(model_path="...")     # real mode (Kaggle/GPU)

    # Feed transcript chunks (from MedASR)
    engine.ingest("incision at midline")
    engine.ingest("bovie on 30 watts")

    # Get structured surgical state
    state = engine.get_state()   # → dict with phase, meds, vitals, etc.

    # Get raw context (for debugging)
    context = engine.get_context()
"""

import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional

from .event_extractor import EventExtractor
from .llm_engine import LLMEngine
from .prompt_templates import (
    SYSTEM_PROMPT,
    build_context_prompt,
    build_full_prompt,
    parse_llm_response,
    _default_state,
)
from .rolling_buffer import RollingBuffer

logger = logging.getLogger(__name__)


class StateEngine:
    """Surgical state engine — the brain of OR-Symphony.

    Orchestrates transcript buffering, event extraction, and LLM
    inference to produce a real-time structured view of the operating room.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        mode: str = "auto",
        buffer_window_s: float = 180.0,
        model_format: str = "gemma",
        n_ctx: int = 4096,
        n_threads: int = 4,
        n_gpu_layers: int = 0,
        temperature: float = 0.1,
        inference_interval_s: float = 5.0,
        verbose: bool = False,
    ):
        """Initialize the state engine.

        Args:
            model_path: Path to GGUF model. None = mock mode.
            mode: LLM mode — "real", "mock", or "auto".
            buffer_window_s: Rolling buffer window in seconds.
            model_format: Prompt format — "gemma", "llama", "generic".
            n_ctx: LLM context window size.
            n_threads: CPU threads for LLM inference.
            n_gpu_layers: GPU offload layers (0=CPU, -1=all GPU).
            temperature: LLM sampling temperature.
            inference_interval_s: Minimum seconds between LLM calls.
            verbose: Enable verbose logging.
        """
        # Core components
        self._buffer = RollingBuffer(window_s=buffer_window_s)
        self._extractor = EventExtractor()
        self._llm = LLMEngine(
            model_path=model_path,
            mode=mode,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            temperature=temperature,
            verbose=verbose,
        )

        self._model_format = model_format
        self._inference_interval_s = inference_interval_s

        # State tracking
        self._current_state: Dict[str, Any] = _default_state()
        self._last_inference_time: float = 0.0
        self._inference_count: int = 0
        self._lock = threading.Lock()

        # History for debugging/auditing
        self._state_history: List[Dict[str, Any]] = []
        self._max_history = 100

        logger.info(
            f"StateEngine initialized: llm_mode={self._llm.mode}, "
            f"buffer={buffer_window_s}s, format={model_format}, "
            f"interval={inference_interval_s}s"
        )

    @property
    def llm_mode(self) -> str:
        """Current LLM mode: 'real' or 'mock'."""
        return self._llm.mode

    @property
    def current_state(self) -> Dict[str, Any]:
        """Most recent surgical state dict."""
        with self._lock:
            return dict(self._current_state)

    @property
    def inference_count(self) -> int:
        """Number of LLM inferences performed."""
        return self._inference_count

    def ingest(self, text: str) -> Dict[str, Any]:
        """Ingest a transcript chunk and optionally run inference.

        This is the main entry point for MedASR output. It:
          1. Extracts rule-based events from the text
          2. Adds the text + events to the rolling buffer
          3. Optionally triggers LLM inference if enough time has passed

        Args:
            text: Transcript text from MedASR.

        Returns:
            Dict with 'events' extracted and 'inference_triggered' flag.
        """
        if not text or not text.strip():
            return {"events": [], "inference_triggered": False}

        # Step 1: Extract events via rules
        events = self._extractor.extract(text)
        event_dicts = [e.to_dict() for e in events]

        # Step 2: Add to buffer
        self._buffer.add(text, events=event_dicts)

        # Step 3: Check if we should run inference
        inference_triggered = False
        now = time.time()
        if now - self._last_inference_time >= self._inference_interval_s:
            self._run_inference()
            inference_triggered = True

        logger.debug(
            f"Ingested {len(text)} chars, {len(events)} events, "
            f"inference={'yes' if inference_triggered else 'no'}"
        )

        return {
            "events": event_dicts,
            "inference_triggered": inference_triggered,
        }

    def force_inference(self) -> Dict[str, Any]:
        """Force an LLM inference immediately, ignoring the interval.

        Returns:
            The updated surgical state dict.
        """
        self._run_inference()
        return self.current_state

    def get_state(self) -> Dict[str, Any]:
        """Get the current surgical state.

        This returns the last computed state without triggering new
        inference. The state is enriched with metadata.

        Returns:
            Dict with full surgical state + metadata.
        """
        with self._lock:
            state = dict(self._current_state)

        # Add metadata
        state["_meta"] = {
            "llm_mode": self._llm.mode,
            "inference_count": self._inference_count,
            "buffer_entries": self._buffer.entry_count,
            "buffer_chars": self._buffer.total_chars,
            "last_inference_ago_s": round(
                time.time() - self._last_inference_time, 1
            )
            if self._last_inference_time > 0
            else None,
        }

        return state

    def get_context(self) -> Dict[str, Any]:
        """Get the raw buffer context (for debugging).

        Returns:
            Dict from RollingBuffer.get_context_for_llm().
        """
        return self._buffer.get_context_for_llm()

    def get_prompt(self) -> str:
        """Get the prompt that would be sent to the LLM (for debugging).

        Returns:
            Formatted prompt string.
        """
        context = self._buffer.get_context_for_llm()
        return build_full_prompt(context, model_format=self._model_format)

    def get_state_history(self, n: int = 10) -> List[Dict[str, Any]]:
        """Get the last N state snapshots (for auditing).

        Args:
            n: Number of recent states to return.

        Returns:
            List of state dicts (most recent last).
        """
        with self._lock:
            return list(self._state_history[-n:])

    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics.

        Returns:
            Dict with stats from all components.
        """
        return {
            "llm": self._llm.stats,
            "buffer": {
                "entries": self._buffer.entry_count,
                "chars": self._buffer.total_chars,
                "window_s": self._buffer.window_s,
            },
            "state_engine": {
                "inference_count": self._inference_count,
                "state_history_size": len(self._state_history),
                "current_phase": self._current_state.get("surgical_phase", "unknown"),
            },
        }

    def reset(self):
        """Reset the state engine: clear buffer, reset state."""
        self._buffer.clear()
        with self._lock:
            self._current_state = _default_state()
            self._state_history.clear()
            self._last_inference_time = 0.0
            self._inference_count = 0
        logger.info("StateEngine reset")

    def _run_inference(self):
        """Run LLM inference on the current buffer context."""
        context = self._buffer.get_context_for_llm()

        # Skip if buffer is empty
        if not context.get("transcript", "").strip():
            logger.debug("Skipping inference — empty transcript")
            return

        # Build user prompt from context
        user_prompt = build_context_prompt(context)

        # Run LLM (chat completion for real, keyword scan for mock)
        try:
            result = self._llm.generate_chat(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_tokens=512,
            )

            # Parse response
            state = parse_llm_response(result["text"])

            # Add inference metadata
            state["_inference"] = {
                "tokens": result["tokens_generated"],
                "latency_s": result["latency_s"],
                "mode": result["mode"],
                "timestamp": time.time(),
            }

            # Update state
            with self._lock:
                self._current_state = state
                self._state_history.append(state)
                if len(self._state_history) > self._max_history:
                    self._state_history = self._state_history[-self._max_history:]

            self._last_inference_time = time.time()
            self._inference_count += 1

            logger.info(
                f"Inference #{self._inference_count}: "
                f"phase={state.get('surgical_phase')}, "
                f"meds={len(state.get('medications_active', []))}, "
                f"risks={len(state.get('risk_flags', []))}, "
                f"latency={result['latency_s']}s"
            )

        except Exception as e:
            logger.error(f"LLM inference failed: {e}", exc_info=True)

    def __repr__(self) -> str:
        return (
            f"StateEngine(llm={self._llm.mode}, "
            f"buffer={self._buffer.entry_count} entries, "
            f"phase={self._current_state.get('surgical_phase', '?')})"
        )
