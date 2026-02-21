"""
Microphone streaming module for OR-Symphony.

Captures live audio from the system microphone in overlapping chunks,
suitable for feeding into MedASR for real-time transcription.

Design:
    - Uses sounddevice.InputStream with a callback to capture audio continuously.
    - Accumulates raw samples in an internal buffer.
    - When the buffer reaches `chunk_duration` seconds of audio, a chunk is
      sliced off, the buffer rewinds by `overlap_duration` seconds, and the
      chunk is pushed to a thread-safe output deque.
    - Downstream consumers (ASR pipeline) call get_chunk() to pop chunks.

Configuration (via .env or constructor args):
    AUDIO_SAMPLE_RATE     = 16000  (Hz, required by MedASR)
    AUDIO_CHUNK_DURATION_S = 7     (seconds per chunk)
    AUDIO_OVERLAP_DURATION_S = 2   (seconds of overlap between consecutive chunks)
    AUDIO_CHANNELS        = 1      (mono)
"""

import logging
import threading
import time
from collections import deque
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


class MicrophoneStream:
    """Continuous microphone capture with overlapping audio chunks.

    Produces fixed-length audio chunks (default 7s) with configurable overlap
    (default 2s) to ensure no words are split at chunk boundaries.

    Example:
        >>> stream = MicrophoneStream()
        >>> stream.start()
        >>> chunk = stream.get_chunk(timeout=10)  # blocks until chunk ready
        >>> print(chunk.shape)  # (112000,) for 7s at 16kHz
        >>> stream.stop()
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_duration_s: float = 7.0,
        overlap_duration_s: float = 2.0,
        channels: int = 1,
        max_buffer_size: int = 50,
        device: Optional[int] = None,
    ):
        """Initialize the microphone stream.

        Args:
            sample_rate: Audio sample rate in Hz. MedASR requires 16000.
            chunk_duration_s: Duration of each audio chunk in seconds.
            overlap_duration_s: Overlap between consecutive chunks in seconds.
                Must be less than chunk_duration_s.
            channels: Number of audio channels. Must be 1 (mono) for MedASR.
            max_buffer_size: Maximum number of chunks to keep in the output
                buffer. Oldest chunks are dropped when full.
            device: Sounddevice device index. None = system default microphone.
        """
        if overlap_duration_s >= chunk_duration_s:
            raise ValueError(
                f"overlap_duration_s ({overlap_duration_s}) must be less than "
                f"chunk_duration_s ({chunk_duration_s})"
            )
        if channels != 1:
            raise ValueError(f"Only mono (channels=1) is supported, got {channels}")

        self.sample_rate = sample_rate
        self.chunk_duration_s = chunk_duration_s
        self.overlap_duration_s = overlap_duration_s
        self.channels = channels
        self.max_buffer_size = max_buffer_size
        self.device = device

        # Derived values
        self.chunk_samples = int(sample_rate * chunk_duration_s)
        self.overlap_samples = int(sample_rate * overlap_duration_s)
        self.step_samples = self.chunk_samples - self.overlap_samples

        # Internal state
        self._accumulator = np.array([], dtype=np.float32)
        self._accumulator_lock = threading.Lock()
        self._output_buffer: deque = deque(maxlen=max_buffer_size)
        self._stream: Optional[sd.InputStream] = None
        self._is_active = False
        self._chunk_count = 0
        self._start_time: Optional[float] = None

        logger.info(
            f"MicrophoneStream initialized: rate={sample_rate}Hz, "
            f"chunk={chunk_duration_s}s, overlap={overlap_duration_s}s, "
            f"chunk_samples={self.chunk_samples}, step_samples={self.step_samples}"
        )

    @property
    def is_active(self) -> bool:
        """Whether the stream is currently capturing audio."""
        return self._is_active

    @property
    def chunk_count(self) -> int:
        """Total number of chunks produced since start."""
        return self._chunk_count

    @property
    def buffer_size(self) -> int:
        """Number of chunks currently waiting in the output buffer."""
        return len(self._output_buffer)

    @property
    def elapsed_time(self) -> float:
        """Seconds elapsed since stream started."""
        if self._start_time is None:
            return 0.0
        return time.time() - self._start_time

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status):
        """Sounddevice callback — runs in a separate thread.

        Accumulates incoming audio samples. When enough samples are collected
        for a full chunk, slices it off and pushes to the output buffer.

        Args:
            indata: Input audio data, shape (frames, channels).
            frames: Number of frames in this callback.
            time_info: Timing info from sounddevice.
            status: Stream status flags.
        """
        if status:
            logger.warning(f"Audio stream status: {status}")

        # Flatten to 1D mono
        audio_data = indata[:, 0].copy() if indata.ndim > 1 else indata.flatten().copy()

        with self._accumulator_lock:
            self._accumulator = np.concatenate([self._accumulator, audio_data])

            # Produce chunks as long as we have enough samples
            while len(self._accumulator) >= self.chunk_samples:
                chunk = self._accumulator[: self.chunk_samples].copy()
                # Rewind by keeping overlap portion
                self._accumulator = self._accumulator[self.step_samples:]
                self._output_buffer.append(chunk)
                self._chunk_count += 1
                logger.debug(
                    f"Chunk {self._chunk_count} produced "
                    f"({len(chunk)} samples, {len(chunk)/self.sample_rate:.2f}s). "
                    f"Buffer size: {len(self._output_buffer)}"
                )

    def start(self):
        """Start capturing audio from the microphone.

        Raises:
            RuntimeError: If the stream is already active.
            sd.PortAudioError: If the microphone cannot be opened.
        """
        if self._is_active:
            raise RuntimeError("Stream is already active")

        # Reset state
        self._accumulator = np.array([], dtype=np.float32)
        self._output_buffer.clear()
        self._chunk_count = 0

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                device=self.device,
                callback=self._audio_callback,
                blocksize=int(self.sample_rate * 0.1),  # 100ms blocks
            )
            self._stream.start()
            self._is_active = True
            self._start_time = time.time()
            logger.info(
                f"Microphone stream started (device={self.device or 'default'})"
            )
        except Exception as e:
            logger.error(f"Failed to start microphone stream: {e}")
            self._is_active = False
            raise

    def stop(self):
        """Stop capturing audio and close the stream."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                logger.warning(f"Error closing stream: {e}")
            finally:
                self._stream = None
                self._is_active = False
                logger.info(
                    f"Microphone stream stopped. "
                    f"Total chunks: {self._chunk_count}, "
                    f"Elapsed: {self.elapsed_time:.1f}s"
                )

    def get_chunk(self, timeout: float = 10.0) -> Optional[np.ndarray]:
        """Get the next audio chunk from the buffer.

        Blocks until a chunk is available or timeout expires.

        Args:
            timeout: Maximum seconds to wait for a chunk.

        Returns:
            numpy array of shape (chunk_samples,) with float32 audio data,
            or None if timeout expired without a chunk being available.
        """
        start = time.time()
        while time.time() - start < timeout:
            try:
                return self._output_buffer.popleft()
            except IndexError:
                time.sleep(0.05)  # 50ms poll interval
        logger.warning(f"get_chunk timed out after {timeout}s")
        return None

    def get_all_chunks(self) -> list:
        """Get all currently buffered chunks (non-blocking).

        Returns:
            List of numpy arrays, one per chunk. May be empty.
        """
        chunks = []
        while self._output_buffer:
            try:
                chunks.append(self._output_buffer.popleft())
            except IndexError:
                break
        return chunks

    def __enter__(self):
        """Context manager entry — starts the stream."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit — stops the stream."""
        self.stop()
        return False

    @staticmethod
    def list_devices():
        """List available audio input devices.

        Returns:
            List of dicts with device info (index, name, channels, sample_rate).
        """
        devices = sd.query_devices()
        input_devices = []
        for i, dev in enumerate(devices):
            if dev["max_input_channels"] > 0:
                input_devices.append(
                    {
                        "index": i,
                        "name": dev["name"],
                        "max_input_channels": dev["max_input_channels"],
                        "default_samplerate": dev["default_samplerate"],
                    }
                )
        return input_devices


def create_stream_from_env() -> MicrophoneStream:
    """Create a MicrophoneStream with settings from environment variables.

    Reads from .env file (if present) using python-dotenv:
        AUDIO_SAMPLE_RATE, AUDIO_CHUNK_DURATION_S,
        AUDIO_OVERLAP_DURATION_S, AUDIO_CHANNELS

    Returns:
        Configured MicrophoneStream instance.
    """
    import os

    from dotenv import load_dotenv

    load_dotenv()

    return MicrophoneStream(
        sample_rate=int(os.getenv("AUDIO_SAMPLE_RATE", "16000")),
        chunk_duration_s=float(os.getenv("AUDIO_CHUNK_DURATION_S", "7")),
        overlap_duration_s=float(os.getenv("AUDIO_OVERLAP_DURATION_S", "2")),
        channels=int(os.getenv("AUDIO_CHANNELS", "1")),
    )


if __name__ == "__main__":
    """Quick demo: list devices and capture 3 chunks."""
    logging.basicConfig(level=logging.INFO)

    print("=== Available Audio Input Devices ===")
    for dev in MicrophoneStream.list_devices():
        print(f"  [{dev['index']}] {dev['name']} "
              f"(channels={dev['max_input_channels']}, "
              f"rate={dev['default_samplerate']})")

    print("\n=== Recording 3 chunks (7s each, 2s overlap) ===")
    print("Speak into your microphone...\n")

    stream = MicrophoneStream()
    stream.start()

    for i in range(3):
        chunk = stream.get_chunk(timeout=15)
        if chunk is not None:
            duration = len(chunk) / stream.sample_rate
            rms = np.sqrt(np.mean(chunk**2))
            print(f"  Chunk {i+1}: {len(chunk)} samples, "
                  f"{duration:.2f}s, RMS={rms:.6f}")
        else:
            print(f"  Chunk {i+1}: TIMEOUT")

    stream.stop()
    print("\nDone.")
