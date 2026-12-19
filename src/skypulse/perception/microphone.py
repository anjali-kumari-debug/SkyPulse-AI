"""The default microphone, through PortAudio. Audio stays in memory."""

import asyncio
import ctypes
import logging
import sys
import threading
from collections.abc import AsyncIterator
from time import perf_counter_ns
from typing import Any, override

from skypulse.errors import ProviderError
from skypulse.models import AudioChunk
from skypulse.perception.audio import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    AudioBuffer,
    AudioSource,
    AudioState,
)

logger = logging.getLogger(__name__)

STALL_S = 1.0  # No audio for this long means the device is gone.
NO_SIGNAL_S = 2.0
RECONNECT_DELAYS_S = (0.5, 1.0, 2.0, 4.0)

DENIED = (
    "Microphone access is not allowed. Enable it in System Settings > Privacy & Security > "
    "Microphone, then restart the app that runs SkyPulse"
)


def microphone_denied() -> bool:
    """True only if macOS has refused access. If undecided, opening the device will ask."""
    if sys.platform != "darwin":
        return False
    ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.dylib")
    pointer = ctypes.c_void_p
    for function in (objc.objc_getClass, objc.sel_registerName):
        function.restype, function.argtypes = pointer, [ctypes.c_char_p]
    to_string = ctypes.CFUNCTYPE(pointer, pointer, pointer, ctypes.c_char_p)(("objc_msgSend", objc))
    to_status = ctypes.CFUNCTYPE(ctypes.c_long, pointer, pointer, pointer)(("objc_msgSend", objc))
    audio = to_string(
        objc.objc_getClass(b"NSString"), objc.sel_registerName(b"stringWithUTF8String:"), b"soun"
    )
    status = to_status(
        objc.objc_getClass(b"AVCaptureDevice"),
        objc.sel_registerName(b"authorizationStatusForMediaType:"),
        audio,
    )
    return status in (1, 2)  # Restricted or denied


class Microphone(AudioSource):
    name = "microphone"

    def __init__(self) -> None:
        self._buffer = AudioBuffer()
        self._stream: Any = None
        self._closed = False
        self._device = threading.Lock()  # So closing always wins over a late open.
        self._stalls = 0
        self._quiet_s = 0.0

    @property
    def overflows(self) -> int:
        return self._buffer.overflows

    @override
    async def start(self) -> None:
        if microphone_denied():
            raise ProviderError(DENIED)
        self.state = AudioState.STARTING
        try:
            await asyncio.to_thread(self._open, False)
        except Exception as error:
            self.state = AudioState.OFF
            raise ProviderError(f"Could not open the microphone: {error}") from None
        self.state = AudioState.ACTIVE

    @override
    async def chunks(self) -> AsyncIterator[AudioChunk]:
        while True:
            try:
                async with asyncio.timeout(STALL_S):
                    chunk = await self._buffer.get()
            except TimeoutError:
                if self._closed:
                    return
                await self._reconnect()
                continue
            if chunk is None:
                return
            self._stalls = 0
            self._quiet_s = 0.0 if any(chunk.samples) else self._quiet_s + chunk.duration_s
            no_signal = self._quiet_s >= NO_SIGNAL_S
            self.state = AudioState.NO_SIGNAL if no_signal else AudioState.ACTIVE
            yield chunk

    @override
    async def close(self) -> None:
        self._closed = True
        self._buffer.close()
        self.state = AudioState.OFF
        await asyncio.to_thread(self._release)

    async def _reconnect(self) -> None:
        logger.warning("microphone stopped sending audio; reconnecting")
        self.state = AudioState.RECONNECTING
        self._buffer.mark_gap()
        self._stalls += 1
        if self._stalls > len(RECONNECT_DELAYS_S):
            raise ProviderError("The microphone opens but sends no audio")
        for delay in RECONNECT_DELAYS_S:
            await asyncio.to_thread(self._release)
            if microphone_denied():
                raise ProviderError(DENIED)
            try:
                await asyncio.to_thread(self._open, True)
            except Exception:
                logger.info("microphone is still unavailable")
                await asyncio.sleep(delay)
            else:
                return
        raise ProviderError("The microphone was disconnected and could not be reopened")

    def _open(self, refresh: bool) -> None:
        with self._device:
            if not self._closed:
                self._open_stream(refresh)

    def _open_stream(self, refresh: bool) -> None:
        import sounddevice

        if refresh:
            # PortAudio lists devices only once, so restart it to see a changed default.
            sounddevice._terminate()
            sounddevice._initialize()
        stream = sounddevice.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=CHUNK_SAMPLES,
            channels=1,
            dtype="int16",
            latency="low",
            callback=self._on_audio,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self._stream = stream

    def _on_audio(self, data: Any, _frames: int, _time: Any, status: Any) -> None:
        """Runs on the driver's thread, so it only copies and queues."""
        if status and status.input_overflow:
            self._buffer.mark_gap()
        self._buffer.put(AudioChunk(samples=bytes(data), captured_at_ns=perf_counter_ns()))

    def _release(self) -> None:
        with self._device:
            stream, self._stream = self._stream, None
            if stream is None:
                return
            try:
                try:
                    stream.abort()
                finally:
                    stream.close()
            except Exception:
                logger.info("microphone was already gone")
