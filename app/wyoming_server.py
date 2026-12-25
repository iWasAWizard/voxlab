"""Native Wyoming TTS server so Home Assistant can use library voices and casts directly."""

from __future__ import annotations

import asyncio
import logging
from functools import partial

import numpy as np

from . import __version__
from .audio import SAMPLE_RATE, pcm16
from .studio import RenderOptions, Studio, StudioError
from .text import SentenceBuffer, new_state

log = logging.getLogger("voxlab.wyoming")

LANGS = ["en", "zh", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"]
CHUNK_SAMPLES = 2048


def _info(studio: Studio):
    from wyoming.info import Attribution, Info, TtsProgram, TtsVoice
    attribution = Attribution(name="Qwen3-TTS via voxlab", url="https://github.com/QwenLM/Qwen3-TTS")
    voices = []
    for v in studio.lib.list_voices():
        voices.append(TtsVoice(name=v["name"], attribution=attribution, installed=True,
                               description=f"{v['kind']} voice", version=None, languages=LANGS))
    for c in studio.lib.list_casts():
        voices.append(TtsVoice(name=c["name"], attribution=attribution, installed=True,
                               description="voxlab cast", version=None, languages=LANGS))
    program = TtsProgram(name="voxlab", attribution=attribution, installed=True,
                         description="Local Qwen3-TTS voices with emotion control", version=__version__,
                         voices=voices, supports_synthesize_streaming=True)
    return Info(tts=[program])


class VoxlabHandler:
    """Factory wrapper so wyoming imports stay lazy."""

    @staticmethod
    def build(studio: Studio):
        from wyoming.audio import AudioChunk, AudioStart, AudioStop
        from wyoming.error import Error
        from wyoming.event import Event
        from wyoming.info import Describe
        from wyoming.server import AsyncEventHandler
        from wyoming.tts import (Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop,
                                 SynthesizeStopped)

        class Handler(AsyncEventHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.streaming = False
                self.voice = ""
                self.buffer = SentenceBuffer()
                self.state = new_state()

            def _opts(self) -> RenderOptions:
                return RenderOptions(voice=self.voice,
                                     llm_tagging=True if studio.settings.wyoming.llm_tagging else None)

            async def _speak(self, text: str) -> None:
                text = text.strip()
                await self.write_event(AudioStart(rate=SAMPLE_RATE, width=2, channels=1).event())
                if text:
                    planned, _ = await studio.plan(text, self._opts(), state=self.state)
                    async for wav in studio.render_stream(planned, self._opts()):
                        await self._send_audio(wav)
                await self.write_event(AudioStop().event())

            async def _send_audio(self, wav: np.ndarray) -> None:
                for i in range(0, wav.size, CHUNK_SAMPLES):
                    await self.write_event(AudioChunk(rate=SAMPLE_RATE, width=2, channels=1,
                                                      audio=pcm16(wav[i:i + CHUNK_SAMPLES])).event())

            async def handle_event(self, event: Event) -> bool:
                try:
                    if Describe.is_type(event.type):
                        await self.write_event(_info(studio).event())
                        return True
                    if SynthesizeStart.is_type(event.type):
                        start = SynthesizeStart.from_event(event)
                        self.streaming = True
                        self.voice = (start.voice.name if start.voice and start.voice.name else "") or ""
                        self.buffer = SentenceBuffer()
                        self.state = new_state()
                        return True
                    if SynthesizeChunk.is_type(event.type) and self.streaming:
                        for sentence in self.buffer.feed(SynthesizeChunk.from_event(event).text):
                            await self._speak(sentence)
                        return True
                    if SynthesizeStop.is_type(event.type) and self.streaming:
                        rest = self.buffer.flush()
                        if rest:
                            await self._speak(rest)
                        await self.write_event(SynthesizeStopped().event())
                        self.streaming = False
                        return True
                    if Synthesize.is_type(event.type):
                        if self.streaming:
                            return True
                        syn = Synthesize.from_event(event)
                        self.voice = (syn.voice.name if syn.voice and syn.voice.name else "") or ""
                        self.state = new_state()
                        await self._speak(syn.text)
                        return True
                except StudioError as e:
                    await self.write_event(Error(text=str(e), code="voxlab-error").event())
                except Exception as e:
                    log.exception("wyoming handler error")
                    await self.write_event(Error(text=str(e), code="voxlab-internal").event())
                return True

        return Handler


async def serve(studio: Studio) -> None:
    from wyoming.server import AsyncServer
    cfg = studio.settings.wyoming
    server = AsyncServer.from_uri(f"tcp://{cfg.host}:{cfg.port}")
    if cfg.zeroconf:
        try:
            from wyoming.zeroconf import HomeAssistantZeroconf
            await HomeAssistantZeroconf(port=cfg.port, name=cfg.zeroconf_name).register_server()
            log.info("zeroconf registered as %s", cfg.zeroconf_name)
        except Exception:
            log.exception("zeroconf registration failed; add the integration manually in HA")
    log.info("wyoming TTS listening on %s:%s", cfg.host, cfg.port)
    handler_cls = VoxlabHandler.build(studio)
    await server.run(partial(handler_cls))


def start_background(studio: Studio) -> asyncio.Task:
    return asyncio.create_task(serve(studio))

