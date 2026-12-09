from __future__ import annotations

from typing import Any, Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, gguf
from .qwen import Qwen3Model
from .ultravox import WhisperEncoderModel


MOSS_TD_CHAT_TEMPLATE = (
    "{%- if messages[0].role == 'system' -%}"
    "{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' -}}"
    "{%- else -%}"
    "{{- '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' -}}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if not (loop.first and message.role == 'system') -%}"
    "{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\n' -}}"
    "{%- endif -%}"
)


@ModelBase.register("MossTranscribeDiarizeForConditionalGeneration")
@ModelBase.example("OpenMOSS-Team/MOSS-Transcribe-Diarize")
class MossTranscribeDiarizeTextModel(Qwen3Model):
    model_arch = gguf.MODEL_ARCH.QWEN3

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith(("model.whisper_encoder.", "model.vq_adaptor.")):
            return None
        if name.startswith("model.language_model."):
            name = name.replace("model.language_model.", "model.", 1)
        return super().filter_tensors((name, gen))

    def set_vocab(self):
        super().set_vocab()
        self.gguf_writer.add_chat_template(MOSS_TD_CHAT_TEMPLATE)
        self.gguf_writer.add_eos_token_id(151645)
        self.gguf_writer.add_pad_token_id(151643)


@ModelBase.register("MossTranscribeDiarizeForConditionalGeneration")
@ModelBase.example("OpenMOSS-Team/MOSS-Transcribe-Diarize")
class MossTranscribeDiarizeAudioEncoderModel(WhisperEncoderModel):
    has_vision_encoder = False
    has_audio_encoder = True

    def get_audio_config(self) -> dict[str, Any] | None:
        return self.global_config.get("audio_config")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.MOSS_TD)
        self.gguf_writer.add_audio_stack_factor(int(self.global_config.get("audio_merge_size", 4)))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith(("model.language_model.", "lm_head.")):
            return None
        if name.startswith("model.whisper_encoder."):
            name = name.replace("model.whisper_encoder.", "audio_tower.", 1)
        return super().filter_tensors((name, gen))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        suffix = "." + name.rsplit(".", 1)[-1]
        if name.startswith("model.vq_adaptor.layers.0."):
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.A_MMPROJ, 1, suffix=suffix), data_torch)
            return
        if name.startswith("model.vq_adaptor.layers.2."):
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.A_MMPROJ, 2, suffix=suffix), data_torch)
            return
        if name.startswith("model.vq_adaptor.layers.3."):
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.A_MM_NORM_POST, suffix=suffix), data_torch)
            return
        yield from super().modify_tensors(data_torch, name, bid)
