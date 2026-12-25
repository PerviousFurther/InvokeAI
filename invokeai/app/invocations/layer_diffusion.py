from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation
from invokeai.app.invocations.fields import ImageField, InputField, LatentsField, WithBoard, WithMetadata
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.layer_diffusion.decoder import TransparentVAEDecoder, decode_rgba, load_decoder


@invocation("layer_diffusion_l2i", title="Layer Diffusion SDXL Transparent Decode", category="latents", version="1.0.0")
class LayerDiffusionInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Combine the VAE preview and its original SDXL LayerDiffuse latents into an RGBA image."""

    image: ImageField = InputField()
    latents: LatentsField = InputField()

    def invoke(self, context: InvocationContext) -> ImageOutput:
        def progress(fraction: float) -> None:
            if context.util.is_canceled():
                raise CanceledException
            context.util.signal_progress("Decoding transparency", fraction)

        image = context.images.get_pil(self.image.image_name, mode="RGB")
        # The transparent decoder takes raw SDXL VAE samples. The denoiser emits scaled latents.
        latents = context.tensors.load(self.latents.latents_name)[:1] / 0.13025
        source = "https://huggingface.co/LayerDiffusion/layerdiffusion-v1/resolve/e337e9d7a0f2a6fee6c3580374327380f88d065b/vae_transparent_decoder.safetensors"
        info = context.models.load_remote_model(source, load_decoder)
        # One 512px tile at a time, with headroom for the high resolution residual stack and attention workspace.
        with info.model_on_device(working_mem_bytes=1024**3) as (_, decoder):
            assert isinstance(decoder, TransparentVAEDecoder)
            rgba = decode_rgba(decoder, info.compute_device, image, latents, progress)
        return ImageOutput.build(context.images.save(rgba))
