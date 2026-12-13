from time import monotonic
from uuid import uuid4

from PIL import Image
from pydantic import field_validator

from invokeai.app.invocations.baseinvocation import BaseInvocation, BaseInvocationOutput, invocation, invocation_output
from invokeai.app.invocations.fields import Input, InputField, OutputField
from invokeai.app.services.lora_training import LoRATrainingOptions, require_training_admin, training_dataset
from invokeai.app.services.model_records.model_records_base import ModelRecordChanges
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.configs.main import Main_Diffusers_SDXL_Config
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK
from invokeai.backend.training import (
    LoRATrainingCallbacks,
    LoRATrainingCanceledError,
    LoRATrainingProgress,
    LoRATrainingRequest,
    create_trainer_registry,
)
from invokeai.backend.util.ram import require_ram_headroom


@invocation_output("lora_train_output")
class LoRATrainOutput(BaseInvocationOutput):
    output_path: str = OutputField(description="Export path relative to the training directory")
    model_key: str | None = OutputField(description="Installed LoRA model key")
    final_step: int = OutputField(description="Completed optimizer steps")


@invocation("lora_train", title="Train LoRA", category="training", version="1.0.0", use_cache=False)
class LoRATrainInvocation(BaseInvocation):
    """Train a LoRA on the execution device assigned to this queue item."""

    options: LoRATrainingOptions | None = InputField(input=Input.Direct)

    def get_event_invocation(self) -> BaseInvocation:
        # Keep dataset paths and captions out of every per-step socket payload.
        return self.model_copy(update={"options": None})

    @field_validator("use_cache")
    @classmethod
    def disable_cache(cls, value: bool) -> bool:
        # Even a client requesting a cache hit must run authorization and create a fresh export.
        return False

    def invoke(self, context: InvocationContext) -> LoRATrainOutput:
        services = context._services
        queue_item = context._data.queue_item
        options = self.options
        if options is None:
            raise ValueError("Training options are required")
        if context.util.is_canceled():
            raise CanceledException
        items = training_dataset(
            services, queue_item.user_id, options.dataset, options.caption_overrides, options.dataset_fingerprint
        )
        model = context.models.get_config(options.base_model_key)
        if not isinstance(model, Main_Diffusers_SDXL_Config):
            raise ValueError("LoRA training requires an installed SDXL Diffusers base model")
        trainer = create_trainer_registry(context.models.get_absolute_path(model)).get(model.base)
        root = services.configuration.lora_training_path
        request = LoRATrainingRequest(
            base_model_key=model.key,
            base_model_type=model.base,
            output_name=options.output_name,
            output_dir=root / uuid4().hex,
            dataset=options.dataset,
            hyperparameters=options.hyperparameters,
            auto_install=options.auto_install,
            queue_id=queue_item.queue_id,
        )

        next_role_check = monotonic() + 2.0

        def canceled() -> bool:
            nonlocal next_role_check
            if context.util.is_canceled():
                return True
            # The trainer polls between substeps. Bound database reads even on fast models.
            if monotonic() >= next_role_check:
                require_training_admin(services, queue_item.user_id)
                next_role_check = monotonic() + 2.0
            return False

        def report(progress: LoRATrainingProgress) -> None:
            if progress.sample_image_paths or progress.step == progress.total_steps:
                require_training_admin(services, queue_item.user_id)
            message = f"LoRA step {progress.step}/{progress.total_steps} loss {progress.loss:.7g}"
            ratio = progress.step / progress.total_steps
            if progress.sample_image_paths:
                with Image.open(progress.sample_image_paths[0]) as image:
                    size = image.size
                    image.thumbnail((512, 512))
                    context.util.signal_progress(message, ratio, image.convert("RGB"), size)
            else:
                context.util.signal_progress(message, ratio)

        with MODEL_LOAD_LOCK.read_lock():
            cache = services.model_manager.load.ram_cache
            cache.offload_unlocked_models_from_vram()
            # Training loads its own copy of the pipeline outside the inference cache.
            require_ram_headroom(cache.make_room(model.file_size), model.file_size, name=model.name)
        try:
            result = trainer.train(request, items, callbacks=LoRATrainingCallbacks(report, canceled))
        except LoRATrainingCanceledError as exc:
            raise CanceledException from exc
        if result.canceled or context.util.is_canceled():
            raise CanceledException
        require_training_admin(services, queue_item.user_id)
        assert result.output_path is not None
        key = None
        if request.auto_install:
            trigger = (request.dataset.trigger_word or "").strip()
            changes = ModelRecordChanges(trigger_phrases={trigger} if trigger else None)
            key = services.model_manager.install.register_path(result.output_path, config=changes)
        return LoRATrainOutput(
            output_path=result.output_path.relative_to(root).as_posix(), model_key=key, final_step=result.final_step
        )
