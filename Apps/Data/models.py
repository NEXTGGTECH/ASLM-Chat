# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import uuid

from django.db import models


# Define available chat message roles.
class MessageRole(models.TextChoices):
    USER = "user", "User"
    ASSISTANT = "assistant", "Assistant"
    SYSTEM = "system", "System"


# Store chat thread metadata.
class Chat(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    title = models.CharField(max_length=255, default="New Chat")
    # Slug of the tool currently selected for this chat; empty when none is active.
    active_tool_slug = models.CharField(max_length=120, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    # Configure default chat ordering.
    class Meta:
        ordering = ["-updated_at"]

    # Return the chat title, used as the display name in Django admin and logs.
    def __str__(self) -> str:
        return self.title


# Store the composer defaults shared by sessions of one module installation.
class ChatComposerPreferences(models.Model):
    last_used_tool_server_ids = models.JSONField(default=list, blank=True)


# Store persisted chat messages.
class Message(models.Model):
    chat = models.ForeignKey(Chat, on_delete=models.CASCADE, related_name="messages")
    role = models.CharField(max_length=50, choices=MessageRole.choices)
    content = models.TextField()
    # Ordered list of LLM transcript entries (tool calls, uploaded file context and similar) replayed
    # into later prompts.
    llm_transcript = models.JSONField(default=list, blank=True)
    engine_id = models.CharField(max_length=32, blank=True, default="")
    model_name = models.CharField(max_length=255, blank=True, default="")
    generation_metrics = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    # Configure chronological message ordering.
    class Meta:
        ordering = ["created_at"]

    # Return a compact preview of the stored message: its role and the first 50 characters of content.
    def __str__(self) -> str:
        return f"{self.role}: {self.content[:50]}"


# Store the outcome of an accepted turn independently of its assistant transcript.
class ChatGeneration(models.Model):
    # Distinguish unfinished work from outcomes that can be shown after a reload.
    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"
        CANCELLED = "cancelled", "Cancelled"
        INTERRUPTED = "interrupted", "Interrupted"

    id = models.UUIDField(primary_key=True, editable=False)
    assistant_message = models.OneToOneField(Message, on_delete=models.CASCADE, related_name="generation")
    user_message = models.ForeignKey(Message, on_delete=models.CASCADE, related_name="reply_generations")
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.QUEUED)
    error = models.TextField(blank=True, default="")
    research_session_id = models.CharField(max_length=96, blank=True, default="")


# Link one copied conversation branch to the exact messages where it diverged.
class ChatBranch(models.Model):
    # The original chat and the message where it diverged, and the copied chat with the copy of that message.
    # The message links are cleared (not cascaded) when a message is deleted.
    source_chat = models.ForeignKey(Chat, on_delete=models.CASCADE, related_name="outgoing_branches")
    source_message = models.ForeignKey(
        Message,
        on_delete=models.SET_NULL,
        related_name="outgoing_branches",
        null=True,
        blank=True,
    )
    child_chat = models.OneToOneField(Chat, on_delete=models.CASCADE, related_name="incoming_branch")
    child_message = models.ForeignKey(
        Message,
        on_delete=models.SET_NULL,
        related_name="incoming_branch_markers",
        null=True,
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    # Configure chronological branch ordering.
    class Meta:
        ordering = ["created_at", "id"]

    # Return a readable source-to-child branch label.
    def __str__(self) -> str:
        return f"{self.source_chat} -> {self.child_chat}"


# Define supported attachment kinds.
class MessageAttachmentKind(models.TextChoices):
    IMAGE = "image", "Image"
    FILE = "file", "File"
    URL = "url", "URL"


# Store normalized message attachments.
class MessageAttachment(models.Model):
    message = models.ForeignKey(Message, on_delete=models.CASCADE, related_name="attachments")
    kind = models.CharField(
        max_length=16,
        choices=MessageAttachmentKind.choices,
        default=MessageAttachmentKind.FILE,
    )
    name = models.CharField(max_length=255, blank=True, default="")
    mime_type = models.CharField(max_length=100, default="application/octet-stream")
    # Base64-encoded file content (see data_url).
    data = models.TextField()
    size_bytes = models.PositiveIntegerField(default=0)
    # Text extracted from the file or page for prompts; the flag marks that extraction already ran,
    # even if the text is empty.
    extracted_text = models.TextField(blank=True, default="")
    extracted_text_ready = models.BooleanField(default=False)
    # Position of the attachment within its message.
    order = models.PositiveSmallIntegerField(default=0)

    # Configure stable attachment ordering.
    class Meta:
        ordering = ["order", "id"]

    # Return the stored attachment as a browser-ready base64 data URL.
    def data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.data}"

    # Return whether the attachment should be treated as an image, by kind or by an image MIME type.
    @property
    def is_image(self) -> bool:
        return self.kind == MessageAttachmentKind.IMAGE or self.mime_type.startswith("image/")

    # Return a readable label: the attachment name (or its kind and order) with the owning message id.
    def __str__(self) -> str:
        label = self.name or f"{self.kind} #{self.order}"
        return f"{label} for message {self.message_id}"


# Store legacy image-only attachments.
class MessageImage(models.Model):
    message = models.ForeignKey(Message, on_delete=models.CASCADE, related_name="images")
    mime_type = models.CharField(max_length=50, default="image/jpeg")
    # Base64-encoded image content (see data_url).
    data = models.TextField()
    order = models.PositiveSmallIntegerField(default=0)

    # Configure stable legacy image ordering.
    class Meta:
        ordering = ["order"]

    # Return the stored image as a browser-ready base64 data URL.
    def data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.data}"

    # Return a readable image label with its order and the owning message id.
    def __str__(self) -> str:
        return f"Image #{self.order} for message {self.message_id}"


# Store Ollama model presets.
class OllamaPreset(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    model_name = models.CharField(max_length=255, db_index=True)
    name = models.CharField(max_length=120)
    config = models.JSONField(default=dict)
    is_default = models.BooleanField(default=False)
    is_active = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    # Configure ordering and uniqueness for Ollama presets.
    class Meta:
        ordering = ["model_name", "-is_active", "-is_default", "name"]
        constraints = [
            models.UniqueConstraint(
                fields=["model_name", "name"],
                name="unique_ollama_preset_name_per_model",
            ),
        ]

    # Return a readable preset label made of the model name and the preset name.
    def __str__(self) -> str:
        return f"{self.model_name} :: {self.name}"


# Store LM Studio model presets.
class LmsPreset(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    model_name = models.CharField(max_length=255, db_index=True)
    name = models.CharField(max_length=120)
    config = models.JSONField(default=dict)
    is_default = models.BooleanField(default=False)
    is_active = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    # Configure ordering and uniqueness for LM Studio presets.
    class Meta:
        ordering = ["model_name", "-is_active", "-is_default", "name"]
        constraints = [
            models.UniqueConstraint(
                fields=["model_name", "name"],
                name="unique_lms_preset_name_per_model",
            ),
        ]

    # Return a readable preset label made of the model name and the preset name.
    def __str__(self) -> str:
        return f"{self.model_name} :: {self.name}"


# Store OpenAI-compatible model presets, scoped by endpoint to avoid collisions.
class OpenAiPreset(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    # The endpoint URL is part of the identity so the same model name served by
    # different providers keeps independent presets.
    endpoint_url = models.CharField(max_length=500, blank=True, default="", db_index=True)
    model_name = models.CharField(max_length=255, db_index=True)
    name = models.CharField(max_length=120)
    config = models.JSONField(default=dict)
    is_default = models.BooleanField(default=False)
    is_active = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    # Configure ordering and uniqueness for OpenAI presets.
    class Meta:
        ordering = ["endpoint_url", "model_name", "-is_active", "-is_default", "name"]
        constraints = [
            models.UniqueConstraint(
                fields=["endpoint_url", "model_name", "name"],
                name="unique_openai_preset_name_per_endpoint_model",
            ),
        ]

    # Return a readable preset label made of the endpoint, the model name and the preset name.
    def __str__(self) -> str:
        return f"{self.endpoint_url} :: {self.model_name} :: {self.name}"


# Store Google GenAI (Gemini) model presets.
class GoogleGenAiPreset(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    model_name = models.CharField(max_length=255, db_index=True)
    name = models.CharField(max_length=120)
    config = models.JSONField(default=dict)
    is_default = models.BooleanField(default=False)
    is_active = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    # Configure ordering and uniqueness for Google GenAI presets.
    class Meta:
        ordering = ["model_name", "-is_active", "-is_default", "name"]
        constraints = [
            models.UniqueConstraint(
                fields=["model_name", "name"],
                name="unique_google_genai_preset_name_per_model",
            ),
        ]

    # Return a readable preset label made of the model name and the preset name.
    def __str__(self) -> str:
        return f"{self.model_name} :: {self.name}"


# Store user-supplied model metadata for one engine, endpoint and model, used where the engine itself
# publishes no value. The endpoint is part of the identity so one model name served by different
# providers keeps independent metadata; locally managed engines store an empty endpoint.
class ModelMetadata(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    engine = models.CharField(max_length=40, db_index=True)
    endpoint_url = models.CharField(max_length=500, blank=True, default="")
    model_name = models.CharField(max_length=255, db_index=True)
    config = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    # Configure ordering and uniqueness for model metadata records.
    class Meta:
        ordering = ["engine", "endpoint_url", "model_name"]
        constraints = [
            models.UniqueConstraint(
                fields=["engine", "endpoint_url", "model_name"],
                name="unique_model_metadata_per_engine_endpoint_model",
            ),
        ]

    # Return a readable label made of the engine, the endpoint and the model name.
    def __str__(self) -> str:
        return f"{self.engine} :: {self.endpoint_url} :: {self.model_name}"
