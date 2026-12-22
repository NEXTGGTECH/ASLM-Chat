# Copyright NEXTGGTECH. Elastic License 2.0.

from django.contrib import admin

from Apps.Data.models import (
    Chat,
    ChatBranch,
    ChatComposerPreferences,
    ChatGeneration,
    GoogleGenAiPreset,
    LmsPreset,
    Message,
    MessageAttachment,
    MessageImage,
    ModelMetadata,
    OllamaPreset,
    OpenAiPreset,
)


# Register chat records in the admin.
@admin.register(Chat)
class ChatAdmin(admin.ModelAdmin):
    list_display = ("title", "active_tool_slug", "created_at", "updated_at")
    search_fields = ("title", "active_tool_slug")


# Register chat composer preferences in the admin.
@admin.register(ChatComposerPreferences)
class ChatComposerPreferencesAdmin(admin.ModelAdmin):
    list_display = ("id", "last_used_tool_server_ids")


# Register chat messages in the admin.
@admin.register(Message)
class MessageAdmin(admin.ModelAdmin):
    list_display = ("chat", "role", "created_at")
    list_filter = ("role",)
    search_fields = ("content",)


# Register chat generation records in the admin.
@admin.register(ChatGeneration)
class ChatGenerationAdmin(admin.ModelAdmin):
    list_display = ("id", "assistant_message", "user_message", "status", "research_session_id")
    list_filter = ("status",)
    search_fields = ("research_session_id", "error")


# Register chat branch links (source chat/message to child chat/message) in the admin.
@admin.register(ChatBranch)
class ChatBranchAdmin(admin.ModelAdmin):
    list_display = ("source_chat", "source_message", "child_chat", "child_message", "created_at")
    search_fields = ("source_chat__title", "child_chat__title")


# Register normalized message attachments in the admin.
@admin.register(MessageAttachment)
class MessageAttachmentAdmin(admin.ModelAdmin):
    list_display = ("id", "message", "kind", "name", "mime_type", "size_bytes", "order")
    list_filter = ("kind", "mime_type")
    search_fields = ("name",)


# Register legacy stored images in the admin.
@admin.register(MessageImage)
class MessageImageAdmin(admin.ModelAdmin):
    list_display = ("message", "mime_type", "order")
    list_filter = ("mime_type",)


# Register Ollama presets in the admin.
@admin.register(OllamaPreset)
class OllamaPresetAdmin(admin.ModelAdmin):
    list_display = ("model_name", "name", "is_default", "is_active", "updated_at")
    list_filter = ("is_default", "is_active")
    search_fields = ("model_name", "name")


# Register LM Studio presets in the admin.
@admin.register(LmsPreset)
class LmsPresetAdmin(admin.ModelAdmin):
    list_display = ("model_name", "name", "is_default", "is_active", "updated_at")
    list_filter = ("is_default", "is_active")
    search_fields = ("model_name", "name")


# Register OpenAI-compatible presets in the admin.
@admin.register(OpenAiPreset)
class OpenAiPresetAdmin(admin.ModelAdmin):
    list_display = ("endpoint_url", "model_name", "name", "is_default", "is_active", "updated_at")
    list_filter = ("is_default", "is_active")
    search_fields = ("endpoint_url", "model_name", "name")


# Register Google GenAI presets in the admin.
@admin.register(GoogleGenAiPreset)
class GoogleGenAiPresetAdmin(admin.ModelAdmin):
    list_display = ("model_name", "name", "is_default", "is_active", "updated_at")
    list_filter = ("is_default", "is_active")
    search_fields = ("model_name", "name")


# Register user-supplied model metadata overrides in the admin.
@admin.register(ModelMetadata)
class ModelMetadataAdmin(admin.ModelAdmin):
    list_display = ("engine", "endpoint_url", "model_name", "updated_at")
    list_filter = ("engine",)
    search_fields = ("engine", "endpoint_url", "model_name")
