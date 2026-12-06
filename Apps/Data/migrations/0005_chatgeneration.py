# Copyright NEXTGGTECH. Elastic License 2.0.

from django.db import migrations, models
import django.db.models.deletion


# Add durable generation outcomes to the existing message history.
class Migration(migrations.Migration):
    dependencies = [
        ("Data", "0004_chatbranch"),
    ]

    operations = [
        migrations.CreateModel(
            name="ChatGeneration",
            fields=[
                ("id", models.UUIDField(editable=False, primary_key=True, serialize=False)),
                (
                    "status",
                    models.CharField(
                        choices=[
                            ("queued", "Queued"),
                            ("running", "Running"),
                            ("completed", "Completed"),
                            ("failed", "Failed"),
                            ("cancelled", "Cancelled"),
                            ("interrupted", "Interrupted"),
                        ],
                        default="queued",
                        max_length=16,
                    ),
                ),
                ("error", models.TextField(blank=True, default="")),
                ("research_session_id", models.CharField(blank=True, default="", max_length=96)),
                (
                    "assistant_message",
                    models.OneToOneField(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="generation",
                        to="Data.message",
                    ),
                ),
                (
                    "user_message",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="reply_generations",
                        to="Data.message",
                    ),
                ),
            ],
        ),
    ]
