# Copyright NEXTGGTECH. Elastic License 2.0.

from django.db import migrations, models


# Store the tool selection from the last accepted chat submission.
class Migration(migrations.Migration):
    dependencies = [
        ("Data", "0006_message_generation_metadata"),
    ]

    operations = [
        migrations.CreateModel(
            name="ChatComposerPreferences",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("last_used_tool_server_ids", models.JSONField(blank=True, default=list)),
            ],
        ),
    ]
