# Copyright NEXTGGTECH. Elastic License 2.0.

from django.db import migrations, models


# Store the model identity and metrics with each assistant response.
class Migration(migrations.Migration):
    dependencies = [
        ("Data", "0005_chatgeneration"),
    ]

    operations = [
        migrations.AddField(
            model_name="message",
            name="engine_id",
            field=models.CharField(max_length=32, blank=True, default=""),
        ),
        migrations.AddField(
            model_name="message",
            name="model_name",
            field=models.CharField(max_length=255, blank=True, default=""),
        ),
        migrations.AddField(
            model_name="message",
            name="generation_metrics",
            field=models.JSONField(default=dict, blank=True),
        ),
    ]
