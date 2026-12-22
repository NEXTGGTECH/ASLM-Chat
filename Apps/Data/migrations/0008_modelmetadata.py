# Copyright NEXTGGTECH. Elastic License 2.0.

import uuid
from django.db import migrations, models


# Store user-supplied model metadata scoped by engine, endpoint and model.
class Migration(migrations.Migration):
    dependencies = [
        ("Data", "0007_chatcomposerpreferences"),
    ]

    operations = [
        migrations.CreateModel(
            name="ModelMetadata",
            fields=[
                ("id", models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ("engine", models.CharField(db_index=True, max_length=40)),
                ("endpoint_url", models.CharField(blank=True, default="", max_length=500)),
                ("model_name", models.CharField(db_index=True, max_length=255)),
                ("config", models.JSONField(default=dict)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={
                "ordering": ["engine", "endpoint_url", "model_name"],
                "constraints": [
                    models.UniqueConstraint(
                        fields=("engine", "endpoint_url", "model_name"),
                        name="unique_model_metadata_per_engine_endpoint_model",
                    ),
                ],
            },
        ),
    ]
