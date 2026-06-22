from django.contrib import admin
from .models import ChatRecord


@admin.register(ChatRecord)
class ChatRecordAdmin(admin.ModelAdmin):
    list_display = [
        "id",
        "question",
        "route",
        "vector_result_count",
        "graph_result_count",
        "reference_count",
        "fallback_risk_level",
        "duration_ms",
        "created_at",
    ]

    list_filter = [
        "route",
        "fallback_risk_level",
        "created_at",
    ]

    search_fields = [
        "question",
        "answer",
        "fallback_reason",
        "error",
    ]

    readonly_fields = [
        "created_at",
    ]