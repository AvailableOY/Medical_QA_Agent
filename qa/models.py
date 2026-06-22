from django.db import models


class ChatRecord(models.Model):
    user_id = models.CharField(max_length=100, blank=True, db_index=True)
    session_id = models.CharField(max_length=100, blank=True, db_index=True)
    request_id = models.CharField(max_length=100, blank=True, db_index=True)

    question = models.TextField()
    answer = models.TextField(blank=True)

    route = models.CharField(max_length=50, blank=True)
    vector_query = models.CharField(max_length=255, blank=True)
    graph_query = models.CharField(max_length=255, blank=True)

    vector_result_count = models.IntegerField(default=0)
    graph_result_count = models.IntegerField(default=0)
    reference_count = models.IntegerField(default=0)

    fallback_risk_level = models.CharField(max_length=50, blank=True)
    fallback_reason = models.TextField(blank=True)

    duration_ms = models.IntegerField(default=0)
    error = models.TextField(blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.route}: {self.question[:50]}"
