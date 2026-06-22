from django.urls import path
from . import views

urlpatterns = [
    path("health/", views.health, name="health"),
    path("llm/check/", views.llm_check, name="llm_check"),
    path("chat/", views.chat, name="chat"),
    path("chat-records/", views.chat_records, name="chat_records"),
    path("chat-records/stats/", views.chat_record_stats, name="chat_record_stats"),
    path("hot-questions/", views.hot_questions, name="hot_questions"),
]