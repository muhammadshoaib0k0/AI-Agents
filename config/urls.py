from django.urls import path

from ingestion.api import api

urlpatterns = [
    path("api/", api.urls),
]
