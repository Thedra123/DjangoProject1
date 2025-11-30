from django.contrib import admin
from django.urls import path,include
from .views import upload_view

urlpatterns=[
    path("",upload_view,name="upload")
]

