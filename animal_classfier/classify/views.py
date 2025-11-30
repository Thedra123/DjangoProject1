import os
from django.conf import settings
from django.shortcuts import render
from .forms import ImageUploadForm
from .ml.model_loader import ImageNetAnimalClassifier

classifier = ImageNetAnimalClassifier()


def upload_view(request):
    form = ImageUploadForm()
    resnet_results = None
    clip_results = None
    image_url = None

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)

        if form.is_valid():
            image = form.cleaned_data["image"]

            # media/ folder-ə şəkili yaz
            save_path = os.path.join(settings.MEDIA_ROOT, image.name)
            os.makedirs(settings.MEDIA_ROOT, exist_ok=True)

            with open(save_path, "wb+") as f:
                for chunk in image.chunks():
                    f.write(chunk)

            image_url = settings.MEDIA_URL + image.name

            # ==========================
            #   HƏR İKİ MODELİN NƏTİCƏSİ
            # ==========================
            resnet_results = classifier.predict(save_path, topk=5)
            clip_results = classifier.predict_clip(save_path, topk=5)

    context = {
        "form": form,
        "image_url": image_url,
        "resnet_results": resnet_results,
        "clip_results": clip_results,
    }

    return render(request, "classify/upload.html", context)
