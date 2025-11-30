import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import clip


class ImageNetAnimalClassifier:
    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # ---------------------------
        # 1) RESNET18 – köhnə modelin olduğu kimi QALSIN
        # ---------------------------
        weights = models.ResNet18_Weights.DEFAULT
        self.model = models.resnet18(weights=weights)
        self.model.eval()
        self.model.to(self.device)

        self.idx_to_label = weights.meta["categories"]
        self.transform_resnet = weights.transforms()

        # ---------------------------
        # 2) CLIP modelini əlavə edirik
        # ---------------------------
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
        self.clip_model.eval()

        # CLIP üçün bütün ImageNet label-larını text olaraq hazırlayırıq
        self.clip_text_tokens = clip.tokenize(self.idx_to_label).to(self.device)

    # ============================================================
    #           RESNET PREDICT (köhnə model – olduğu kimi)
    # ============================================================
    def predict(self, image_path, topk=5):
        img = Image.open(image_path).convert('RGB')
        img_t = self.transform_resnet(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(img_t)
            probs = F.softmax(outputs, dim=1)[0]

            top_probs, top_idxs = torch.topk(probs, topk)
            top_probs = top_probs.cpu().numpy()
            top_idxs = top_idxs.cpu().numpy()

            results = []
            for p, idx in zip(top_probs, top_idxs):
                label = self.idx_to_label[idx]
                results.append((label, float(p*100)))

            return results

    # ============================================================
    #                       CLIP PREDICT
    # ============================================================
    def predict_clip(self, image_path, topk=5):
        img = Image.open(image_path).convert("RGB")
        img_input = self.clip_preprocess(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            # Image features
            image_features = self.clip_model.encode_image(img_input)

            # Text (label) features
            text_features = self.clip_model.encode_text(self.clip_text_tokens)

            # Normalize
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)

            # Similarity
            similarity = (image_features @ text_features.T).squeeze(0)

            top_probs, top_idxs = similarity.topk(topk)

            results = []
            for p, idx in zip(top_probs, top_idxs):
                label = self.idx_to_label[idx]
                prob = float(p.item())
                results.append((label, float(prob*100)))

            return results
