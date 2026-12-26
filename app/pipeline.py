"""Turn one new post (image, headline, body) into the features the trained heads expect.

Ported from notebooks/02_Preprocess.ipynb and 03_Model.ipynb. The settings below must stay equal to
the ones used in training; scripts/check_pipeline.py compares the output with the stored features.
"""
import ctypes
import gc
import html
import json
import re
import sys
import unicodedata
from threading import Lock

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import laplace

from evaluation import MODELS, sequence
from topic import political_terms

BERT, BERT_REVISION = 'indobenchmark/indobert-base-p1', 'c2cd0b51ddce6580eb35263b39b0a1e5fb0a39e2'
# use_safetensors=False below: these two repositories publish .bin weights, and without it transformers
# also downloads a converted copy, which doubles the disk use on a small host.
CLIP_IMAGE, CLIP_IMAGE_REVISION = 'openai/clip-vit-base-patch32', '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
CLIP_TEXT, CLIP_TEXT_REVISION = 'sentence-transformers/clip-ViT-B-32-multilingual-v1', '58edf8cada9e398793dca955574a48cbb7f18be2'
OCR_CONFIDENCE = 0.50
MIN_SHARPNESS = 30
MAX_PIXELS = 25_000_000


class NotPolitical(Exception):
    """The post is outside the topic the models were trained on. args[0] holds what was read so far."""


# ---------------- text cleaning (notebook 02, sections 2 and 3) ----------------
FORBIDDEN_RE = re.compile(r'(?<!\w)(?:' + '|'.join([
    r'turn\s*back\s*hoax(?:\s*\.\s*id)?', r'ma\s*fin\s*do',
    r'hasil\s+(?:periksa|pemeriksaan|cek)\s+fakta', r'(?:cek|periksa)\s+fakta',
    r'fact\s*check(?:ing|er|ers)?', r'(?:fabricated|misleading|manipulated|imposter|impostor|false)\s+content',
    r'false\s+(?:context|connection)', r'konten\s+(?:palsu|menyesatkan|dimanipulasi)',
    r'screen\s*sho{1,2}t\s*(?:by)?', r'anti\s*hoax', r'liputan\s*6\s*(?:\.\s*com)?',
    r'kompas\s*(?:\.\s*com)?\s*(?:cek\s*fakta)?', r'www\s*\.\s*turnbackhoax\s*\.\s*id',
]) + r')(?!\w)', re.I)
PREFIX = re.compile(r'^\s*(?:\[\s*(?:salah|benar|hoaks?|hoax|palsu|klarifikasi|misinformasi)\s*\]|'
                    r'(?:salah|benar|hoaks?|hoax|palsu)\s*[:\-])\s*', re.I)
SECTION = re.compile(r'\[\s*(?:penjelasan|kesimpulan|hasil\s+periksa\s+fakta)\s*\].*', re.I | re.S)


def normalize(value):
    return ' '.join(html.unescape(unicodedata.normalize('NFKC', value)).split())


def clean_text(value, title=False):
    value = re.sub(r'</?[A-Za-z][^>]*>', ' ', normalize(value))
    if title:
        value = PREFIX.sub('', value)
    value = FORBIDDEN_RE.sub(' ', SECTION.sub('', value))
    value = re.sub(r'https?://\S+|www\.\S+', ' ', value, flags=re.I)
    value = re.sub(r'(?<!\w)@[\w.]+', ' ', value)
    return normalize(value)


# ---------------- image preparation ----------------
def open_rgb(source):
    image = Image.open(source)
    if image.width * image.height > MAX_PIXELS:
        raise ValueError('too_large')
    image = ImageOps.exif_transpose(image)
    if 'A' in image.getbands() or 'transparency' in image.info:
        rgba = image.convert('RGBA')
        image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba)
    return image.convert('RGB')


def sharpness(image):
    scaled = image.copy()
    scaled.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return float(laplace(np.asarray(scaled.convert('L'), dtype=np.int16), mode='mirror').var(dtype=np.float64))


def letterbox(image):
    thumb = ImageOps.contain(image, (224, 224), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (224, 224), 'white')
    canvas.paste(thumb, ((224 - thumb.width) // 2, (224 - thumb.height) // 2))
    return canvas


def highlight(image, boxes):
    """Outline the words that OCR passed to the model."""
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    line = max(3, image.width // 220)
    for points, _, kept in boxes:
        if kept:
            corners = [tuple(p) for p in points]
            draw.line(corners + corners[:2], fill='#13b5c8', width=line, joint='curve')
    return marked


# ---------------- frozen encoders ----------------
def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)


def release_memory():
    """Release temporary CPU allocations between encoders on a memory-limited host."""
    gc.collect()
    if sys.platform == 'linux':
        trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
        if trim is not None:
            trim(0)


class Pipeline:
    """Small encoders stay in memory. The two language models (about 0.5 GB each) are loaded one at a
    time and released, so the app fits a small free host. keep_loaded=True trades memory for speed."""

    def __init__(self, keep_loaded=False):
        self.kept = {} if keep_loaded else None
        self._lock = Lock()
        import easyocr
        from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18
        self.reader = easyocr.Reader(['id', 'en'], gpu=False, verbose=False)
        self.cnn = {'resnet18': resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval(),
                    'efficientnet_b0': efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1).eval()}
        self.cnn['resnet18'].fc = torch.nn.Identity()
        self.cnn['efficientnet_b0'].classifier = torch.nn.Identity()
        self.vocab = {v: json.loads((MODELS / v / 'vocabulary.json').read_text(encoding='utf-8'))
                      for v in ('R2_title_body_OCR', 'R2_title_OCR')}
        self.stats = json.loads((MODELS / 'train_only_statistics.json').read_text())

    def load(self, name, build):
        if self.kept is None:
            return build()
        if name not in self.kept:
            self.kept[name] = build()
        return self.kept[name]

    def read_text(self, image):
        found = self.reader.readtext(np.asarray(image))
        return [(points, text, float(conf) >= OCR_CONFIDENCE) for points, text, conf in found]

    def encode_image(self, image):
        x = torch.from_numpy(np.array(letterbox(image))).permute(2, 0, 1).float() / 255
        mean, std = torch.tensor([.485, .456, .406]), torch.tensor([.229, .224, .225])
        x = ((x - mean[:, None, None]) / std[:, None, None]).unsqueeze(0)
        return {name: net(x).numpy() for name, net in self.cnn.items()}

    def clip_cosine(self, image, text):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection
        vision = self.load('vision', lambda: CLIPVisionModelWithProjection.from_pretrained(
            CLIP_IMAGE, revision=CLIP_IMAGE_REVISION,
            config=CLIPVisionConfig.from_pretrained(CLIP_IMAGE, revision=CLIP_IMAGE_REVISION),
            use_safetensors=False).eval())
        pixels = CLIPImageProcessor.from_pretrained(CLIP_IMAGE, revision=CLIP_IMAGE_REVISION)(images=image, return_tensors='pt')
        a = vision(**pixels).image_embeds[0]
        del vision
        release_memory()
        tokenizer = AutoTokenizer.from_pretrained(CLIP_TEXT, revision=CLIP_TEXT_REVISION)
        net = self.load('clip_text', lambda: AutoModel.from_pretrained(CLIP_TEXT, revision=CLIP_TEXT_REVISION).eval())
        batch = tokenizer([text], truncation=True, max_length=128, return_tensors='pt')
        pooled = mean_pool(net(**batch).last_hidden_state, batch['attention_mask'])
        dense = load_file(hf_hub_download(CLIP_TEXT, '2_Dense/model.safetensors', revision=CLIP_TEXT_REVISION))['linear.weight']
        b = (pooled @ dense.T)[0]
        del net
        release_memory()
        return float(torch.nn.functional.cosine_similarity(a, b, dim=0))

    def encode_text(self, texts, ocr):
        from transformers import AutoModel, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(BERT, revision=BERT_REVISION)
        net = self.load('bert', lambda: AutoModel.from_pretrained(
            BERT, revision=BERT_REVISION, use_safetensors=False).eval())
        rows = []
        for text in texts:
            batch = tokenizer([text], text_pair=[ocr], truncation='longest_first', max_length=256, return_tensors='pt')
            rows.append(mean_pool(net(**batch).last_hidden_state, batch['attention_mask']).numpy())
        del net
        release_memory()
        return rows

    @torch.inference_mode()
    def run(self, image, title, body='', step=lambda name, seen: None, politics_only=False):
        """step(name, seen) is called before each step with the values found so far."""
        # The cached pipeline is shared by Streamlit sessions; do not load heavy encoders concurrently.
        with self._lock:
            release_memory()
            try:
                return self._run(image, title, body, step, politics_only)
            finally:
                release_memory()

    def _run(self, image, title, body, step, politics_only):
        seen = dict(size=image.size)
        step('ocr', seen)
        sharp = sharpness(image)
        boxes = self.read_text(image) if sharp >= MIN_SHARPNESS else []
        release_memory()
        ocr = clean_text(' '.join(text for _, text, kept in boxes if kept))
        title = clean_text(title, title=True)
        base = normalize(title + '. ' + clean_text(body))
        seen.update(sharpness=sharp, boxes=boxes, ocr=ocr, words=len(sequence(base, ocr)))
        step('topic', seen)
        political, seen['terms'] = political_terms(title, clean_text(body), ocr)
        if politics_only and not political:
            raise NotPolitical(seen)
        step('clip', seen)
        cosine = seen['cosine'] = self.clip_cosine(image, clean_text(title + ' ' + ocr))
        step('bert', seen)
        full, short = self.encode_text([base, title], ocr)
        step('score', seen)
        cnn = self.encode_image(image)
        bank = {'resnet18_cropped': cnn['resnet18'], 'efficientnet_b0_cropped': cnn['efficientnet_b0'],
                'clean_ocr': full, 'title_ocr': short}
        for name, text in [('R2_title_body_OCR', base), ('R2_title_OCR', title)]:
            bank[f'tok_{name}'] = [[self.vocab[name].get(w, 1) for w in sequence(text, ocr)]]
        z = np.array([[(cosine - self.stats['clip_mean']) / self.stats['clip_std']]], dtype=np.float32)
        return dict(seen, bank=bank, clip=z)
