"""Datos LFW (funneled): descarga, partición por identidades, recorte facial y muestreo P×K (T0).

Identificador de imagen: '<Persona>_<NNNN>' (p. ej. 'Ada_Lovelace_0003'). La identidad es todo
lo anterior al último '_'. Las particiones train/val/test NO comparten identidades.
"""
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# LFW-funneled mide 250x250 con la cara aproximadamente centrada. Caja cuadrada (izq, arriba, der, abajo)
# alrededor de la región facial, coherente con el recorte por defecto de scikit-learn (filas 70:195).
CROP_BOX = (62, 70, 187, 195)
LFW_URL = "https://ndownloader.figshare.com/files/5976015"
LFW_SHA256 = "b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a"
LFW_FOLDER = "lfw_funneled"


# ---------------------------------------------------------------------------------------------
# Infraestructura proporcionada: descarga, manifiesto e imágenes
# ---------------------------------------------------------------------------------------------
def identity_of(image_id):
    person, number = image_id.rsplit("_", 1)
    if not person or not number.isdigit():
        raise ValueError(f"Identificador inválido: {image_id}")
    return person


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_lfw(root):
    """Descarga lfw-funneled.tgz (≈233 MB, mismo origen que scikit-learn) y lo extrae en root."""
    root = Path(root)
    if (root / LFW_FOLDER).is_dir():
        return root / LFW_FOLDER
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "lfw-funneled.tgz"
    if not archive.exists() or _sha256(archive) != LFW_SHA256:
        print("Descargando LFW-funneled (≈233 MB)...", flush=True)
        temporary = archive.with_name(archive.name + ".tmp")
        urllib.request.urlretrieve(LFW_URL, temporary)
        temporary.replace(archive)
    if _sha256(archive) != LFW_SHA256:
        raise ValueError("Checksum incorrecto: borra lfw-funneled.tgz y vuelve a descargar.")
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(root, filter="data")
        except TypeError:  # Python sin el argumento 'filter' (< 3.10.12 / 3.11.4): comprobación manual
            base = root.resolve()
            for member in tar.getmembers():
                target = (root / member.name).resolve()
                if base not in target.parents or member.issym() or member.islnk():
                    raise ValueError(f"Entrada sospechosa en el archivo: {member.name}")
            tar.extractall(root)
    return root / LFW_FOLDER


def list_lfw(root):
    """{persona: [ids ordenados]} a partir de la carpeta extraída."""
    base = Path(root) / LFW_FOLDER
    if not base.is_dir():
        raise FileNotFoundError(f"No existe {base}: ejecuta prepare_data.py --download")
    people = {}
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        ids = sorted(p.stem for p in folder.glob("*.jpg"))
        if ids:
            people[folder.name] = ids
    return people


def _hash_key(seed, text):
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest(), text


def make_manifest(root, output, persons=(200, 300), seed=2026, min_train_images=4,
                  max_train_images=40, max_eval_images=10, max_train_persons=None):
    """Partición fija por identidades. persons=(val, test).

    1. Personas con >=2 imágenes, ordenadas por SHA256(seed:persona).
    2. Las primeras `test` van a test, las siguientes `val` a validación.
    3. Del resto, las que tienen >= min_train_images forman train.
    Dentro de cada persona las imágenes se ordenan por hash y se recortan a un máximo
    (evita que unas pocas identidades muy frecuentes dominen pares y lotes).
    """
    n_val, n_test = persons
    people = list_lfw(root)
    eligible = sorted((p for p, ids in people.items() if len(ids) >= 2), key=lambda p: _hash_key(seed, p))
    if n_val <= 0 or n_test <= 0 or n_val + n_test >= len(eligible):
        raise ValueError("Número de identidades val/test inválido.")
    test_p, val_p = eligible[:n_test], eligible[n_test:n_test + n_val]
    train_p = [p for p in eligible[n_test + n_val:] if len(people[p]) >= min_train_images]
    if max_train_persons:
        train_p = train_p[:max_train_persons]

    def pick(group, cap):
        out = []
        for person in sorted(group):
            out += sorted(people[person], key=lambda i: _hash_key(seed, i))[:cap]
        return out

    result = {"schema": 1, "seed": seed, "source": "lfw-funneled",
              "selection": "identidades disjuntas por SHA256(seed:persona), imágenes por SHA256(seed:id)",
              "params": {"persons_val": n_val, "persons_test": n_test, "min_train_images": min_train_images,
                         "max_train_images": max_train_images, "max_eval_images": max_eval_images,
                         "max_train_persons": max_train_persons},
              "train": pick(train_p, max_train_images), "val": pick(val_p, max_eval_images),
              "test": pick(test_p, max_eval_images)}
    output = Path(output)
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != result:
            raise ValueError("El manifiesto existente difiere: usa otra ruta.")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def read_manifest(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    groups = {s: record[s] for s in ("train", "val", "test")}
    flat = sum(groups.values(), [])
    if any(not g for g in groups.values()) or len(set(flat)) != len(flat):
        raise ValueError("Particiones vacías o con imágenes repetidas.")
    persons = {s: {identity_of(i) for i in g} for s, g in groups.items()}
    if persons["train"] & persons["val"] or persons["train"] & persons["test"] or persons["val"] & persons["test"]:
        raise ValueError("Una identidad aparece en dos particiones.")
    return record


def manifest_digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def load_face(root, image_id):
    """PIL RGB recortado con CROP_BOX (no se redimensiona)."""
    path = Path(root) / LFW_FOLDER / identity_of(image_id) / f"{image_id}.jpg"
    with Image.open(path) as image:
        image = image.convert("RGB")
    if image.size != (250, 250):
        raise ValueError(f"LFW-funneled debería medir 250x250: {path}")
    return image.crop(CROP_BOX)


def face_tensor(face, size, flip=False):
    """PIL -> float32 3×size×size normalizado con ImageNet, flip horizontal opcional."""
    face = face.convert("RGB").resize((size, size), Image.BILINEAR)
    if flip:
        face = face.transpose(Image.FLIP_LEFT_RIGHT)
    return TF.normalize(TF.to_tensor(face), MEAN, STD)


class FaceImages(Dataset):
    """Imágenes para extraer características: devuelve (original, volteada)."""
    def __init__(self, root, ids, size):
        self.root, self.ids, self.size = root, list(ids), size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        face = load_face(self.root, self.ids[index])
        return face_tensor(face, self.size), face_tensor(face, self.size, flip=True)


def labels_for(ids):
    """Identidades -> enteros 0..C-1 en orden alfabético. Devuelve (tensor long, lista de nombres)."""
    names = sorted({identity_of(i) for i in ids})
    index = {n: k for k, n in enumerate(names)}
    return torch.tensor([index[identity_of(i)] for i in ids], dtype=torch.long), names


def gallery_probe_split(ids):
    """Identificación cerrada: la primera imagen de cada persona (orden del manifiesto) es galería y
    las demás son probes. Devuelve dos listas de posiciones en `ids`."""
    seen, gallery, probes = set(), [], []
    for position, image_id in enumerate(ids):
        person = identity_of(image_id)
        (probes if person in seen else gallery).append(position)
        seen.add(person)
    return gallery, probes


# ---------------------------------------------------------------------------------------------
# T0 · Muestreo P×K
# ---------------------------------------------------------------------------------------------
class PKSampler:
    """Genera lotes de P identidades distintas × K imágenes distintas de cada una.

    labels: secuencia de enteros (identidad de cada muestra). Cada identidad debe tener >= K muestras.
    batches_per_epoch: por defecto len(labels) // (P*K).
    generator: torch.Generator. TODA la aleatoriedad sale de él (reproducible y reanudable).
    Iterar produce `batches_per_epoch` listas de P*K índices, agrupadas por identidad:
    [i(a,1),...,i(a,K), i(b,1),...,i(b,K), ...].
    """
    def __init__(self, labels, p, k, generator, batches_per_epoch=None):
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.p, self.k, self.generator = p, k, generator
        self.by_class = {}
        for index, label in enumerate(self.labels.tolist()):
            self.by_class.setdefault(label, []).append(index)
        self.classes = sorted(self.by_class)
        if p < 2 or k < 2:
            raise ValueError("P y K deben ser >= 2 para que haya positivos y negativos.")
        if len(self.classes) < p:
            raise ValueError("Hay menos identidades que P.")
        if any(len(v) < k for v in self.by_class.values()):
            raise ValueError("Alguna identidad tiene menos de K muestras.")
        self.batches = batches_per_epoch or max(1, len(self.labels) // (p * k))

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            # TODO T0_SAMPLER: Elige P identidades distintas y K índices distintos 
            # de cada una con torch.randperm(..., generator=self.generator) 
            # y haz yield de la lista de P*K índices agrupados por identidad.
            clases = torch.randperm(len(self.classes), generator=self.generator)[:self.p]
            identidades = [self.classes[i] for i in clases]
            batch = []
            for i in identidades:
                indices = self.by_class[i]
                imagenes = torch.randperm(len(indices), generator=self.generator)[:self.k]
                for j in imagenes:
                    batch.append(indices[j])                
            yield batch

# ---------------------------------------------------------------------------------------------
# Características precalculadas
# ---------------------------------------------------------------------------------------------
class FeatureBank:
    """Carga el fichero de extract_features.py y ofrece tensores por partición."""
    def __init__(self, path, manifest_path):
        self.record = torch.load(path, map_location="cpu", weights_only=True)
        if self.record.get("schema") != 1:
            raise ValueError("Fichero de características incompatible.")
        self.manifest = read_manifest(manifest_path)
        if self.record["manifest_sha256"] != manifest_digest(self.manifest):
            raise ValueError("Las características no corresponden a este manifiesto: vuelve a extraerlas.")
        self.position = {image_id: i for i, image_id in enumerate(self.record["ids"])}
        self.dim = self.record["features"].shape[1]
        # Estandarización con la media y desviación de TRAIN (las mismas para val/test).
        # Las características de un extractor genérico comparten una componente común grande (todas las caras
        # se parecen entre sí para una red que no se entrenó para distinguir personas). Restarla evita que todos los embeddings
        # empiecen casi iguales, situación de la que la triplet loss no sabe salir.
        train = self._raw("train")[0]
        self.mean, self.std = train.mean(0), train.std(0).clamp(min=1e-6)

    def _raw(self, name):
        rows = torch.tensor([self.position[i] for i in self.manifest[name]])
        return self.record["features"][rows].float(), self.record["flipped"][rows].float()

    def split(self, name):
        """(ids, features N×D, flipped N×D, labels N, nombres) de train/val/test, estandarizadas."""
        ids = self.manifest[name]
        labels, names = labels_for(ids)
        features, flipped = self._raw(name)
        return ids, (features - self.mean) / self.std, (flipped - self.mean) / self.std, labels, names
