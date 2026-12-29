"""
HDD Acoustic Fault Detection - PyTorch Dataset & DataLoader
Single Source of Truth: ADR-001 & AGENTS.md

Moduł ładowania danych w formacie PyTorch (Dataset & DataLoader) z plików .npy
wygenerowanych przez hdd_audio_encoder.py w dataset_encoded/{train,validate,test}.
Zawiera implementację SpecAugment (Time & Frequency Masking) oraz ważenie klas.
"""

import json
import re
import random
import warnings
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Sequence, Union, Callable
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, SequentialSampler, WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight

# Stałe wejściowe zgodne z ADR-001
INPUT_SHAPE_TF = (128, 259, 3)   # Na dysku .npy
INPUT_SHAPE_PT = (3, 128, 259)   # Channel-First w pamięci PyTorch


def extract_recording_key_from_npy(path: Path) -> str:
    """
    Wyodrębnia kanoniczny klucz nagrania źródłowego z nazwy pliku .npy,
    usuwając sufiksy segmentacji (_chunk\\d+) oraz augmentacji (_v\\d+, _aug\\d+, _pitch\\d+).
    """
    stem = Path(path).stem
    while re.search(r"_chunk\d+$|_(?:v|aug|pitch)\d+$", stem, re.IGNORECASE):
        stem = re.sub(r"_chunk\d+$|_(?:v|aug|pitch)\d+$", "", stem, flags=re.IGNORECASE)
    return stem


def drive_keys_for_npy(paths: Sequence[Union[str, Path]]) -> List[str]:
    """
    Fizyczny dysk (group_key ze split_manifest.json zbioru) dla tensorów {zbiór}/{split}/{klasa}/{nagranie}_chunkNNN.npy.
    Bez manifestu (zbiory testowe) albo bez wpisu w manifeście: klucz nagrania z nazwy pliku.
    """
    manifests: Dict[Path, Dict[Tuple[str, str], str]] = {}
    keys: List[str] = []
    for raw in paths:
        p = Path(raw)
        rec = extract_recording_key_from_npy(p)
        root = p.parent.parent.parent
        if root not in manifests:
            mf = root / "split_manifest.json"
            files = json.loads(mf.read_text(encoding="utf-8"))["files"] if mf.is_file() else []
            manifests[root] = {(f["class"], Path(f["file"]).stem): f["group_key"] for f in files}
        table = manifests[root]
        source = re.sub(r"_chunk\d+$", "", p.stem, flags=re.IGNORECASE)
        keys.append(table.get((p.parent.name, source)) or table.get((p.parent.name, rec)) or rec)
    return keys


class SpecAugmentPyTorch:
    """
    Augmentacja SpecAugment w locie (Frequency Masking, Time Masking, szum Gaussa i losowy gain)
    dla tensora PyTorch (3, 128, 259). Aktywna wyłącznie w treningu.
    """
    def __init__(
        self,
        max_freq_mask: int = 12,
        max_time_mask: int = 24,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        noise_std: float = 0.015,
        gain_range: Tuple[float, float] = (0.90, 1.10),
    ):
        self.max_freq_mask = max_freq_mask
        self.max_time_mask = max_time_mask
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.noise_std = noise_std
        self.gain_range = gain_range

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        # Oczekuje tensora (C, H, W) = (3, 128, 259)
        if tensor.ndim != 3 or tensor.shape[0] != 3:
            raise ValueError(f"SpecAugmentPyTorch oczekuje tensora (3, H, W), otrzymano {tuple(tensor.shape)}")
        c, h, w = tensor.shape
        augmented = tensor.clone()

        # Frequency Masking (wielokrotne pasma, włącznie z ostatnim pasmem)
        if self.max_freq_mask > 0 and self.num_freq_masks > 0:
            for _ in range(self.num_freq_masks):
                f_len = int(torch.randint(0, self.max_freq_mask + 1, (1,)).item())
                if 0 < f_len < h:
                    f0 = int(torch.randint(0, h - f_len + 1, (1,)).item())
                    augmented[:, f0:f0 + f_len, :] = 0.0

        # Time Masking (wielokrotne okna, włącznie z ostatnią ramką)
        if self.max_time_mask > 0 and self.num_time_masks > 0:
            for _ in range(self.num_time_masks):
                t_len = int(torch.randint(0, self.max_time_mask + 1, (1,)).item())
                if 0 < t_len < w:
                    t0 = int(torch.randint(0, w - t_len + 1, (1,)).item())
                    augmented[:, :, t0:t0 + t_len] = 0.0

        # Lekki szum Gaussa + losowe skalowanie wzmocnienia (gain)
        if self.noise_std > 0.0:
            augmented = augmented + torch.randn_like(augmented) * self.noise_std
        if self.gain_range is not None and self.gain_range[1] > self.gain_range[0]:
            gain = float(torch.empty(1).uniform_(self.gain_range[0], self.gain_range[1]).item())
            augmented = augmented * gain

        return augmented


class HddNpyDataset(Dataset):
    """
    PyTorch Dataset wczytujący tensory .npy dla wycinków akustycznych HDD.
    Obsługuje wstępne załadowanie do pamięci RAM (preload=True), eliminując narzut dyskowy I/O.
    """
    def __init__(
        self,
        file_paths: List[Path],
        labels: List[int],
        is_training: bool = False,
        augment: bool = False,
        max_freq_mask: int = 12,
        max_time_mask: int = 24,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        noise_std: float = 0.015,
        gain_range: Tuple[float, float] = (0.90, 1.10),
        preload: bool = True
    ):
        self.file_paths = [Path(p) for p in file_paths]
        self.labels = labels
        self.is_training = is_training
        self.augment = augment and is_training
        self.spec_augment = (
            SpecAugmentPyTorch(
                max_freq_mask=max_freq_mask,
                max_time_mask=max_time_mask,
                num_freq_masks=num_freq_masks,
                num_time_masks=num_time_masks,
                noise_std=noise_std,
                gain_range=gain_range,
            )
            if self.augment
            else None
        )
        self.preload = preload

        if len(self.labels) != len(self.file_paths):
            raise ValueError(f"HddNpyDataset: {len(self.file_paths)} plików, ale {len(self.labels)} etykiet")

        if self.preload:
            self.tensors = [torch.from_numpy(self._load_channel_first(p)) for p in self.file_paths]
        else:
            self.tensors = None

    @staticmethod
    def _load_channel_first(path: Path) -> np.ndarray:
        """Wczytuje tensor .npy jako (3, 128, 259) float32; zły kształt lub NaN/Inf to błąd (audyt L18)."""
        data = np.load(path).astype(np.float32)
        if data.shape == INPUT_SHAPE_TF:
            data = np.transpose(data, (2, 0, 1))
        elif data.shape != INPUT_SHAPE_PT:
            raise ValueError(
                f"{path}: kształt {data.shape}, oczekiwano {INPUT_SHAPE_TF} lub {INPUT_SHAPE_PT}"
            )
        if not np.isfinite(data).all():
            raise ValueError(f"{path}: tensor zawiera NaN/Inf ({int((~np.isfinite(data)).sum())} wartości)")
        return data

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.tensors is not None:
            tensor = self.tensors[idx]
        else:
            tensor = torch.from_numpy(self._load_channel_first(self.file_paths[idx]))

        if self.augment and self.spec_augment is not None:
            tensor = self.spec_augment(tensor)

        label = int(self.labels[idx])
        return tensor, label


def resolve_dataset_dir(custom_path: Optional[str] = None) -> Path:
    """Lokalizuje katalog z danymi dataset_encoded."""
    project_root = Path(__file__).resolve().parent.parent
    if custom_path:
        p = Path(custom_path)
        if p.exists():
            return p.resolve()
        p_root = project_root / custom_path
        if p_root.exists():
            return p_root.resolve()
        raise FileNotFoundError(f"Nie znaleziono katalogu danych: {custom_path}")

    current_dir = Path(__file__).resolve().parent
    candidates = [
        Path("dataset_encoded"),
        project_root / "dataset_encoded",
        current_dir / "dataset_encoded",
        project_root / "data" / "dataset_encoded",
    ]
    for c in candidates:
        if c.exists() and (c / "train").exists():
            return c.resolve()

    return (project_root / "dataset_encoded").resolve()


def discover_classes_and_files(
    split_dir: Path,
    expected_classes: Optional[List[str]] = None
) -> Tuple[List[str], List[Path], List[int]]:
    """Wykrywa klasy i pliki .npy w danym podkatalogu."""
    if not split_dir.exists():
        return [], [], []

    subdirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
    if not subdirs:
        npy_files = sorted(list(split_dir.glob("*.npy")))
        return ["default"], npy_files, [0] * len(npy_files)

    class_names = expected_classes if expected_classes is not None else [d.name for d in subdirs]
    if expected_classes is not None:
        # Audyt L15: klasa w val/test, której nie ma w train, nie może zostać cicho pominięta.
        extra = sorted(d.name for d in subdirs if d.name not in set(expected_classes)
                       and any(d.glob("*.npy")))
        if extra:
            raise ValueError(
                f"{split_dir}: klasy {extra} nie występują w zbiorze referencyjnym {list(expected_classes)} "
                f"(brak nagrań tej klasy w train?)."
            )
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    all_files: List[Path] = []
    all_labels: List[int] = []

    for c_name in class_names:
        c_folder = split_dir / c_name
        if not c_folder.exists():
            continue
        files = sorted(list(c_folder.glob("*.npy")))
        all_files.extend(files)
        all_labels.extend([class_to_idx[c_name]] * len(files))

    return class_names, all_files, all_labels


def compute_balanced_class_weights(
    labels: List[int],
    num_classes: int,
    use_sqrt_smoothing: bool = True,
    classes: Optional[List[str]] = None,
    normal_weight_cap: Optional[float] = None
) -> torch.Tensor:
    """
    Oblicza zrównoważone wagi klas na podstawie compute_class_weight('balanced')
    bez sztucznego faworyzowania klasy większościowej 'normal'.
    """
    if not labels:
        return torch.ones(num_classes, dtype=torch.float32)

    unique_present = np.unique(labels)
    computed = compute_class_weight(class_weight="balanced", classes=unique_present, y=labels)
    weight_dict = dict(zip(unique_present, computed))

    # Audyt L18: normal_weight_cap ogranicza wyłącznie wagę klasy 'normal'; zakres przycięcia
    # pozostałych klas jest taki sam jak bez tego argumentu.
    low_clip = 0.7
    high_clip = 1.5

    weights = []
    for i in range(num_classes):
        w = float(weight_dict.get(i, 1.0))
        if use_sqrt_smoothing:
            w = float(np.clip(np.sqrt(w), low_clip, high_clip))
        else:
            w = float(np.clip(w, low_clip, high_clip))

        c_name = classes[i] if (classes and i < len(classes)) else None
        if c_name == "normal" and normal_weight_cap is not None:
            w = min(w, float(normal_weight_cap))
        weights.append(w)

    return torch.tensor(weights, dtype=torch.float32)


def _make_worker_init_fn(seed: Optional[int]):
    """
    Seeduje numpy i random w workerze z torch.initial_seed() (audyt L18). DataLoader nadaje każdemu workerowi
    w każdej epoce inne ziarno torch (base_seed + worker_id, base_seed losowany z generatora loadera),
    więc maski SpecAugment nie powtarzają się między epokami. Stałe seed + worker_id powtarzało je co epokę.
    Przy num_workers=0 funkcja nie jest wywoływana.
    """
    if seed is None:
        return None

    def _init_fn(worker_id: int) -> None:
        s = torch.initial_seed() % (2 ** 32)
        np.random.seed(s)
        random.seed(s)

    return _init_fn


# Skład klasy 'normal' w samplerze (decyzja 2026-12-16): prawdziwe zdrowe dyski są rdzeniem klasy,
# tło nie-HDD (oe_*) i syntetyki (synth_*) tylko domieszką. Wartości to udziały w masie klasy 'normal'.
DEFAULT_NORMAL_COMPOSITION: Dict[str, float] = {"real": 0.65, "oe": 0.18, "synth": 0.17}
# Maksymalny udział jednego fizycznego dysku w podgrupie 'real' klasy 'normal'.
DEFAULT_NORMAL_DRIVE_CAP: float = 0.10


def normal_subgroup(recording_key: str) -> str:
    """Podgrupa nagrania klasy 'normal': 'oe' (tło nie-HDD), 'synth' (syntetyk) albo 'real' (prawdziwy dysk)."""
    k = recording_key.lower()
    if k.startswith("oe_"):
        return "oe"
    if k.startswith("synth_"):
        return "synth"
    return "real"


def _cap_shares(shares: Dict[str, float], cap: float) -> Dict[str, float]:
    """Przycina udziały (suma 1) do `cap` i rozdziela nadwyżkę proporcjonalnie na resztę (water-filling)."""
    total = sum(shares.values())
    if not shares or total <= 0.0:
        return dict(shares)
    eff_cap = max(cap, 1.0 / len(shares))
    out = {k: v / total for k, v in shares.items()}
    fixed: Dict[str, float] = {}
    for _ in range(len(out)):
        over = {k for k, v in out.items() if k not in fixed and v > eff_cap + 1e-12}
        if not over:
            break
        for k in over:
            fixed[k] = eff_cap
        free = {k: v for k, v in out.items() if k not in fixed}
        free_total = sum(free.values())
        remaining = 1.0 - sum(fixed.values())
        out = dict(fixed)
        for k, v in free.items():
            out[k] = remaining * v / free_total if free_total > 0 else 0.0
    return out


def compute_recording_shares(
    recording_masses: Dict[str, float],
    is_normal: bool,
    drive_of: Optional[Callable[[str], str]] = None,
    normal_composition: Optional[Dict[str, float]] = None,
    normal_drive_cap: Optional[float] = DEFAULT_NORMAL_DRIVE_CAP,
) -> Dict[str, float]:
    """
    Udział każdego nagrania w masie jego klasy (suma = 1).
    Klasy awarii: proporcjonalnie do masy nagrania. Klasa 'normal': najpierw podział między
    podgrupy real/oe/synth wg normal_composition (pustych podgrup nie liczymy), w 'real'
    dodatkowo limit udziału jednego fizycznego dysku (normal_drive_cap).
    """
    total = sum(recording_masses.values())
    if not is_normal or total <= 0.0:
        return {r: m / total for r, m in recording_masses.items()} if total > 0 else {}

    comp = dict(DEFAULT_NORMAL_COMPOSITION if normal_composition is None else normal_composition)
    groups: Dict[str, Dict[str, float]] = {}
    for r, m in recording_masses.items():
        groups.setdefault(normal_subgroup(r), {})[r] = m
    missing = sorted(g for g in groups if g not in comp)
    if missing:
        # TODO 26: brakująca podgrupa była po cichu zerowana (jej nagrania znikały z samplera).
        raise ValueError(
            f"normal_composition nie zawiera podgrup obecnych w klasie 'normal': {missing} "
            f"(podano: {sorted(comp)}). Podaj je jawnie (udział 0 wyłącza podgrupę)."
        )
    zeroed = sorted(g for g in groups if float(comp[g]) <= 0.0)
    if zeroed:
        warnings.warn(
            f"normal_composition: podgrupy {zeroed} mają udział 0, ich nagrania 'normal' nie trafią do samplera.",
            RuntimeWarning,
            stacklevel=2,
        )
    present = {g: float(comp[g]) for g in groups}
    comp_total = sum(present.values())
    if comp_total <= 0.0:
        return {r: m / total for r, m in recording_masses.items()}

    shares: Dict[str, float] = {}
    for g, recs in groups.items():
        g_share = present[g] / comp_total
        g_total = sum(recs.values())
        if g == "real" and drive_of is not None and normal_drive_cap:
            drive_mass: Dict[str, float] = {}
            for r, m in recs.items():
                d = drive_of(r)
                drive_mass[d] = drive_mass.get(d, 0.0) + m
            drive_share = _cap_shares(drive_mass, normal_drive_cap)
            for r, m in recs.items():
                d = drive_of(r)
                shares[r] = g_share * drive_share[d] * (m / drive_mass[d])
        else:
            for r, m in recs.items():
                shares[r] = g_share * (m / g_total)
    return shares


def create_pytorch_dataloaders(
    dataset_dir: Union[str, Path],
    batch_size: int = 32,
    num_workers: Optional[int] = None,
    augment_train: bool = True,
    preload: bool = True,
    balance_by_recording: bool = True,
    recording_power: float = 0.85,
    normal_target_share: float = 0.52,
    seed: Optional[int] = None,
    normal_composition: Optional[Dict[str, float]] = None,
    normal_drive_cap: Optional[float] = DEFAULT_NORMAL_DRIVE_CAP,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], torch.Tensor]:
    """
    Tworzy kompletne DataLoader'y dla train, validate i test.
    Sampler (balance_by_recording) waży nagrania n_win^-recording_power, ustala udział klasy 'normal'
    (normal_target_share) oraz jej skład real/oe/synth (normal_composition) z limitem na dysk (normal_drive_cap).
    Gdy preload=True i num_workers=None, automatycznie ustawia num_workers=0, unikając kopiowania RAM.
    """
    if num_workers is None:
        eff_workers = 0 if preload else 2
    else:
        eff_workers = int(num_workers)

    dataset_path = Path(dataset_dir)
    train_dir = dataset_path / "train"
    val_dir = dataset_path / "validate"
    test_dir = dataset_path / "test"

    classes, train_files, train_labels = discover_classes_and_files(train_dir)
    _, val_files, val_labels = discover_classes_and_files(val_dir, expected_classes=classes)
    _, test_files, test_labels = discover_classes_and_files(test_dir, expected_classes=classes)
    # Audyt L15: klasa z pustym katalogiem train, a z oknami w val/test, też nie ma czego się nauczyć.
    absent_in_train = sorted(
        classes[c] for c in (set(val_labels) | set(test_labels)) - set(train_labels)
    )
    if absent_in_train:
        raise ValueError(f"Klasy {absent_in_train} mają okna w validate/test, ale 0 okien w train ({train_dir}).")

    loader_gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None

    train_sampler: Optional[WeightedRandomSampler] = None
    if balance_by_recording and train_files:
        recording_keys = [extract_recording_key_from_npy(f) for f in train_files]
        recording_window_count: Dict[Tuple[int, str], int] = {}
        for lbl, rkey in zip(train_labels, recording_keys):
            recording_window_count[(lbl, rkey)] = recording_window_count.get((lbl, rkey), 0) + 1

        num_classes = len(classes)
        if "normal" in classes and num_classes > 1:
            normal_idx = classes.index("normal")
            fault_share = (1.0 - normal_target_share) / (num_classes - 1)
            target_share = [
                normal_target_share if c == normal_idx else fault_share
                for c in range(num_classes)
            ]
        else:
            target_share = [1.0 / max(1, num_classes)] * num_classes

        # Masa nagrania n_win^(1-power); okno dostaje udział nagrania / n_win.
        masses_by_class: Dict[int, Dict[str, float]] = {}
        for (lbl, rkey), n_win_r in recording_window_count.items():
            masses_by_class.setdefault(lbl, {})[rkey] = float(n_win_r) ** (1.0 - recording_power)

        normal_idx_opt = classes.index("normal") if "normal" in classes else None
        drive_of = None
        if normal_idx_opt is not None:
            try:
                from ml.hdd_audio_encoder import load_drive_map, extract_recording_group_key
            except ImportError:
                from hdd_audio_encoder import load_drive_map, extract_recording_group_key
            dmap = load_drive_map()
            drive_of = lambda r: dmap.get(("normal", r.lower())) or extract_recording_group_key(Path(r + ".wav"))

        rec_share: Dict[Tuple[int, str], float] = {}
        for lbl, masses in masses_by_class.items():
            shares = compute_recording_shares(
                masses,
                is_normal=(lbl == normal_idx_opt),
                drive_of=drive_of,
                normal_composition=normal_composition,
                normal_drive_cap=normal_drive_cap,
            )
            for rkey, s in shares.items():
                rec_share[(lbl, rkey)] = s

        if normal_idx_opt is not None:
            sub_tot: Dict[str, float] = {}
            for (lbl, rkey), s in rec_share.items():
                if lbl == normal_idx_opt:
                    g = normal_subgroup(rkey)
                    sub_tot[g] = sub_tot.get(g, 0.0) + s
            print("[Sampler] Skład klasy 'normal': " + ", ".join(f"{g}={v:.2f}" for g, v in sorted(sub_tot.items())))

        sample_weights = []
        for lbl, rkey in zip(train_labels, recording_keys):
            n_win_r = max(1, recording_window_count.get((lbl, rkey), 1))
            sample_weights.append(target_share[lbl] * rec_share.get((lbl, rkey), 0.0) / float(n_win_r))

        train_sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(train_labels),
            replacement=True,
            generator=loader_gen,
        )
        class_weights = torch.ones(num_classes, dtype=torch.float32)
    else:
        class_weights = compute_balanced_class_weights(
            train_labels, num_classes=len(classes), classes=classes
        )

    train_ds = HddNpyDataset(train_files, train_labels, is_training=True, augment=augment_train, preload=preload)
    val_ds = HddNpyDataset(val_files, val_labels, is_training=False, augment=False, preload=preload)
    test_ds = HddNpyDataset(test_files, test_labels, is_training=False, augment=False, preload=preload)

    pin_mem = torch.cuda.is_available()
    worker_init = _make_worker_init_fn(seed)
    # Audyt L11: ostatni batch o rozmiarze 1 wywraca BatchNorm1d w trybie train; odrzucamy go tylko wtedy.
    n_train_samples = len(train_sampler) if train_sampler is not None else len(train_ds)
    train_drop_last = batch_size > 1 and n_train_samples % batch_size == 1
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=eff_workers,
        pin_memory=pin_mem,
        worker_init_fn=worker_init,
        generator=loader_gen if train_sampler is None else None,
        drop_last=train_drop_last,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=eff_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=eff_workers, pin_memory=pin_mem
    )

    return train_loader, val_loader, test_loader, classes, class_weights


def spec_augment_batch(
    x: torch.Tensor,
    max_freq_mask: int,
    max_time_mask: int,
    num_freq_masks: int,
    num_time_masks: int,
    noise_std: float,
    gain_range: Optional[Tuple[float, float]],
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Wektorowa wersja SpecAugmentPyTorch dla batcha (B, 3, H, W) na dowolnym urządzeniu.
    Ten sam rozkład co wersja per próbka: długość maski ~ U{0..max}, maska tylko gdy 0 < len < wymiar,
    początek ~ U{0..wymiar-len}; potem szum Gaussa, potem gain ~ U(gain_range) na próbkę.
    Strumień losowy jest inny niż w wersji CPU, więc wyniki nie są identyczne bit w bit.
    """
    b, _, h, w = x.shape
    dev = x.device
    out = x.clone()

    def _band_mask(n_masks: int, max_len: int, size: int) -> Optional[torch.Tensor]:
        if max_len <= 0 or n_masks <= 0:
            return None
        pos = torch.arange(size, device=dev).unsqueeze(0)  # (1, size)
        keep = torch.ones((b, size), dtype=torch.bool, device=dev)
        for _ in range(n_masks):
            length = torch.randint(0, max_len + 1, (b,), device=dev, generator=generator)
            start = (torch.rand((b,), device=dev, generator=generator) * (size - length + 1).float()).floor().long()
            active = (length > 0) & (length < size)
            band = (pos >= start.unsqueeze(1)) & (pos < (start + length).unsqueeze(1)) & active.unsqueeze(1)
            keep &= ~band
        return keep

    keep_f = _band_mask(num_freq_masks, max_freq_mask, h)
    if keep_f is not None:
        out = out * keep_f[:, None, :, None].to(out.dtype)
    keep_t = _band_mask(num_time_masks, max_time_mask, w)
    if keep_t is not None:
        out = out * keep_t[:, None, None, :].to(out.dtype)
    if noise_std > 0.0:
        out = out + torch.randn(out.shape, device=dev, generator=generator, dtype=out.dtype) * noise_std
    if gain_range is not None and gain_range[1] > gain_range[0]:
        g = torch.rand((b,), device=dev, generator=generator, dtype=out.dtype)
        g = gain_range[0] + g * (gain_range[1] - gain_range[0])
        out = out * g[:, None, None, None]
    return out


class GpuResidentLoader:
    """
    Iterator batchy z całym zbiorem w pamięci urządzenia (VRAM). Zastępuje DataLoader w pętli treningowej:
    - tensory kopiowane do urządzenia raz, w konstruktorze;
    - indeksy z tego samego samplera co w DataLoaderze (WeightedRandomSampler / RandomSampler / Sequential),
      więc kolejność próbek jest identyczna jak w ścieżce CPU przy tym samym seedzie;
    - SpecAugment wektorowo na urządzeniu (spec_augment_batch), tylko gdy dataset.augment jest True.
    Atrybuty .dataset, .sampler, .batch_size i .drop_last jak w DataLoaderze (kalibracja OOD używa .dataset).
    """

    def __init__(self, loader: DataLoader, device: Union[str, torch.device], seed: Optional[int] = None):
        ds = loader.dataset
        if not isinstance(ds, HddNpyDataset):
            raise TypeError("GpuResidentLoader obsługuje tylko HddNpyDataset.")
        self.dataset = ds
        self.sampler = loader.sampler
        self.batch_size = int(loader.batch_size)
        self.drop_last = bool(loader.drop_last)
        self.loader_generator = loader.generator
        self.device = torch.device(device)
        tensors = ds.tensors if ds.preload else [
            torch.from_numpy(ds._load_channel_first(p)) for p in ds.file_paths
        ]
        self.x = torch.stack(tensors, dim=0).to(self.device)
        self.y = torch.as_tensor(ds.labels, dtype=torch.long).to(self.device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed) if seed is not None else int(torch.initial_seed() % (2 ** 63)))

    @staticmethod
    def nbytes_for(loader: DataLoader) -> int:
        n = len(loader.dataset)
        return n * int(np.prod(INPUT_SHAPE_PT)) * 4

    def __len__(self) -> int:
        n = len(self.sampler)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        # DataLoader na starcie epoki pobiera ziarno bazowe z loader.generator (albo z globalnego RNG torch).
        # Ten sam pobór tutaj daje tę samą permutację RandomSamplera i ten sam stan globalnego RNG.
        torch.empty((), dtype=torch.int64).random_(generator=self.loader_generator)
        idx = torch.as_tensor(list(iter(self.sampler)), dtype=torch.long).to(self.device)
        n = idx.numel()
        stop = n - (n % self.batch_size) if self.drop_last else n
        sa = self.dataset.spec_augment if self.dataset.augment else None
        for s in range(0, stop, self.batch_size):
            bi = idx[s:s + self.batch_size]
            xb = self.x.index_select(0, bi)
            if sa is not None:
                xb = spec_augment_batch(
                    xb, sa.max_freq_mask, sa.max_time_mask, sa.num_freq_masks, sa.num_time_masks,
                    sa.noise_std, sa.gain_range, generator=self.generator,
                )
            yield xb, self.y.index_select(0, bi)


def make_gpu_resident(
    loader: DataLoader,
    device: Union[str, torch.device],
    seed: Optional[int] = None,
    max_vram_fraction: float = 0.5,
) -> Union[DataLoader, "GpuResidentLoader"]:
    """
    Zwraca GpuResidentLoader, gdy urządzenie to GPU i zbiór zajmie <= max_vram_fraction wolnej VRAM;
    w przeciwnym razie zwraca oryginalny DataLoader (z komunikatem).
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        return loader
    need = GpuResidentLoader.nbytes_for(loader)
    free, _total = torch.cuda.mem_get_info(dev)
    if need > max_vram_fraction * free:
        print(f"[GPU-resident] Zbiór {need / 2**30:.2f} GB > {max_vram_fraction:.0%} wolnej VRAM "
              f"({free / 2**30:.2f} GB): zostaje DataLoader na CPU.")
        return loader
    return GpuResidentLoader(loader, dev, seed=seed)


def _extract_features_by_class(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    fault_indices: List[int]
) -> Dict[int, torch.Tensor]:
    """Ekstrahuje wektory cech 128-d dla zadanych klas bez gradientów i bez augmentacji."""
    features_by_cls: Dict[int, List[torch.Tensor]] = {idx: [] for idx in fault_indices}
    with torch.no_grad():
        for x_b, y_b in loader:
            x_b = x_b.to(device, non_blocking=True)
            f_b = model.extract_features(x_b).detach().cpu()
            for i in range(f_b.shape[0]):
                lbl = int(y_b[i].item())
                if lbl in features_by_cls:
                    features_by_cls[lbl].append(f_b[i])
    return {
        idx: (torch.stack(feats, dim=0) if feats else torch.empty((0, 128), dtype=torch.float32))
        for idx, feats in features_by_cls.items()
    }


def calibrate_open_set_prototypes(
    model: torch.nn.Module,
    dataset_dir: Optional[Union[str, Path]] = None,
    train_files: Optional[List[Path]] = None,
    train_labels: Optional[List[int]] = None,
    val_files: Optional[List[Path]] = None,
    val_labels: Optional[List[int]] = None,
    classes: Optional[List[str]] = None,
    batch_size: int = 32,
    num_workers: int = 0,
    device: Optional[Union[str, torch.device]] = None,
    percentile: float = 5.0,
    threshold_min: float = 0.35,
    threshold_max: float = 0.65,
    margin_offset: float = 0.05,
    gamma: float = 12.0,
    use_smpc: Optional[bool] = None,
    smpc_subcenters: Optional[int] = None,
    spherical_kmeans_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    train_ds: Optional[HddNpyDataset] = None,
    val_ds: Optional[HddNpyDataset] = None,
    target_val_fpr: Optional[float] = None,
    min_bias_recordings: int = 0,
) -> Dict[str, object]:
    """
    Wspólna funkcja kalibracji OOD (Open-Set Prototype Rejection) dla modelu klasycznego i SMPC:
    - Używa train BEZ SpecAugment do centroidów (lub przekazanego train_ds z tymczasowo wyłączonym augment).
    - Używa czystego validate do wyznaczenia progów OOD.
    """
    if device is None:
        resolved_device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    else:
        resolved_device = torch.device(device)

    prev_train_aug = None
    if train_ds is not None and val_ds is not None:
        prev_train_aug = train_ds.augment
        train_clean_ds = train_ds
        val_clean_ds = val_ds
    else:
        if train_files is None or train_labels is None or val_files is None or val_labels is None:
            if dataset_dir is None:
                raise ValueError("Wymagane dataset_dir lub jawne listy train_files/val_files do kalibracji OOD.")
            ds_path = Path(dataset_dir)
            discovered_classes, t_files, t_labels = discover_classes_and_files(ds_path / "train", expected_classes=classes)
            if classes is None:
                classes = discovered_classes
            _, v_files, v_labels = discover_classes_and_files(ds_path / "validate", expected_classes=classes)
            train_files = t_files if train_files is None else train_files
            train_labels = t_labels if train_labels is None else train_labels
            val_files = v_files if val_files is None else val_files
            val_labels = v_labels if val_labels is None else val_labels
        # Jednorazowy przebieg z preload=False i num_workers=0 oszczędza ~2.2 GB RAM
        train_clean_ds = HddNpyDataset(train_files, train_labels, is_training=False, augment=False, preload=False)
        val_clean_ds = HddNpyDataset(val_files, val_labels, is_training=False, augment=False, preload=False)

    # Audyt L13: augment wyłączamy wewnątrz try, by wyjątek w dowolnym kroku go przywrócił.
    try:
        if prev_train_aug is not None:
            train_ds.augment = False
        if classes is None:
            classes = ["beeping", "clicking", "normal", "scratching"]

        assert not train_clean_ds.augment and not val_clean_ds.augment

        pin_mem = torch.cuda.is_available() and resolved_device.type == "cuda"
        train_clean_loader = DataLoader(
            train_clean_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem
        )
        val_clean_loader = DataLoader(
            val_clean_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem
        )

        was_training = model.training
        model.eval()
        model.to(resolved_device)

        fault_names = tuple(c for c in classes if c != "normal")
        fault_indices = [classes.index(c) for c in fault_names]
        normal_idx = classes.index("normal") if "normal" in classes else -1
        if not fault_indices:
            fault_indices = [0, 1, 3]

        train_feats = _extract_features_by_class(model, train_clean_loader, resolved_device, fault_indices)
        val_feats = _extract_features_by_class(model, val_clean_loader, resolved_device, fault_indices)
    finally:
        if prev_train_aug is not None:
            train_ds.augment = prev_train_aug

    if use_smpc is None:
        is_smpc = bool(hasattr(model, "use_smpc_head") and bool(model.use_smpc_head.item()))
    else:
        is_smpc = bool(use_smpc)

    if smpc_subcenters is None:
        smpc_subcenters = int(getattr(model, "smpc_subcenters", 3))

    q = max(0.0, min(1.0, float(percentile) / 100.0))
    val_sim_stats: Dict[str, Dict[str, float]] = {}

    if is_smpc:
        prototypes = torch.zeros((len(fault_indices), smpc_subcenters, 128), dtype=torch.float32)
        thresholds = torch.zeros(len(fault_indices), dtype=torch.float32)
        for i, f_idx in enumerate(fault_indices):
            t_f = train_feats[f_idx]
            v_f = val_feats[f_idx]
            cls_name = classes[f_idx] if f_idx < len(classes) else f"class_{f_idx}"
            if v_f.shape[0] == 0:
                print(f"  [WARNING] Brak próbek walidacyjnych dla klasy '{cls_name}' w kalibracji OOD — fallback na zbiór train!")
            has_trained_smpc = (
                hasattr(model, "smpc_prototypes")
                and model.smpc_prototypes.ndim == 3
                and model.smpc_prototypes.shape[0] > f_idx
                and model.smpc_prototypes.shape[1] == smpc_subcenters
                and model.smpc_prototypes.data[f_idx].abs().sum().item() > 0
            )
            if has_trained_smpc:
                sub_centers = F.normalize(model.smpc_prototypes.data[f_idx].detach().cpu(), p=2, dim=-1)
            elif t_f.shape[0] > 0 and spherical_kmeans_fn is not None:
                sub_centers = F.normalize(
                    spherical_kmeans_fn(F.normalize(t_f, p=2, dim=1), smpc_subcenters),
                    p=2,
                    dim=-1,
                )
            else:
                sub_centers = torch.zeros((smpc_subcenters, 128), dtype=torch.float32)

            prototypes[i] = sub_centers
            eval_f = v_f if v_f.shape[0] > 0 else t_f
            if eval_f.shape[0] > 0 and sub_centers.abs().sum().item() > 0:
                eval_norm = F.normalize(eval_f, p=2, dim=1)
                sims_m = torch.matmul(eval_norm, sub_centers.t())
                sims, _ = torch.max(sims_m, dim=-1)
                sim_min = float(sims.min().item())
                sim_p05 = float(torch.quantile(sims, q).item())
                sim_med = float(sims.median().item())
                sim_max = float(sims.max().item())
                raw_thresh = sim_p05 - float(margin_offset)
                thresh = max(threshold_min, min(threshold_max, raw_thresh))
            else:
                sim_min = sim_p05 = sim_med = sim_max = raw_thresh = float(threshold_min)
                thresh = threshold_min
            thresholds[i] = thresh
            val_sim_stats[cls_name] = {
                "min": sim_min,
                "p05": sim_p05,
                "median": sim_med,
                "max": sim_max,
                "raw_threshold": raw_thresh,
                "threshold": thresh,
            }
            print(
                f"  - Prototyp SMPC (M={smpc_subcenters}) {cls_name:12s}: "
                f"train={t_f.shape[0]}, val={v_f.shape[0]}, "
                f"cos[min={sim_min:.3f}, p05={sim_p05:.3f}, med={sim_med:.3f}, max={sim_max:.3f}], "
                f"raw_próg={raw_thresh:.3f} -> próg={thresh:.3f}"
            )
    else:
        prototypes = torch.zeros((len(fault_indices), 128), dtype=torch.float32)
        thresholds = torch.zeros(len(fault_indices), dtype=torch.float32)
        for i, f_idx in enumerate(fault_indices):
            t_f = train_feats[f_idx]
            v_f = val_feats[f_idx]
            cls_name = classes[f_idx] if f_idx < len(classes) else f"class_{f_idx}"
            if v_f.shape[0] == 0:
                print(f"  [WARNING] Brak próbek walidacyjnych dla klasy '{cls_name}' w kalibracji OOD — fallback na zbiór train!")
            if t_f.shape[0] > 0:
                t_norm = F.normalize(t_f, p=2, dim=1)
                centroid = F.normalize(t_norm.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
            else:
                centroid = torch.zeros(128, dtype=torch.float32)
            prototypes[i] = centroid

            eval_f = v_f if v_f.shape[0] > 0 else t_f
            if eval_f.shape[0] > 0 and centroid.abs().sum().item() > 0:
                eval_norm = F.normalize(eval_f, p=2, dim=1)
                sims = torch.matmul(eval_norm, centroid)
                sim_min = float(sims.min().item())
                sim_p05 = float(torch.quantile(sims, q).item())
                sim_med = float(sims.median().item())
                sim_max = float(sims.max().item())
                raw_thresh = sim_p05 - float(margin_offset)
                thresh = max(threshold_min, min(threshold_max, raw_thresh))
            else:
                sim_min = sim_p05 = sim_med = sim_max = raw_thresh = float(threshold_min)
                thresh = threshold_min
            thresholds[i] = thresh
            val_sim_stats[cls_name] = {
                "min": sim_min,
                "p05": sim_p05,
                "median": sim_med,
                "max": sim_max,
                "raw_threshold": raw_thresh,
                "threshold": thresh,
            }
            print(
                f"  - Prototyp {cls_name:12s}: "
                f"train={t_f.shape[0]}, val={v_f.shape[0]}, "
                f"cos[min={sim_min:.3f}, p05={sim_p05:.3f}, med={sim_med:.3f}, max={sim_max:.3f}], "
                f"raw_próg={raw_thresh:.3f} -> próg={thresh:.3f}"
            )

    if prototypes.abs().sum().item() > 0:
        model.set_fault_prototypes(
            prototypes.to(resolved_device),
            thresholds.to(resolved_device),
            gamma=gamma,
            fault_class_indices=fault_indices,
            normal_class_index=normal_idx,
        )

    bias_stats: Optional[Dict[str, float]] = None
    if target_val_fpr is not None and 0 <= normal_idx < len(classes):
        bias_stats = calibrate_normal_logit_bias(
            model=model,
            val_loader=val_clean_loader,
            normal_idx=normal_idx,
            fault_prob_threshold=0.70,
            target_val_fpr=float(target_val_fpr),
            device=resolved_device,
            min_normal_recordings=min_bias_recordings,
        )

    if was_training:
        model.train()

    result: Dict[str, object] = {
        "prototypes": prototypes,
        "thresholds": thresholds,
        "gamma": float(gamma),
        "train_augment": False,
        "val_augment": val_clean_ds.augment,
        "val_sim_stats": val_sim_stats,
    }
    if bias_stats is not None:
        result["normal_logit_bias"] = float(bias_stats["normal_logit_bias"])
        result["val_bias_stats"] = bias_stats
    return result


def calibrate_normal_logit_bias(
    model: torch.nn.Module,
    val_loader: DataLoader,
    normal_idx: int = 2,
    fault_prob_threshold: float = 0.70,
    target_val_fpr: float = 0.09,
    max_bias: float = 8.0,
    step: float = 0.1,
    device: Optional[Union[str, torch.device]] = None,
    min_normal_recordings: int = 0,
    min_bias: float = -4.0,
) -> Dict[str, float]:
    """
    Kalibruje skalarny priorytet logitów klasy 'normal' (normal_logit_bias)
    wyłącznie na czystym zbiorze walidacyjnym (zero dostępu do test/holdout).
    Wybiera najmniejszy bias z siatki [min_bias, max_bias] spełniający
    val_fpr(P(fault) >= threshold) <= target_val_fpr. val_fpr to średnia z dysków (udział okien awarii na dysku,
    każdy dysk z równą wagą, jak w kryteriach CV); gdy loader nie zna plików, liczona po oknach
    (fpr_unit = "drive" / "window"; val_fpr_windows zawsze po oknach). Ujemny bias jest dozwolony (TODO 14): gdy model już
    spełnia cel FPR, ujemny bias odzyskuje czułość zamiast zatrzymywać się na 0.
    Gdy żaden bias nie spełnia celu, zwraca bias o najniższym val_fpr, ale z jawną flagą
    target_met=False (oraz at_grid_edge, gdy to krawędź siatki) i RuntimeWarning; przy sukcesie target_met=True.
    Audyt H1: przy mniej niż min_normal_recordings dyskach 'normal' w validate rzuca ValueError
    (bias v6 dopasowany do 6 nagrań nie przeniósł się na test). Jednostką jest dysk, nie nagranie.
    """
    if min_normal_recordings > 0:
        ds = val_loader.dataset
        n_rec = len(set(drive_keys_for_npy([p for p, y in zip(ds.file_paths, ds.labels) if int(y) == int(normal_idx)])))
        if n_rec < min_normal_recordings:
            raise ValueError(
                f"Za mało dysków 'normal' do kalibracji biasu: {n_rec} < {min_normal_recordings}. "
                f"Użyj kalibracji out-of-fold (scripts/cross_validate.py) albo --target-val-fpr 0."
            )
    from sklearn.metrics import f1_score

    if device is None:
        resolved_device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    else:
        resolved_device = torch.device(device)

    if hasattr(model, "use_open_set") and not bool(model.use_open_set.item()):
        # Audyt L6: forward() dodaje normal_logit_bias tylko w gałęzi Open-Set; bez niej bias nic by nie zmienił.
        warnings.warn(
            "calibrate_normal_logit_bias: use_open_set jest wyłączone, więc normal_logit_bias nie działa "
            "w forward(). Bias pozostaje 0 (włącz Open-Set przez set_fault_prototypes przed kalibracją).",
            RuntimeWarning,
            stacklevel=2,
        )
        if hasattr(model, "normal_logit_bias"):
            model.normal_logit_bias.fill_(0.0)
        return {
            "normal_logit_bias": 0.0,
            "val_fpr": None,
            "val_recall": None,
            "val_acc": None,
            "val_macro_f1": None,
            "skipped_open_set_disabled": True,
            "target_met": False,
            "at_grid_edge": False,
        }

    was_training = model.training
    model.eval()
    model.to(resolved_device)
    if hasattr(model, "normal_logit_bias"):
        model.normal_logit_bias.fill_(0.0)

    all_logits: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    with torch.no_grad():
        for x_b, y_b in val_loader:
            x_b = x_b.to(resolved_device, non_blocking=True)
            logits_b = model(x_b, return_logits=True).detach().cpu()
            all_logits.append(logits_b)
            all_targets.append(y_b.detach().cpu())

    if not any(int((t == int(normal_idx)).sum()) for t in all_targets):
        raise ValueError("calibrate_normal_logit_bias: brak okien 'normal' w validate, FPR jest nieokreślony "
                         "(użyj --target-val-fpr 0 albo kalibracji out-of-fold).")

    logits_np = torch.cat(all_logits, dim=0).numpy().astype(np.float64)
    targets_np = torch.cat(all_targets, dim=0).numpy().astype(np.int64)
    num_classes = int(logits_np.shape[1])
    label_ids = list(range(num_classes))

    normal_mask = targets_np == int(normal_idx)
    fault_mask = ~normal_mask

    # Dysk każdego okna 'normal'; tylko gdy kolejność okien z loadera odpowiada file_paths.
    drive_inv: Optional[np.ndarray] = None
    ds_paths = getattr(getattr(val_loader, "dataset", None), "file_paths", None)
    if ds_paths is not None and len(ds_paths) == len(targets_np):
        ds_labels = np.asarray([int(y) for y in val_loader.dataset.labels])
        if isinstance(getattr(val_loader, "sampler", None), SequentialSampler) and np.array_equal(ds_labels, targets_np):
            _, drive_inv = np.unique(drive_keys_for_npy([p for p, m in zip(ds_paths, normal_mask) if m]),
                                     return_inverse=True)
        else:
            warnings.warn("calibrate_normal_logit_bias: loader walidacyjny zmienia kolejność okien, FPR liczony po "
                          "oknach zamiast po dyskach.", RuntimeWarning, stacklevel=2)

    best_satisfying: Optional[Dict[str, float]] = None
    best_fallback: Optional[Dict[str, float]] = None

    if float(step) <= 0.0 or float(min_bias) > float(max_bias):
        raise ValueError(f"Zła siatka biasu: min_bias={min_bias}, max_bias={max_bias}, step={step}")
    grid = np.round(np.arange(float(min_bias), float(max_bias) + 1e-9, float(step)), 4)
    for b_val in grid:
        b = float(b_val)
        adj = logits_np.copy()
        if 0 <= int(normal_idx) < num_classes:
            adj[:, int(normal_idx)] += b
        adj_shift = adj - np.max(adj, axis=1, keepdims=True)
        exp_adj = np.exp(adj_shift)
        probs = exp_adj / np.sum(exp_adj, axis=1, keepdims=True)

        fault_p = 1.0 - probs[:, int(normal_idx)] if 0 <= int(normal_idx) < num_classes else np.zeros(len(targets_np))
        pred_fault = fault_p >= float(fault_prob_threshold)
        val_fpr_windows = float(np.mean(pred_fault[normal_mask])) if np.any(normal_mask) else 0.0
        val_fpr = val_fpr_windows
        if drive_inv is not None:
            val_fpr = float(np.mean(np.bincount(drive_inv, weights=pred_fault[normal_mask]) / np.bincount(drive_inv)))
        val_rec = float(np.mean(pred_fault[fault_mask])) if np.any(fault_mask) else 0.0

        preds_cls = np.argmax(probs, axis=1)
        val_acc = float(np.mean(preds_cls == targets_np))
        val_macro_f1 = float(f1_score(targets_np, preds_cls, labels=label_ids, average="macro", zero_division=0))

        metrics = {
            "normal_logit_bias": b,
            "val_fpr": val_fpr,
            "val_fpr_windows": val_fpr_windows,
            "fpr_unit": "window" if drive_inv is None else "drive",
            "val_recall": val_rec,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
        }
        if best_fallback is None or val_fpr < best_fallback["val_fpr"] - 1e-9:
            best_fallback = metrics
        if val_fpr <= float(target_val_fpr) + 1e-9:
            best_satisfying = metrics
            break

    chosen = dict(best_satisfying if best_satisfying is not None else best_fallback)
    chosen["target_met"] = best_satisfying is not None
    chosen["at_grid_edge"] = bool(
        abs(chosen["normal_logit_bias"] - float(grid[0])) < 1e-9
        or abs(chosen["normal_logit_bias"] - float(grid[-1])) < 1e-9
    )
    if not chosen["target_met"]:
        warnings.warn(
            f"calibrate_normal_logit_bias: żaden bias w [{float(grid[0]):.2f}, {float(grid[-1]):.2f}] nie spełnia "
            f"val_fpr <= {float(target_val_fpr):.2%}; zwracam bias={chosen['normal_logit_bias']:.2f} "
            f"o najniższym val_fpr={chosen['val_fpr']:.2%} (target_met=False"
            f"{', krawędź siatki' if chosen['at_grid_edge'] else ''}).",
            RuntimeWarning,
            stacklevel=2,
        )

    if hasattr(model, "normal_logit_bias"):
        model.normal_logit_bias.fill_(float(chosen["normal_logit_bias"]))

    if was_training:
        model.train()

    print(
        f"  - Kalibracja normal_logit_bias={chosen['normal_logit_bias']:.2f} (cel val_fpr<={target_val_fpr:.2%}): "
        f"val_fpr={chosen['val_fpr']:.2%}, val_rec={chosen['val_recall']:.2%}, "
        f"val_acc={chosen['val_acc']:.4f}, val_macro_f1={chosen['val_macro_f1']:.4f}"
    )
    return chosen


if __name__ == "__main__":
    ds_dir = resolve_dataset_dir()
    print(f"Lokalizacja dataset_encoded: {ds_dir}")
    train_loader, val_loader, test_loader, classes, weights = create_pytorch_dataloaders(ds_dir, batch_size=16)
    print(f"Klasy: {classes}")
    print(f"Wagi klas: {weights}")
    print(f"Batch treningowy: {len(train_loader)} paczek, walidacyjny: {len(val_loader)}, testowy: {len(test_loader)}")
    x, y = next(iter(train_loader))
    print(f"Przykładowy batch wejściowy: {x.shape}, etykiety: {y.shape}")
