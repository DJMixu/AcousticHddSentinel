"""
HDD Acoustic Fault Detection - 2D CNN Model Architecture (Pure PyTorch)
Single Source of Truth: ADR-001 & AGENTS.md

Moduł definiujący architekturę sieci 2D CNN w PyTorch przystosowaną
do przetwarzania 3-kanałowych reprezentacji czasowo-częstotliwościowych [Log-Mel, Delta, Delta-Delta]
wycinków audio dysków HDD.
Obsługuje tensory (128, 259, 3) oraz (3, 128, 259).
"""

from typing import Tuple, Optional, Union, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Stałe DSP / wejściowe zgodne z ADR-001
INPUT_SHAPE: Tuple[int, int, int] = (128, 259, 3)       # Channel-Last (H, W, C) - format dyskowy .npy
INPUT_SHAPE_PT: Tuple[int, int, int] = (3, 128, 259)    # Channel-First (C, H, W) - format wewnętrzny PyTorch
DEFAULT_NUM_CLASSES: int = 4                            # np. clicking, beeping, scratching, normal


class AcousticHddSentinelCNN(nn.Module):
    """
    Model 2D CNN w PyTorch dedykowany do akustycznej detekcji i klasyfikacji uszkodzeń HDD.
    Architektura oparta na 4 blokach konwolucyjnych z Batch Normalization (eps=1e-3),
    warstwami poolingowymi oraz Global Average Pooling, co zapobiega przeuczeniu
    (overfitting) na małych i średnich zbiorach akustycznych, zachowując wysoką
    czułość na impulsowe transjenty (kanał Delta) oraz wąskopasmowe piski (Log-Mel).
    """

    def __init__(
        self,
        num_classes: int = DEFAULT_NUM_CLASSES,
        dropout_rate: float = 0.3,
        input_shape: Tuple[int, int, int] = INPUT_SHAPE_PT,
        use_smpc_head: bool = False,
        smpc_subcenters: int = 3,
        smpc_scale: float = 16.0
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.input_shape = input_shape
        self.smpc_subcenters = int(smpc_subcenters)

        # =========================================================================
        # BLOK 1: Niskopoziomowa ekstrakcja cech widmowych i transjentów
        # Wejście: (B, 3, 128, 259) -> Wyjście po poolingu: (B, 32, 64, 129)
        # =========================================================================
        self.conv1_1 = nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(32, eps=1e-3, momentum=0.1)
        self.relu1_1 = nn.ReLU(inplace=False)

        self.conv1_2 = nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False)
        self.bn1_2 = nn.BatchNorm2d(32, eps=1e-3, momentum=0.1)
        self.relu1_2 = nn.ReLU(inplace=False)

        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.s_dropout1 = nn.Dropout2d(p=dropout_rate * 0.5)

        # =========================================================================
        # BLOK 2: Średniopoziomowe wzorce czasowo-częstotliwościowe (klikanie głowicy)
        # Wejście: (B, 32, 64, 129) -> Wyjście po poolingu: (B, 64, 32, 64)
        # =========================================================================
        self.conv2_1 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn2_1 = nn.BatchNorm2d(64, eps=1e-3, momentum=0.1)
        self.relu2_1 = nn.ReLU(inplace=False)

        self.conv2_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.bn2_2 = nn.BatchNorm2d(64, eps=1e-3, momentum=0.1)
        self.relu2_2 = nn.ReLU(inplace=False)

        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.s_dropout2 = nn.Dropout2d(p=dropout_rate * 0.75)

        # =========================================================================
        # BLOK 3: Wysokopoziomowa dynamika zmian (zatarte łożyska, rezonanse)
        # Wejście: (B, 64, 32, 64) -> Wyjście po poolingu: (B, 128, 16, 32)
        # =========================================================================
        self.conv3_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.bn3_1 = nn.BatchNorm2d(128, eps=1e-3, momentum=0.1)
        self.relu3_1 = nn.ReLU(inplace=False)

        self.conv3_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.bn3_2 = nn.BatchNorm2d(128, eps=1e-3, momentum=0.1)
        self.relu3_2 = nn.ReLU(inplace=False)

        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.s_dropout3 = nn.Dropout2d(p=dropout_rate)

        # =========================================================================
        # BLOK 4: Semantyczna reprezentacja akustyczna
        # Wejście: (B, 128, 16, 32) -> Wyjście po poolingu: (B, 256, 8, 16)
        # =========================================================================
        self.conv4_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False)
        self.bn4_1 = nn.BatchNorm2d(256, eps=1e-3, momentum=0.1)
        self.relu4_1 = nn.ReLU(inplace=False)

        self.conv4_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)
        self.bn4_2 = nn.BatchNorm2d(256, eps=1e-3, momentum=0.1)
        self.relu4_2 = nn.ReLU(inplace=False)

        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout4 = nn.Dropout(p=dropout_rate)

        # =========================================================================
        # AGREGACJA PRZESTRZENNO-CZASOWA (Global Average Pooling) -> (B, 256)
        # =========================================================================
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Gęsta warstwa projekcyjna (Dense Projection Layer)
        self.dense_features = nn.Linear(256, 128, bias=False)
        self.bn_dense = nn.BatchNorm1d(128, eps=1e-3, momentum=0.1)
        self.relu_dense = nn.ReLU(inplace=False)
        self.dense_dropout = nn.Dropout(p=dropout_rate)

        # =========================================================================
        # WARSTWA WYJŚCIOWA (Klasyfikator liniowy lub wbudowana głowica SMPC)
        # =========================================================================
        self.predictions = nn.Linear(128, num_classes)

        self.register_buffer("use_smpc_head", torch.tensor(bool(use_smpc_head), dtype=torch.bool))
        self.register_buffer("smpc_scale", torch.tensor(float(smpc_scale), dtype=torch.float32))
        if use_smpc_head:
            init_protos = torch.empty((num_classes, self.smpc_subcenters, 128), dtype=torch.float32)
            with torch.no_grad():
                total_protos = num_classes * self.smpc_subcenters
                if total_protos <= 128:
                    q, _ = torch.linalg.qr(torch.randn(128, total_protos))
                    init_protos = q.t().reshape(num_classes, self.smpc_subcenters, 128).contiguous()
                else:
                    for k in range(num_classes):
                        q, _ = torch.linalg.qr(torch.randn(128, self.smpc_subcenters))
                        init_protos[k] = q.t()
            self.smpc_prototypes = nn.Parameter(init_protos)
            for p in self.predictions.parameters():
                p.requires_grad = False
        else:
            self.register_buffer(
                "smpc_prototypes",
                torch.zeros((num_classes, self.smpc_subcenters, 128), dtype=torch.float32)
            )

        # =========================================================================
        # OOD PROTOTYPE REJECTION (Open-Set Recognition wewnątrz sieci)
        # Bufory dla znanych klas uszkodzeń: [beeping (0), clicking (1), scratching (3)]
        # =========================================================================
        self.register_buffer("use_open_set", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("fault_prototypes", torch.zeros((3, 128), dtype=torch.float32))
        self.register_buffer("fault_thresholds", torch.full((3,), 0.40, dtype=torch.float32))
        self.register_buffer("gamma", torch.tensor(12.0, dtype=torch.float32))
        self.register_buffer("fault_class_indices", torch.tensor([0, 1, 3], dtype=torch.long))
        self.register_buffer("normal_class_index", torch.tensor(2, dtype=torch.long))
        self.register_buffer("normal_logit_bias", torch.tensor(0.0, dtype=torch.float32))

    # Bufory opcjonalne, których mogą nie mieć checkpointy sprzed SMPC/OOD (np. ensemble_model_*.pt).
    _LEGACY_OPTIONAL_KEYS = (
        "use_smpc_head",
        "smpc_scale",
        "smpc_prototypes",
        "use_open_set",
        "fault_prototypes",
        "fault_thresholds",
        "gamma",
        "fault_class_indices",
        "normal_class_index",
        "normal_logit_bias",
    )

    def _set_smpc_mode(self, enabled: bool, proto_shape: torch.Size, device: torch.device) -> None:
        """Przełącza głowicę między SMPC (prototypy jako Parameter) a liniową (bufor zer, predictions trenowalne)."""
        if "smpc_prototypes" in self._parameters:
            del self._parameters["smpc_prototypes"]
        if "smpc_prototypes" in self._buffers:
            del self._buffers["smpc_prototypes"]
        zeros = torch.zeros(proto_shape, dtype=torch.float32, device=device)
        if enabled:
            self.smpc_prototypes = nn.Parameter(zeros, requires_grad=True)
        else:
            self.register_buffer("smpc_prototypes", zeros)
        for p in self.predictions.parameters():
            p.requires_grad = not enabled
        if len(proto_shape) == 3:
            self.smpc_subcenters = int(proto_shape[1])

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """
        Dopasowuje kształty fault_prototypes / smpc_prototypes i tryb głowicy (SMPC <-> liniowa) do checkpointu.
        Audyt L5:
        - bufory odtwarzane są na urządzeniu modelu (nie checkpointu), z dtype checkpointu;
        - checkpoint liniowy (use_smpc_head=False lub brak klucza = checkpoint sprzed SMPC) przełącza model SMPC
          w tryb liniowy (prototypy -> bufor zer, predictions odmrożone), zamiast zostawiać losowe prototypy;
        - brakujące klucze opcjonalne (checkpointy sprzed SMPC/OOD) są uzupełniane bieżącymi wartościami
          buforów modelu (dla świeżo zbudowanego modelu: domyślnymi), use_smpc_head wartością False,
          a smpc_prototypes zerami. To jedyne, celowe odstępstwo od strict=True.
        """
        use_smpc_key = prefix + "use_smpc_head"
        incoming_smpc = bool(state_dict[use_smpc_key].item()) if use_smpc_key in state_dict else False
        model_device = self.use_smpc_head.device

        def _realloc(name: str, src: torch.Tensor) -> None:
            self.register_buffer(name, torch.zeros(src.shape, dtype=src.dtype, device=model_device))

        proto_key = prefix + "fault_prototypes"
        if proto_key in state_dict and state_dict[proto_key].shape != self.fault_prototypes.shape:
            _realloc("fault_prototypes", state_dict[proto_key])

        thresh_key = prefix + "fault_thresholds"
        if thresh_key in state_dict and state_dict[thresh_key].shape != self.fault_thresholds.shape:
            _realloc("fault_thresholds", state_dict[thresh_key])

        fidx_key = prefix + "fault_class_indices"
        if fidx_key in state_dict and state_dict[fidx_key].shape != self.fault_class_indices.shape:
            _realloc("fault_class_indices", state_dict[fidx_key])

        smpc_proto_key = prefix + "smpc_prototypes"
        model_smpc = isinstance(self.smpc_prototypes, nn.Parameter)
        incoming_shape = (
            state_dict[smpc_proto_key].shape if smpc_proto_key in state_dict else self.smpc_prototypes.shape
        )
        if incoming_smpc != model_smpc or incoming_shape != self.smpc_prototypes.shape:
            self._set_smpc_mode(incoming_smpc, incoming_shape, model_device)

        # Kompatybilność wsteczna dla starszych checkpointów bez kluczy SMPC lub OOD
        filled = False
        for opt_name in self._LEGACY_OPTIONAL_KEYS:
            full_key = prefix + opt_name
            if full_key not in state_dict:
                if not filled:
                    state_dict = dict(state_dict)
                    filled = True
                if opt_name == "use_smpc_head":
                    state_dict[full_key] = torch.tensor(False, dtype=torch.bool)
                elif opt_name == "smpc_prototypes":
                    if incoming_smpc:
                        continue  # brak prototypów przy głowicy SMPC = błąd strict, nie zera
                    state_dict[full_key] = torch.zeros_like(self.smpc_prototypes.detach())
                else:
                    state_dict[full_key] = getattr(self, opt_name).detach().clone()

        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        msg = self._normal_bias_inconsistency_message()
        if msg is not None:
            error_msgs.append(msg)

    def _normal_bias_inconsistency_message(self) -> Optional[str]:
        """
        Spójność biasu (TODO 2026-12-21): forward() dodaje normal_logit_bias wyłącznie w gałęzi Open-Set (eval).
        Niezerowy bias przy use_open_set=False byłby po cichu ignorowany, więc to stan niespójny.
        Zwraca komunikat błędu albo None, gdy stan jest spójny.
        """
        bias = float(self.normal_logit_bias.item())
        if bias != 0.0 and not bool(self.use_open_set.item()):
            return (
                f"normal_logit_bias={bias:.4f} != 0 przy use_open_set=False: forward() stosuje bias tylko "
                "w gałęzi Open-Set, więc zostałby po cichu zignorowany. Włącz Open-Set (set_fault_prototypes) "
                "albo wyzeruj normal_logit_bias."
            )
        return None

    def check_normal_bias_consistency(self) -> None:
        """Rzuca ValueError, jeśli normal_logit_bias != 0 przy wyłączonym Open-Set."""
        msg = self._normal_bias_inconsistency_message()
        if msg is not None:
            raise ValueError(msg)

    @staticmethod
    def _normalize_input_layout(x: torch.Tensor) -> torch.Tensor:
        """Konwertuje tensor wejściowy do formatu Channel-First (B, 3, H, W)."""
        if x.ndim == 4:
            if x.shape[1] == 3 and x.shape[2] == 128 and x.shape[3] == 259:
                return x
            if x.shape[-1] == 3 and x.shape[1] != 3:
                return x.permute(0, 3, 1, 2)
            if x.shape[-1] == 3 and x.shape[1] == 128 and x.shape[2] == 259:
                return x.permute(0, 3, 1, 2)
            if x.shape[1] == 3:
                return x
            raise ValueError(f"Nieoczekiwany kształt tensora 4D: {tuple(x.shape)} (oczekiwano (B,3,128,259) lub (B,128,259,3))")
        if x.ndim == 3:
            if x.shape[0] == 3 and x.shape[-1] != 3:
                return x.unsqueeze(0)
            if x.shape[0] == 3 and x.shape[1] == 128 and x.shape[2] == 259:
                return x.unsqueeze(0)
            if x.shape[-1] == 3:
                return x.permute(2, 0, 1).unsqueeze(0)
            if x.shape[0] == 3:
                return x.unsqueeze(0)
        raise ValueError(f"Nieobsługiwany kształt tensora wejściowego: {tuple(x.shape)}")

    def _encode_backbone(self, x: torch.Tensor, apply_dropout: bool = True) -> torch.Tensor:
        """Wspólny ekstraktor cech 128-d dla forward() i extract_features()."""
        x = self._normalize_input_layout(x)
        # Audyt L10: (2, 259, 128, 3) albo (1, 3, 64, 100) nie mogą przejść cicho przez GAP.
        if x.ndim != 4 or tuple(x.shape[1:]) != INPUT_SHAPE_PT:
            raise ValueError(
                f"Nieoczekiwany kształt wejścia {tuple(x.shape)} po normalizacji układu "
                f"(oczekiwano (B, {INPUT_SHAPE_PT[0]}, {INPUT_SHAPE_PT[1]}, {INPUT_SHAPE_PT[2]}), ADR-001)"
            )

        # BLOK 1
        x = self.relu1_1(self.bn1_1(self.conv1_1(x)))
        x = self.relu1_2(self.bn1_2(self.conv1_2(x)))
        x = self.pool1(x)
        if apply_dropout:
            x = self.s_dropout1(x)

        # BLOK 2
        x = self.relu2_1(self.bn2_1(self.conv2_1(x)))
        x = self.relu2_2(self.bn2_2(self.conv2_2(x)))
        x = self.pool2(x)
        if apply_dropout:
            x = self.s_dropout2(x)

        # BLOK 3
        x = self.relu3_1(self.bn3_1(self.conv3_1(x)))
        x = self.relu3_2(self.bn3_2(self.conv3_2(x)))
        x = self.pool3(x)
        if apply_dropout:
            x = self.s_dropout3(x)

        # BLOK 4
        x = self.relu4_1(self.bn4_1(self.conv4_1(x)))
        x = self.relu4_2(self.bn4_2(self.conv4_2(x)))
        x = self.pool4(x)
        if apply_dropout:
            x = self.dropout4(x)

        # GAP & Dense projection
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.dense_features(x)
        x = self.bn_dense(x)
        if not bool(self.use_smpc_head.item()):
            x = self.relu_dense(x)
        return x

    def forward(
        self,
        x: torch.Tensor,
        return_logits: bool = False,
        return_cosines: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass sieci.
        Obsługuje w PyTorch tensory wejściowe (B, 3, 128, 259) oraz (B, 128, 259, 3).
        Uwaga: wyeksportowane modele ONNX/TorchScript przyjmują wyłącznie układ NCHW (B, 3, 128, 259).
        """
        use_smpc = bool(self.use_smpc_head.item())
        if return_cosines and not use_smpc:
            raise ValueError("return_cosines=True wymaga aktywnej głowicy SMPC (use_smpc_head=True).")

        dense_feat = self._encode_backbone(x, apply_dropout=True)
        feat = dense_feat if use_smpc else self.dense_dropout(dense_feat)

        # Klasyfikator (wbudowana głowica cosinusowa SMPC lub klasyczna warstwa liniowa)
        cos_sims: Optional[torch.Tensor] = None
        if use_smpc:
            cos_sims = self.compute_smpc_class_similarities(feat)
            if return_cosines:
                return cos_sims
            logits = cos_sims * self.smpc_scale
        else:
            logits = self.predictions(feat)

        # OOD Open-Set Rejection w fazie inferencji (działa również natywnie w ONNX!)
        if bool(self.use_open_set.item()) and not self.training:
            fault_idx_list = [int(i) for i in self.fault_class_indices.tolist()]
            reuse_smpc = False
            if (
                use_smpc
                and cos_sims is not None
                and self.fault_prototypes.ndim == 3
                and self.fault_prototypes.shape[0] == len(fault_idx_list)
                and self.fault_prototypes.shape[1:] == self.smpc_prototypes.shape[1:]
            ):
                p_fault = F.normalize(self.fault_prototypes, p=2, dim=-1)
                p_smpc = F.normalize(self.smpc_prototypes[fault_idx_list], p=2, dim=-1)
                if torch.allclose(p_fault, p_smpc, atol=1e-4):
                    reuse_smpc = True

            if reuse_smpc and cos_sims is not None:
                cos_sim = cos_sims[:, fault_idx_list]
            else:
                cos_sim = self.compute_smpc_cosine_similarities(dense_feat)

            # Bramka OOD Sigmoid + tłumienie logitów uszkodzeń (log(0.0001) = -9.21)
            gating = torch.sigmoid(self.gamma * (cos_sim - self.fault_thresholds))
            suppression = torch.log(gating + 1e-4)

            if self.num_classes == 4 and fault_idx_list == [0, 1, 3]:
                b_supp = suppression[:, 0:1]
                c_supp = suppression[:, 1:2]
                s_supp = suppression[:, 2:3]
                norm_bias_col = torch.zeros_like(b_supp) + self.normal_logit_bias
                full_suppression = torch.cat([b_supp, c_supp, norm_bias_col, s_supp], dim=1)
            else:
                full_suppression = torch.zeros_like(logits)
                for col, cls_idx in enumerate(fault_idx_list):
                    if 0 <= cls_idx < self.num_classes:
                        full_suppression[:, cls_idx] = suppression[:, col]
                norm_idx = int(self.normal_class_index.item())
                if 0 <= norm_idx < self.num_classes:
                    full_suppression[:, norm_idx] = full_suppression[:, norm_idx] + self.normal_logit_bias
            logits = logits + full_suppression
        elif not self.training:
            # Bias bez Open-Set nie jest stosowany: zamiast cicho go pominąć, zgłoś niespójność.
            self.check_normal_bias_consistency()

        if return_logits:
            return logits

        if self.num_classes == 1:
            return torch.sigmoid(logits)
        return F.softmax(logits, dim=-1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Zwraca wektor cech 128-d (penultimate layer) przed klasyfikatorem.
        """
        return self._encode_backbone(x, apply_dropout=False)

    def compute_smpc_class_similarities(self, z: torch.Tensor) -> torch.Tensor:
        """
        Oblicza maksymalne podobieństwo cosinusowe dla wszystkich K klas (4, M, 128)
        względem ich M sub-centrów (Option A: MatMul + view + ReduceMax bez einsum, ONNX-safe):
            cos theta_k = max_{m=1..M} (z_norm · W_{k,m})
        Zwraca tensor (B, num_classes) z wartościami w [-1, 1].
        """
        z_norm = F.normalize(z, p=2, dim=-1)
        k_cls, m_sub, dim = self.smpc_prototypes.shape
        p_norm = F.normalize(self.smpc_prototypes, p=2, dim=-1)
        p_flat = p_norm.view(k_cls * m_sub, dim)
        sims_flat = torch.matmul(z_norm, p_flat.t())
        sims = sims_flat.view(-1, k_cls, m_sub)
        cos_sim, _ = torch.max(sims, dim=-1)
        return cos_sim

    def compute_smpc_cosine_similarities(self, z: torch.Tensor) -> torch.Tensor:
        """
        Oblicza maksymalne podobieństwo cosinusowe dla każdej klasy uszkodzenia
        względem jej M sub-centrów (Option A: MatMul + view + ReduceMax bez einsum):
            cos theta_k = max_{m=1..M} (z · W_{k,m})
        Zwraca:
            (B, K) z wartościami w zakresie [-1, 1].
        """
        z_norm = F.normalize(z, p=2, dim=-1)
        if self.fault_prototypes.ndim == 3:
            K, M, D = self.fault_prototypes.shape
            p_norm = F.normalize(self.fault_prototypes, p=2, dim=-1)
            p_flat = p_norm.view(K * M, D)
            sims_flat = torch.matmul(z_norm, p_flat.t())
            sims = sims_flat.view(-1, K, M)
            cos_sim, _ = torch.max(sims, dim=-1)
            return cos_sim
        else:
            p_norm = F.normalize(self.fault_prototypes, p=2, dim=-1)
            return torch.matmul(z_norm, p_norm.t())

    def set_fault_prototypes(
        self,
        prototypes: torch.Tensor,
        thresholds: torch.Tensor,
        gamma: float = 12.0,
        fault_class_indices: Optional[List[int]] = None,
        normal_class_index: int = 2,
        normal_logit_bias: float = 0.0,
    ):
        """
        Inicjalizuje prototypy cech dla znanych klas uszkodzeń (domyślnie [0, 1, 3])
        oraz progi podobieństwa cosinusowego do odrzucania próbek Out-Of-Distribution (OOD).
        Transparentnie obsługuje zarówno prototypy unimodalne (K_f, 128), jak i wielomodalne SMPC (K_f, M, 128).
        """
        self.register_buffer("fault_prototypes", prototypes.detach().clone().float())
        self.register_buffer("fault_thresholds", thresholds.detach().clone().float())
        self.register_buffer("gamma", torch.tensor(gamma, dtype=torch.float32, device=prototypes.device))
        if fault_class_indices is not None:
            self.register_buffer(
                "fault_class_indices",
                torch.tensor(fault_class_indices, dtype=torch.long, device=prototypes.device),
            )
        self.register_buffer(
            "normal_class_index",
            torch.tensor(int(normal_class_index), dtype=torch.long, device=prototypes.device),
        )
        self.register_buffer(
            "normal_logit_bias",
            torch.tensor(float(normal_logit_bias), dtype=torch.float32, device=prototypes.device),
        )
        self.use_open_set.fill_(True)

    @torch.no_grad()
    def predict_proba(self, x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Pomocnicza metoda inferencyjna zwracająca prawdopodobieństwa (Softmax) jako np.ndarray.
        """
        was_training = self.training
        self.eval()

        device = next(self.parameters()).device
        if isinstance(x, np.ndarray):
            x_t = torch.from_numpy(x).float().to(device)
        else:
            x_t = x.to(device)

        probs = self.forward(x_t, return_logits=False)
        result = probs.detach().cpu().numpy()

        if was_training:
            self.train()
        return result

    @torch.no_grad()
    def predict(self, x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Zwraca indeksy klas z najwyższym prawdopodobieństwem (argmax).
        """
        probs = self.predict_proba(x)
        if self.num_classes == 1:
            return (probs > 0.5).astype(np.int64)
        return np.argmax(probs, axis=-1)


class FusedEnsemblePyTorch(nn.Module):
    """
    Komitet N modeli PyTorch z uśrednianiem Softmax (Soft Voting).
    Redukuje wariancję błędu i podnosi stabilność klasyfikacji na próbkach brzegowych.
    """
    def __init__(
        self,
        models: List[AcousticHddSentinelCNN],
        committee_normal_bias: Optional[float] = None,
        normal_class_index: Optional[int] = None,
    ):
        """
        committee_normal_bias = None: każdy członek stosuje własny normal_logit_bias (zachowanie historyczne).
        Liczba: biasy członków są pomijane, a jeden wspólny bias komitetu (np. dobrany cross-fit na
        surowych logitach członków, jak scripts/cv_analyze.probs_with_bias) dodawany jest do logitu
        'normal' każdego członka przed softmaxem i uśrednieniem. Atrybut nie jest buforem: nie trafia
        do state_dict, po wczytaniu komitet wraca do biasów członków, dopóki nie poda się go ponownie.
        """
        super().__init__()
        if not models:
            raise ValueError("FusedEnsemblePyTorch wymaga co najmniej jednego modelu.")
        self.models = nn.ModuleList(models)
        self.num_classes = models[0].num_classes
        if committee_normal_bias is not None and normal_class_index is None:
            raise ValueError("committee_normal_bias wymaga normal_class_index.")
        self.committee_normal_bias = committee_normal_bias
        self.normal_class_index = normal_class_index

    @staticmethod
    def _member_raw_logits(m: AcousticHddSentinelCNN, x: torch.Tensor) -> torch.Tensor:
        """Logity członka bez jego normal_logit_bias (bias działa tylko w eval z Open-Set)."""
        z = m(x, return_logits=True)
        bias = float(m.normal_logit_bias.item()) if hasattr(m, "normal_logit_bias") else 0.0
        if bias != 0.0 and not m.training and bool(m.use_open_set.item()):
            z = z.clone()
            z[:, int(m.normal_class_index.item())] -= bias
        return z

    def member_raw_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Surowe logity członków (N_modeli, B, C) z biasem 0: wejście do cross-fit biasu komitetu."""
        return torch.stack([self._member_raw_logits(m, x) for m in self.models], dim=0)

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:
        if self.committee_normal_bias is None:
            probs = [m(x, return_logits=False) for m in self.models]
        else:
            z = self.member_raw_logits(x).clone()
            z[:, :, self.normal_class_index] += float(self.committee_normal_bias)
            probs = [torch.softmax(zi, dim=-1) for zi in z]
        avg_prob = torch.stack(probs, dim=0).mean(dim=0)
        if return_logits:
            if self.num_classes == 1:
                p_clamped = torch.clamp(avg_prob, 1e-7, 1.0 - 1e-7)
                return torch.log(p_clamped / (1.0 - p_clamped))
            return torch.log(avg_prob + 1e-9)
        return avg_prob

    @torch.no_grad()
    def predict_proba(self, x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        if isinstance(x, np.ndarray):
            x_t = torch.from_numpy(x).float().to(device)
        else:
            x_t = x.to(device)
        probs = self.forward(x_t, return_logits=False)
        result = probs.detach().cpu().numpy()
        if was_training:
            self.train()
        return result

    @torch.no_grad()
    def predict(self, x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        probs = self.predict_proba(x)
        if self.num_classes == 1:
            return (probs > 0.5).astype(np.int64)
        return np.argmax(probs, axis=-1)


def build_hdd_cnn_model(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE_PT,
    num_classes: int = DEFAULT_NUM_CLASSES,
    dropout_rate: float = 0.3,
    use_smpc_head: bool = False,
    smpc_subcenters: int = 3,
    smpc_scale: float = 16.0,
) -> AcousticHddSentinelCNN:
    """
    Główna funkcja fabryczna tworząca model 2D CNN w PyTorch.
    """
    return AcousticHddSentinelCNN(
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        input_shape=input_shape,
        use_smpc_head=use_smpc_head,
        smpc_subcenters=smpc_subcenters,
        smpc_scale=smpc_scale,
    )


class TransferLearningMobileNetV2(nn.Module):
    """
    Model transfer learningu oparty na architekturze MobileNetV2 w PyTorch.
    """
    def __init__(
        self,
        num_classes: int = DEFAULT_NUM_CLASSES,
        pretrained: bool = False,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes
        try:
            import torchvision.models as tv_models
            weights = tv_models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            backbone = tv_models.mobilenet_v2(weights=weights)
        except Exception:
            import torchvision.models as tv_models
            backbone = tv_models.mobilenet_v2(pretrained=pretrained)

        self.features = backbone.features
        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bn_gap = nn.BatchNorm1d(1280, eps=1e-3, momentum=0.01)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dense = nn.Linear(1280, 128)
        self.relu = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:
        if x.ndim == 4 and x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2)
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.bn_gap(x)
        x = self.dropout1(x)
        x = self.relu(self.dense(x))
        x = self.dropout2(x)
        logits = self.classifier(x)
        if return_logits:
            return logits
        return F.softmax(logits, dim=-1)


def build_transfer_learning_model(
    backbone_name: str = "mobilenetv2",
    num_classes: int = DEFAULT_NUM_CLASSES,
    pretrained: bool = False,
    freeze_backbone: bool = True,
    dropout_rate: float = 0.3,
) -> nn.Module:
    """
    Tworzy model transfer learningu w PyTorch.
    """
    if backbone_name.lower() == "mobilenetv2":
        return TransferLearningMobileNetV2(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout_rate=dropout_rate
        )
    raise ValueError(f"Nieobsługiwany szkielet: {backbone_name}. Wybierz: mobilenetv2.")


if __name__ == "__main__":
    print("=" * 70)
    print("AKUSTYCZNA DETEKCJA AWARII HDD - ARCHITEKTURA 2D CNN (PyTorch)")
    print("=" * 70)
    model = build_hdd_cnn_model(num_classes=4)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Liczba parametrów: {total_params:,}")
    dummy = torch.randn(2, 3, 128, 259)
    out = model(dummy)
    print(f"Wyjście Forward pass: {out.shape}")
    print("[OK] Model PyTorch działa poprawnie.")
