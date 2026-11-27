import copy
import gc
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# --- small-text ---
from small_text import BreakingTies, PoolBasedActiveLearner

try:
    from small_text.integrations.transformers.datasets import TransformersDataset
except ImportError:  # je nach small-text-Version auch top-level exportiert
    from small_text import TransformersDataset

try:
    from small_text.classifiers.classification import Classifier
except ImportError:
    from small_text import Classifier

try:
    from small_text.base import LABEL_UNLABELED
except ImportError:
    from small_text import LABEL_UNLABELED


# --- KONSTANTEN ---
MODEL_PATH = "jinaai/jina-embeddings-v3"
BATCH_SIZE_TO_LABEL = 15  # Wie viele Protokolle sollen pro Runde definiert werden?
METRICS_FILE = "metrics_history.csv"
TEST_DATA_FILE = "test_dataset.csv"  # Externe Datei für die Testdaten
LABELS_CSV_FILE = "random_labeling.csv"  # In dieser Datei wird gesucht, ob die Anforderung bereits gelabelt wurde.
MAX_SEQ_LENGTH = 128  # Maximale Tokenlänge für Training/Inferenz

MAX_EPOCHS = 120
PATIENCE = 6
VAL_SIZE = 0.2


class JinaBackbone(nn.Module):
    """Reines PyTorch-Modell: Jina-Embeddings + linearer Klassifikations-Kopf."""

    def __init__(self, model_path, num_labels):
        super().__init__()
        # Basis-Modell ohne den SequenceClassification-Hut laden
        self.jina = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        # Jina-embeddings-v3 gibt Vektoren der Länge 1024 aus
        self.classifier = nn.Linear(1024, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.jina(input_ids=input_ids, attention_mask=attention_mask)

        # CLS-Token extrahieren: (Batch, Token-Index 0, Hidden States)
        cls_output = outputs.last_hidden_state[:, 0, :].float()

        # Durch den linearen Layer für die Klassifikation leiten
        logits = self.classifier(cls_output)

        # Dummy-Objekt erstellen, damit Hugging Face Syntax (outputs.logits) funktioniert
        class SimpleOutput:
            pass

        out = SimpleOutput()
        out.logits = logits
        return out


class JinaSmallTextClassifier(Classifier):


    def __init__(self, model_path, num_classes, max_epochs=120, patience=6,
                 val_size=0.2, lr=5e-4, train_batch_size=8,
                 predict_batch_size=512, device=None, random_state=42):
        self.model_path = model_path
        self.num_classes = num_classes
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_size = val_size
        self.lr = lr
        self.train_batch_size = train_batch_size
        self.predict_batch_size = predict_batch_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.random_state = random_state
        self.model = None

    @staticmethod
    def _squeeze(t):
        return t.squeeze(0) if t.dim() > 1 else t

    def _dataset_to_items(self, dataset, labels=None):

        ys = labels if labels is not None else dataset.y
        items = []
        if hasattr(dataset, "data"):
            for (ids, mask, _stored_label), y in zip(dataset.data, ys):
                items.append((self._squeeze(ids), self._squeeze(mask), int(y)))
        else:
            for x_item, y in zip(dataset.x, ys):
                if isinstance(x_item, dict):
                    ids, mask = x_item["input_ids"], x_item["attention_mask"]
                else:
                    ids, mask = x_item[0], x_item[1]
                items.append((self._squeeze(ids), self._squeeze(mask), int(y)))
        return items

    @staticmethod
    def _collate(batch):
        ids_list, mask_list, label_list = zip(*batch)
        input_ids = pad_sequence(list(ids_list), batch_first=True, padding_value=0)
        attention_mask = pad_sequence(list(mask_list), batch_first=True, padding_value=0)
        labels = torch.tensor(label_list, dtype=torch.long)
        return input_ids, attention_mask, labels

    def fit(self, train_set, weights=None):
        # Pro Runde wird - wie im Original - ein frisches Modell von Grund auf trainiert.
        self.model = JinaBackbone(self.model_path, self.num_classes).to(self.device)
        optimizer = AdamW(self.model.parameters(), lr=self.lr)

        y_all = np.asarray(train_set.y)
        items = self._dataset_to_items(train_set)

        # NEU: 80/20 Train/Val-Split für Early Stopping (stratifiziert mit Fallback)
        indices = np.arange(len(items))
        try:
            train_idx, val_idx = train_test_split(
                indices, test_size=self.val_size, stratify=y_all, random_state=self.random_state
            )
        except ValueError:
            train_idx, val_idx = train_test_split(
                indices, test_size=self.val_size, random_state=self.random_state
            )

        train_items = [items[i] for i in train_idx]
        val_items = [items[i] for i in val_idx]
        y_train = y_all[train_idx]

        print(f"      Train-Samples: {len(train_items)} | Val-Samples: {len(val_items)}")

        train_loader = DataLoader(
            train_items, batch_size=self.train_batch_size, shuffle=True,
            collate_fn=self._collate
        )
        val_loader = DataLoader(
            val_items, batch_size=self.train_batch_size, shuffle=False,
            collate_fn=self._collate
        )

        # Class Weights auf Basis des Trainingssplits berechnen
        label_counts = pd.Series(y_train).value_counts()
        counts_per_class = np.array(
            [label_counts.get(c, 0) for c in range(self.num_classes)], dtype=np.float64
        )
        counts_per_class[counts_per_class == 0] = 1.0  # Division durch 0 vermeiden
        class_weights = torch.tensor(1.0 / counts_per_class, dtype=torch.float32).to(self.device)
        loss_func = nn.CrossEntropyLoss(weight=class_weights)

        # NEU: Early Stopping Setup auf Basis des Validation Losses
        best_val_loss = float("inf")
        patience_counter = 0
        best_model_state = copy.deepcopy(self.model.state_dict())

        for epoch in range(self.max_epochs):
            # Training Phase
            self.model.train()
            all_preds_train, all_labels_train = [], []
            train_loss = 0.0
            for input_ids, attention_mask, labels in train_loader:
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(input_ids, attention_mask=attention_mask)

                loss = loss_func(outputs.logits, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                preds = outputs.logits.argmax(dim=1).cpu().numpy()
                all_preds_train.extend(preds)
                all_labels_train.extend(labels.cpu().numpy())

            train_acc = accuracy_score(all_labels_train, all_preds_train)
            avg_train_loss = train_loss / len(train_loader)

            # NEU: Validierungs Phase für Early Stopping
            self.model.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                for input_ids, attention_mask, labels in val_loader:
                    input_ids = input_ids.to(self.device)
                    attention_mask = attention_mask.to(self.device)
                    labels = labels.to(self.device)

                    outputs = self.model(input_ids, attention_mask=attention_mask)
                    loss = loss_func(outputs.logits, labels)
                    total_val_loss += loss.item()

            avg_val_loss = total_val_loss / len(val_loader)
            print(
                f"Epoche {epoch + 1}/{self.max_epochs} - Train Loss: {avg_train_loss:.4f} "
                f"| Val Loss: {avg_val_loss:.4f} | Train Acc: {train_acc:.4f}"
            )

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_model_state = copy.deepcopy(self.model.state_dict())
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                print(
                    f"      [Early Stopping] Ausgelöst nach Epoche {epoch + 1} "
                    f"(Best Val Loss: {best_val_loss:.4f})"
                )
                break

        # Besten Zustand zurück ins Modell laden
        self.model.load_state_dict(best_model_state)
        return self

    def predict_proba(self, data_set, multi_label_threshold=0.5, **kwargs):
        self.model.eval()
        # Platzhalter-Labels, da für die Inferenz keine echten Labels benötigt werden
        items = self._dataset_to_items(data_set, labels=[0] * len(data_set.x))
        loader = DataLoader(items, batch_size=self.predict_batch_size, shuffle=False,
                            collate_fn=self._collate)

        all_probabilities = []
        with torch.no_grad():
            for input_ids, attention_mask, _ in tqdm(loader, desc="Analysiere Daten", unit="Batch"):
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                outputs = self.model(input_ids, attention_mask=attention_mask)
                probabilities = F.softmax(outputs.logits, dim=1)
                all_probabilities.extend(probabilities.cpu().numpy())

        return np.asarray(all_probabilities)

    def predict(self, data_set, return_proba=False, multi_label_threshold=0.5, **kwargs):
        probas = self.predict_proba(data_set)
        preds = probas.argmax(axis=1).astype(np.uint)
        if return_proba:
            return preds, probas
        return preds


class JinaSmallTextClassifierFactory:
    """Factory für JinaSmallTextClassifier, kompatibel zur von small-text
    erwarteten Factory-Schnittstelle."""

    def __init__(self, model_path, num_classes, kwargs=None):
        self.model_path = model_path
        self.num_classes = num_classes
        self.kwargs = kwargs or {}

    def new(self):
        return JinaSmallTextClassifier(self.model_path, self.num_classes, **self.kwargs)


def split_at_second_space(s):
    parts = s.split(" ", 2)
    if len(parts) < 3:
        return parts[0], parts[1] if len(parts) > 1 else ""
    return parts[0] + " " + parts[1], parts[2]


Auswahl_Protokolle = [
    "Abdomen Staging mit KM", "Abdomen Staging nativ", "MRCP", "Leber Standard", "Niere Tumor", "Becken Tumor",
    "Becken nativ", "Nebenniere", "Harnblase", "Sellink", "Rektum", "Defäkographie", "Transplantatniere",
    "Becken Ovarien/Adnextumor", "Becken Endometriose", "Becken Endometriumkarzinom/Myome",
    "Becken Fistel", "Becken Zervixkarzinom", "Becken Vaginalkarzinom", "Becken Vulvakarzinom", "Becken Analkarzinom",
    "Nieren nativ"
]


while True:
    files = os.listdir('.')
    # Finde die aktuelle Runden-Nummer
    zahlen = []
    for datei in files:
        if datei.startswith("Runde_") and datei.endswith(".csv"):
            try:
                num = int(datei.replace("Runde_", "").replace(".csv", ""))
                zahlen.append(num)
            except ValueError:
                continue

    runde = max(zahlen) if zahlen else None
    if runde is None:
        print("Keine Runden-Datei gefunden.")
        break

    df = pd.read_csv(f"Runde_{runde}.csv")

    mask = ~((df["Protokoll"] == "Prostata Standarddiagnostik") | (df["Eingabe"].str.startswith("MR Prostata", na=False)))
    df = df[mask].reset_index(drop=True)

    # --- EXTERNE LABELS LADEN ---
    known_labels_dict = {}
    if os.path.exists(LABELS_CSV_FILE):
        df_labels_ext = pd.read_csv(LABELS_CSV_FILE)
        df_labels_ext = df_labels_ext.dropna(subset=["Eingabe", "Protokoll"])
        known_labels_dict = dict(zip(df_labels_ext["Eingabe"], df_labels_ext["Protokoll"]))
    else:
        print(f"Hinweis: '{LABELS_CSV_FILE}' nicht gefunden. Starte ohne Auto-Labeling.")

    # --- TRAININGS- UND POOLDATEN ---
    df_labeled = df[df["Protokoll"].notna()].copy()
    df_labeled = df_labeled.loc[~df_labeled['Protokoll'].str.startswith("XXX")]

    df_unlabeled = df[df["Protokoll"].isna()].copy()

    num_labeled = len(df_labeled)

    print(f"Labeling mittels Active Learning (small-text), Runde {runde + 1}")
    print(f"Pro Runde werden {BATCH_SIZE_TO_LABEL} Protokolle vorgeschlagen.")
    print(f"Bisher wurden {num_labeled - 22} Protokolle mittels Active Learning definiert.")

    # Labels in IDs umwandeln (auf Basis der Trainingsdaten)
    consensus_labels = df_labeled.copy()
    consensus_labels['category_id'] = consensus_labels['Protokoll'].factorize()[0]
    category_id_df = consensus_labels[['Protokoll', 'category_id']].drop_duplicates().sort_values('category_id')

    id_to_category = dict(category_id_df[['category_id', 'Protokoll']].values)
    category_to_id = dict(category_id_df[['Protokoll', 'category_id']].values)

    # --- TESTDATEN LADEN ---
    if os.path.exists(TEST_DATA_FILE):
        df_test_raw = pd.read_csv(TEST_DATA_FILE)

        # Prostata-Fälle direkt nach dem Einlesen herausfiltern
        mask = ~((df_test_raw["Protokoll"] == "Prostata Standarddiagnostik") | (df_test_raw["Eingabe"].str.startswith("MR Prostata", na=False)))
        df_test_raw = df_test_raw[mask]

        # Nur Testdaten behalten, deren Label das Modell im Training schon kennt
        df_test = df_test_raw[df_test_raw['Protokoll'].isin(category_to_id.keys())].copy()
        df_test['category_id'] = df_test['Protokoll'].map(category_to_id)

        X_test = df_test['Eingabe'].tolist() if not df_test.empty else []
        y_test = df_test['category_id'].values if not df_test.empty else []
    else:
        print(f"WARNUNG: Testdatei '{TEST_DATA_FILE}' nicht gefunden!")
        X_test, y_test = [], []

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    num_labels = len(category_to_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- small-text: Dataset & Active Learner für die gesamte Runde aufbauen ---
    all_texts = df['Eingabe'].tolist()
    all_labels = np.full(len(df), LABEL_UNLABELED, dtype=int)
    labeled_positions = consensus_labels.index.to_numpy()
    y_labeled = consensus_labels['category_id'].values.astype(int)
    all_labels[labeled_positions] = y_labeled

    dataset_all = TransformersDataset.from_arrays(
        all_texts, all_labels, tokenizer,
        target_labels=np.arange(num_labels), max_length=MAX_SEQ_LENGTH
    )

    clf_factory = JinaSmallTextClassifierFactory(
        MODEL_PATH, num_labels,
        kwargs={
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "val_size": VAL_SIZE,
            "lr": 5e-4,
            "train_batch_size": 8,
            "predict_batch_size": 512,
            "device": device
        }
    )
    query_strategy = BreakingTies()

    active_learner = PoolBasedActiveLearner(clf_factory, query_strategy, dataset_all)

    print(
        f"\nDas Modell wird an allen gelabelten Datensätzen ({num_labeled} Samples, "
        f"Train/Val-Split {int((1 - VAL_SIZE) * 100)}/{int(VAL_SIZE * 100)}) "
        f"für max. {MAX_EPOCHS} Epochen (Patience={PATIENCE}) trainiert..."
    )
    active_learner.initialize_data(labeled_positions, y_labeled)
    trained_clf = active_learner.classifier

    # --- EVALUIERUNG AUF TESTDATEN UND PLOTTING ---
    if len(X_test) > 0:
        print(f"\nStarte Evaluierung auf {len(X_test)} Test-Datensätzen...")
        test_dataset = TransformersDataset.from_arrays(
            X_test, np.asarray(y_test, dtype=int), tokenizer,
            target_labels=np.arange(num_labels), max_length=MAX_SEQ_LENGTH
        )

        all_preds_test = trained_clf.predict(test_dataset)
        all_labels_test = np.asarray(y_test)

        test_acc = accuracy_score(all_labels_test, all_preds_test)
        test_bacc = balanced_accuracy_score(all_labels_test, all_preds_test)
        test_f1 = f1_score(all_labels_test, all_preds_test, average='weighted')

        print("=== EVALUIERUNGS-ERGEBNISSE ===")
        print(f"Accuracy:          {test_acc:.4f}")
        print(f"Balanced Accuracy: {test_bacc:.4f}")
        print(f"F1-Score (gew.):   {test_f1:.4f}")
        print("===============================\n")

        # Ergebnisse in CSV speichern
        new_metrics = pd.DataFrame({
            "Runde": [runde + 1],
            "Samples": [num_labeled],
            "Accuracy": [test_acc],
            "Balanced_Accuracy": [test_bacc],
            "F1_Score": [test_f1]
        })

        if os.path.exists(METRICS_FILE):
            history_df = pd.read_csv(METRICS_FILE)
            history_df = history_df[history_df["Runde"] != (runde + 1)]
            history_df = pd.concat([history_df, new_metrics], ignore_index=True)
        else:
            history_df = new_metrics

        history_df.to_csv(METRICS_FILE, index=False)

        # Plot erzeugen
        plt.clf()
        plt.plot(history_df["Runde"], history_df["Accuracy"], marker='o', label="Accuracy")
        plt.plot(history_df["Runde"], history_df["Balanced_Accuracy"], marker='s', label="Balanced Acc.")
        plt.plot(history_df["Runde"], history_df["F1_Score"], marker='^', label="F1-Score")

        plt.xlabel("Runde")
        plt.ylabel("Score")
        plt.title("Active Learning Fortschritt")
        plt.legend(loc="lower right")
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(history_df["Runde"])

        plt.savefig("learning_curve.png", bbox_inches='tight')
        print("-> Ein aktualisierter Plot wurde als 'learning_curve.png' gespeichert.\n")

    else:
        print("\nKeine auswertbaren Testdaten gefunden. Überspringe Evaluierung und Plotting.\n")

    print(f"Mittels Active Learning (small-text) wird nun geprüft, welche der "
          f"{len(df_unlabeled)} ungelabelten Datensätze am stärksten profitieren.")

    # --- ACTIVE-LEARNING-QUERY ÜBER small-text ---
    if len(df_unlabeled) == 0:
        print("Keine ungelabelten Daten mehr vorhanden! Das Active Learning ist abgeschlossen.")
        break

    num_to_query = min(BATCH_SIZE_TO_LABEL + 50, len(df_unlabeled))
    to_label_positions = active_learner.query(num_samples=num_to_query)

    pool_dataset_ordered = dataset_all[to_label_positions]
    pred_probs_ordered = trained_clf.predict_proba(pool_dataset_ordered)

    probs_sorted = np.sort(pred_probs_ordered, axis=1)
    margins = probs_sorted[:, -1] - probs_sorted[:, -2]

    sorted_batch_idx = np.argsort(margins)

    to_label_positions = to_label_positions[sorted_batch_idx]
    pred_probs_ordered = pred_probs_ordered[sorted_batch_idx]

    os.system('cls' if os.name == 'nt' else 'clear')
    print('\033c', end='', flush=True)

    i = 0
    extrarunde = 0
    while i < (BATCH_SIZE_TO_LABEL + extrarunde) and i < len(to_label_positions):
        original_df_idx = int(to_label_positions[i])
        text_to_label = df.loc[original_df_idx, "Eingabe"]

        if text_to_label in known_labels_dict:
            auto_auswahl = known_labels_dict[text_to_label]

            print(f"Auto-Labeling aktiv für: {text_to_label[:50]}...")
            print(f"-> Übernehme Label aus Labels.csv: {auto_auswahl}\n")

            if auto_auswahl.startswith("XXX"):
                extrarunde += 1

            df.loc[original_df_idx, "Protokoll"] = auto_auswahl
            i += 1
            continue

        Untersuchungsbereich, Anforderung = split_at_second_space(text_to_label)
        predicted_class_id = int(np.argmax(pred_probs_ordered[i]))
        predicted_protocol = id_to_category.get(predicted_class_id, "Unbekannt")

        print("\033[1m" + Untersuchungsbereich + "\033[0m\n")
        print(Anforderung + "\n")
        print("===========================================================================================================\n")

        print("0: manuelle Eingabe (Untersuchung wird vom Active Learning ausgeschlossen)")

        for idx, proto in enumerate(Auswahl_Protokolle):
            print(f"{idx + 1}: {proto}")

        exit_loop = False
        max_auswahl = len(Auswahl_Protokolle)

        while not exit_loop:
            auswahl = input("Auswahl: ")

            if not auswahl.isdigit() or int(auswahl) > max_auswahl or int(auswahl) < 0:
                print(f"Bitte eine ganze Zahl zwischen 0 und {max_auswahl} eingeben.")
            else:
                exit_loop = True
                if auswahl == "0":
                    print("Manuelle Programmeingabe:")
                    auswahl = "XXX" + input("Protokollname eingeben: ")
                    extrarunde += 1

        os.system('cls' if os.name == 'nt' else 'clear')
        print('\033c', end='', flush=True)

        if not auswahl.startswith("XXX"):
            auswahl = Auswahl_Protokolle[int(auswahl) - 1]

        df.loc[original_df_idx, "Protokoll"] = auswahl
        i += 1

    df.to_csv(f"Runde_{runde + 1}.csv", index=False)

    os.system('cls' if os.name == 'nt' else 'clear')
    print('\033c', end='', flush=True)

    print("Die Runde ist nun abgeschlossen und der Fortschritt wurde gespeichert.")
    print("Du kannst mit 'Enter' die nächste Runde starten oder das Skript jetzt beenden (Strg+C).")

    del active_learner, clf_factory, dataset_all, trained_clf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    input()