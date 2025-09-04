import pandas as pd
import numpy as np
import logging
from urllib.parse import urlparse
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, roc_auc_score, roc_curve, \
    make_scorer, precision_recall_curve
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import shap
import os
import warnings
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, pipeline
import torch
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import joblib
from huggingface_hub import login
import time

# Suppress warnings
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class InsiderDetectionPipeline:
    def __init__(self, file_path, use_llm_explanations=False, llm_model_name="mistralai/Mistral-7B-v0.1",
                 max_fpr=0.1, batch_size=16):
        self.file_path = file_path
        self.df = None
        self.model = None
        self.X_test = None
        self.y_test = None
        self.y_pred = None
        self.metrics = None
        self.features = None
        self.use_llm_explanations = use_llm_explanations
        self.llm_model_name = llm_model_name
        self.llm_generator = None
        self.max_fpr = max_fpr
        self.batch_size = batch_size

        if self.use_llm_explanations:
            self._load_llm_model()

    def _load_llm_model(self):
        """Load the generative LLM model for explanations"""
        logging.info(f"Loading generative LLM model: {self.llm_model_name}")
        try:
            # Authenticate with Hugging Face
            hf_token = os.getenv("HF_TOKEN")
            if not hf_token:
                logging.error("Hugging Face token not found. Set HF_TOKEN environment variable.")
                self.use_llm_explanations = False
                return
            login(token=hf_token)

            # Check GPU memory
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                if gpu_memory < 14:
                    logging.warning(f"Insufficient GPU memory ({gpu_memory:.1f}GB). Disabling LLM.")
                    self.use_llm_explanations = False
                    return

            tokenizer = AutoTokenizer.from_pretrained(self.llm_model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.llm_model_name,
                device_map="auto",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )

            self.llm_generator = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.7
            )
            logging.info("Generative LLM loaded successfully")
        except Exception as e:
            logging.error(f"Failed to load generative LLM: {e}")
            self.use_llm_explanations = False

    def mean_pooling(self, model_output, attention_mask):
        """Improved embedding extraction via mean pooling"""
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def choose_threshold_for_max_fpr(self, y_true, probs):
        """Helper to pick threshold with max TPR under an FPR ceiling"""
        fpr, tpr, thresholds = roc_curve(y_true, probs)
        valid = fpr <= self.max_fpr
        if not any(valid):
            return 0.5  # Fallback if constraint too tight
        idx = np.argmax(tpr[valid])
        return thresholds[valid][idx]

    def tnr_score(self, y_true, y_pred):
        """Custom scorer for True Negative Rate (Specificity)"""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0

    def load_and_preprocess_data(self):
        """Load and preprocess the dataset"""
        logging.info(f"Attempting to load file: {self.file_path}")
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"The file {self.file_path} does not exist.")

        self.df = pd.read_excel(self.file_path)
        logging.info(f"Columns in DataFrame: {self.df.columns.tolist()}")

        required_columns = ["user", "url", "http_content", "filename", "date", "O", "C", "E", "A", "N"]
        missing_columns = [col for col in required_columns if col not in self.df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        # Handle labels
        if "label" not in self.df.columns:
            logging.info("No 'label' column found. Setting all labels to 0 (normal).")
            self.df["label"] = 0
        else:
            # Map NaN and other invalid labels to 0
            label_mapping = {"NON": 0, "non": 0, "None": 0, None: 0, np.nan: 0, 0: 0, 1: 1}
            self.df["label"] = self.df["label"].map(label_mapping, na_action='ignore').fillna(0).astype(int)
            unexpected_labels = set(self.df["label"].unique()) - {0, 1}
            if unexpected_labels:
                logging.error(f"Unexpected labels found after mapping: {unexpected_labels}")
                raise ValueError(f"Invalid labels in dataset: {unexpected_labels}")
            logging.info(f"Label distribution after canonicalization:\n{self.df['label'].value_counts(normalize=True)}")

        # Check dataset size
        if len(self.df) < 100:
            logging.error("Dataset too small (<100 rows). Exiting.")
            raise ValueError("Dataset too small for reliable training.")

        # Handle text columns
        for col in ["url", "http_content", "filename"]:
            self.df[col] = self.df[col].astype(str).replace({"nan": "", "None": ""})

        # Date handling
        if not pd.api.types.is_datetime64_any_dtype(self.df["date"]):
            try:
                self.df["date"] = pd.to_datetime(self.df["date"], errors="coerce")
            except Exception as e:
                logging.warning(f"Date parsing failed: {e}. Attempting Excel-style date conversion.")
                self.df["date"] = pd.to_datetime(self.df["date"], unit="D", origin="1899-12-30", errors="coerce")
        missing_dates = self.df["date"].isna().sum()
        if missing_dates > 0:
            logging.warning(f"Dropping {missing_dates} rows with missing dates.")
            self.df = self.df.dropna(subset=["date"]).reset_index(drop=True)

        self.df["hour"] = self.df["date"].dt.hour
        self.df["day_of_week"] = self.df["date"].dt.dayofweek

        return self.df

    def generate_features(self):
        """Generate features for the model"""
        # URL domains
        self.df["url_domain"] = self.df["url"].apply(lambda x: urlparse(x).netloc if pd.notnull(x) else "")

        # OCEAN keyword-based features with word boundaries
        ocean_keywords = {
            "openness": ["creative", "innovative", "curious", "imaginative", "open-minded"],
            "conscientiousness": ["organized", "responsible", "diligent", "disciplined", "hardworking"],
            "extraversion": ["outgoing", "sociable", "energetic", "talkative", "enthusiastic"],
            "agreeableness": ["cooperative", "team player", "kind", "helpful", "empathetic"],
            "neuroticism": ["anxious", "stressed", "emotional", "nervous", "moody"]
        }
        for trait, keywords in ocean_keywords.items():
            kw_pattern = r'\b(' + '|'.join(keywords) + r')\b'
            self.df[f"has_{trait}"] = self.df["http_content"].str.contains(kw_pattern, case=False, na=False,
                                                                          regex=True).astype(int)
            self.df[f"url_has_{trait}"] = self.df["url"].str.contains(kw_pattern, case=False, na=False,
                                                                     regex=True).astype(int)

        # Job portal features
        job_portals = ["linkedin", "monster", "careerbuilder", "indeed", "craigslist", "job-hunt", "raytheon", "boeing",
                       "northropgrumman"]
        for portal in job_portals:
            kw_pattern = r'\b' + portal + r'\b'
            self.df[f"is_{portal}"] = self.df["url"].str.contains(kw_pattern, case=False, na=False, regex=True).astype(int)

        # Job-related keywords
        job_keywords = ["resume", "job", "engineer", "management", "skills", "passion", "sales"]
        for kw in job_keywords:
            kw_pattern = r'\b' + kw + r'\b'
            self.df[f"has_{kw}"] = self.df["http_content"].str.contains(kw_pattern, case=False, na=False,
                                                                       regex=True).astype(int)

        # Categorical encoding
        self.df["user_encoded"] = LabelEncoder().fit_transform(self.df["user"])
        self.df["activity_encoded"] = LabelEncoder().fit_transform(self.df["activity"])
        self.df["pc_encoded"] = LabelEncoder().fit_transform(self.df["pc"])
        self.df["user_id_from_filename"] = self.df["filename"].str.extract(r"([A-Z]{3}\d{4})")
        self.df["user_id_from_filename_encoded"] = LabelEncoder().fit_transform(
            self.df["user_id_from_filename"].fillna("unknown"))

        # BERT embeddings with improved mean pooling
        self.df['story'] = (
            "User " + self.df['user'] + " on " + self.df['date'].astype(str).str[:10] +
            ", with OCEAN traits O:" + self.df['O'].astype(str) +
            ", C:" + self.df['C'].astype(str) + ", E:" + self.df['E'].astype(str) +
            ", A:" + self.df['A'].astype(str) + ", N:" + self.df['N'].astype(str) +
            ", performed activity " + self.df['activity'] +
            " at url: " + self.df['url'] + " with content: " + self.df['http_content']
        )

        # Load BERT model and tokenizer
        model_name = "distilbert-base-uncased"
        logging.info(f"Loading BERT model: {model_name}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
        except Exception as e:
            logging.error(f"Failed to load model: {e}")
            raise

        # Move model to GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()

        # Generate embeddings in batches
        stories = self.df['story'].tolist()
        self.batch_size = min(self.batch_size, len(stories) // 10 + 1)
        embeddings = []
        for i in range(0, len(stories), self.batch_size):
            batch_stories = stories[i:i + self.batch_size]
            logging.info(f"Processing batch {i // self.batch_size + 1}/{len(stories) // self.batch_size + 1}")
            inputs = tokenizer(batch_stories, return_tensors="pt", padding=True, truncation=True, max_length=512)
            inputs = {key: val.to(device) for key, val in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                pooled = self.mean_pooling(outputs, inputs["attention_mask"])
                embeddings_batch = pooled.cpu().numpy()
                embeddings.extend(embeddings_batch)

        # Convert embeddings to DataFrame
        embedding_df = pd.DataFrame(np.vstack(embeddings), columns=[f'embed_{i}' for i in range(embeddings[0].shape[0])])
        self.df = pd.concat([self.df, embedding_df], axis=1)

        # Validate labels after feature generation
        nan_count = self.df["label"].isna().sum()
        if nan_count > 0:
            logging.warning(f"Found {nan_count} NaN values in 'label' after feature generation. Filling with 0.")
            self.df["label"] = self.df["label"].fillna(0).astype(int)

        return self.df

    def plot_probability_distributions(self, probs):
        """Visualize probability distributions for each class"""
        neg_probs = probs[self.y_test == 0]
        pos_probs = probs[self.y_test == 1]

        plt.figure(figsize=(10, 6))
        plt.hist(neg_probs, bins=50, alpha=0.6, label='Normal (0)', color='blue')
        plt.hist(pos_probs, bins=50, alpha=0.6, label='Insider (1)', color='red')
        plt.legend()
        plt.title("Predicted Probability Distributions")
        plt.xlabel("Predicted Probability")
        plt.ylabel("Frequency")
        plt.savefig("probability_distributions.png")
        plt.close()

        # Precision-Recall curve
        precision, recall, thresholds = precision_recall_curve(self.y_test, probs)
        plt.figure(figsize=(10, 6))
        plt.plot(recall, precision, marker='.')
        plt.title("Precision-Recall Curve")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.savefig("precision_recall_curve.png")
        plt.close()

    def train_and_evaluate_model(self):
        """Train and evaluate the model"""
        embed_cols = [col for col in self.df.columns if col.startswith('embed_')]
        self.features = [
            "user_encoded", "activity_encoded", "pc_encoded",
            "hour", "day_of_week", "O", "C", "E", "A", "N",
            "has_openness", "has_conscientiousness", "has_extraversion", "has_agreeableness",
            "has_neuroticism",
            "url_has_openness", "url_has_conscientiousness", "url_has_extraversion",
            "url_has_agreeableness", "url_has_neuroticism",
            "is_linkedin", "is_monster", "is_careerbuilder", "is_indeed", "is_craigslist",
            "is_job-hunt", "is_raytheon", "is_boeing", "is_northropgrumman",
            "has_resume", "has_job", "has_engineer", "has_management", "has_skills", "has_passion",
            "has_sales",
            "user_id_from_filename_encoded"
        ] + embed_cols

        # Log available features for debugging
        logging.info(f"Available features in DataFrame: {self.df.columns.tolist()}")
        missing_features = [feature for feature in self.features if feature not in self.df.columns]
        if missing_features:
            logging.error(f"Missing features in DataFrame: {missing_features}")
            raise KeyError(f"Missing features in DataFrame: {missing_features}")

        # Log label distribution
        logging.info(f"Label distribution:\n{self.df['label'].value_counts(normalize=True)}")

        X = self.df[self.features].fillna(0)
        y = self.df["label"]
        groups = self.df["user"]

        # Debug: Check for NaN and unique labels
        logging.info(f"NaN count in y (labels): {y.isna().sum()}")
        logging.info(f"NaN count in X (features): {X.isna().sum().sum()}")
        logging.info(f"Unique values in y: {y.unique()}")

        if len(y.unique()) < 2:
            logging.warning("Dataset contains only one class. Skipping model training.")
            return None, X, y, None, {"error": "Single-class dataset"}

        if len(y) < 100:
            logging.warning("Dataset too small for reliable training/CV. Skipping.")
            return None, X, y, None, {"error": "Dataset too small"}

        # Group-aware split
        gss = GroupShuffleSplit(test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        X_train, self.X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, self.y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Handle class imbalance with SMOTEENN
        if sum(y_train == 1) < 10:
            logging.warning("Too few positive samples for SMOTEENN. Skipping resampling.")
        else:
            sampler = SMOTEENN(random_state=42)
            X_train, y_train = sampler.fit_resample(X_train, y_train)
            logging.info(f"Label distribution after SMOTEENN:\n{pd.Series(y_train).value_counts(normalize=True)}")

        # Pipeline with Random Forest
        pipeline = Pipeline([
            ('pca', PCA()),
            ('clf', RandomForestClassifier(random_state=42, class_weight={0: 2, 1: 1}))
        ])

        # Hyperparameter tuning
        param_grid = {
            'pca__n_components': [5, 10, None],
            'clf__n_estimators': [50, 100],
            'clf__max_depth': [5, 10],
            'clf__class_weight': [{0: 2, 1: 1}, {0: 3, 1: 1}, 'balanced']
        }

        scoring = {
            'f1': 'f1',
            'tnr': make_scorer(self.tnr_score)
        }

        grid = GridSearchCV(
            pipeline,
            param_grid,
            cv=10,
            scoring=scoring,
            refit='f1',
            n_jobs=-1
        )
        grid.fit(X_train, y_train)
        self.model = grid.best_estimator_
        logging.info(f"Best parameters: {grid.best_params_}")

        # Calibrate probabilities
        pca = self.model.named_steps['pca']
        base_clf = self.model.named_steps['clf']
        X_train_pca = pca.transform(X_train)
        calibrated_clf = CalibratedClassifierCV(base_clf, cv=5, method='isotonic')
        calibrated_clf.fit(X_train_pca, y_train)

        # Get calibrated probabilities and apply FPR-controlled threshold
        probs = calibrated_clf.predict_proba(pca.transform(self.X_test))[:, 1]
        threshold = self.choose_threshold_for_max_fpr(self.y_test, probs)
        self.y_pred = (probs >= threshold).astype(int)
        logging.info(f"Using calibrated threshold {threshold:.3f} to control FPR")

        # Plot probability distributions
        self.plot_probability_distributions(probs)

        # Metrics
        accuracy = accuracy_score(self.y_test, self.y_pred)
        precision = precision_score(self.y_test, self.y_pred, zero_division=0)
        recall = recall_score(self.y_test, self.y_pred, zero_division=0)
        roc_auc = roc_auc_score(self.y_test, probs)
        tn, fp, fn, tp = confusion_matrix(self.y_test, self.y_pred).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
        cv_scores = cross_val_score(self.model, X, y, cv=10, scoring='f1')

        self.metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "roc_auc": roc_auc,
            "fpr": fpr,
            "tnr": tnr,
            "cv_f1_mean": cv_scores.mean(),
            "cv_f1_std": cv_scores.std(),
            "threshold": threshold
        }

        logging.info("\nModel Performance Metrics:")
        for key, value in self.metrics.items():
            logging.info(f"{key.capitalize()}: {value:.4f}")

        # Save model and metrics
        joblib.dump(self.model, "insider_detection_model.pkl")
        pd.DataFrame(self.metrics, index=[0]).to_csv("metrics.csv", index=False)
        self.df.to_csv("processed_data.csv", index=False)

        return self.model, self.X_test, self.y_test, self.y_pred, self.metrics

    def generate_llm_explanation(self, alert_row, shap_values, sample_idx):
        """Generate human-readable explanation using LLM"""
        if not self.use_llm_explanations or self.llm_generator is None:
            return None

        # Get top contributing features from SHAP
        if isinstance(shap_values, list):
            shap_vals = shap_values[1][sample_idx]
        else:
            shap_vals = shap_values[sample_idx]

        top_feature_indices = np.argsort(np.abs(shap_vals))[-3:]
        top_features = [f"PCA_Component_{i}" for i in top_feature_indices]

        prompt = (
            "Examples of suspicious behavior explanations:\n"
            "1. User visited job portals multiple times, indicating potential job search.\n"
            "2. Late-night activity on sensitive URLs suggests unauthorized access.\n\n"
            f"Alert: User {alert_row['user']} visited {alert_row['url']} on {alert_row['date']}.\n"
            f"Content snippet: {alert_row['http_content'][:200]}\n"
            f"Prediction: insider risk (label=1).\n"
            f"Top contributing features: {', '.join(top_features)}\n"
            "Explain why this behavior is suspicious in 1-2 sentences."
        )

        try:
            out = self.llm_generator(prompt)[0]["generated_text"]
            return out.split("Explain why this behavior is suspicious")[-1].strip()
        except Exception as e:
            logging.error(f"Error generating LLM explanation: {e}")
            return None

    def generate_alerts(self):
        """Generate alerts for suspicious activities"""
        if self.y_pred is None:
            logging.warning("No predictions available. Using original labels for alerts.")
            self.y_pred = self.df.loc[self.X_test.index, "label"]

        df_test = self.X_test.copy()
        df_test["predicted_label"] = self.y_pred
        df_test["user"] = self.df.loc[self.X_test.index, "user"]
        df_test["url"] = self.df.loc[self.X_test.index, "url"]
        df_test["http_content"] = self.df.loc[self.X_test.index, "http_content"]
        df_test["date"] = self.df.loc[self.X_test.index, "date"]
        df_test["hour"] = df_test["date"].dt.floor("h")

        alerts = df_test[df_test["predicted_label"] == 1][
            ["user", "url", "http_content", "date", "hour", "is_linkedin", "is_monster", "predicted_label"]
        ]

        if alerts.empty:
            logging.info("No suspicious activities detected.")
            return pd.DataFrame(), pd.DataFrame()

        suspicious_users = alerts.groupby(["user", "hour"]).size().reset_index(name="alert_count")
        suspicious_users = suspicious_users[suspicious_users["alert_count"] > 3]

        # User-level aggregation
        user_summary = alerts.groupby("user").agg(
            event_count=('predicted_label', 'count'),
            unique_urls=('url', 'nunique'),
            avg_hour=('hour', 'mean')
        ).reset_index()
        user_summary = user_summary[user_summary['event_count'] > 3]
        logging.info("\nUser-Level Summary (Aggregated Suspicious Events):")
        logging.info(user_summary)

        # Generate SHAP explanations if requested
        if self.use_llm_explanations:
            shap_values = self.generate_shap_explanations()
            if shap_values is not None:
                alerts["explanation"] = ""
                for idx, row in alerts.iterrows():
                    sample_idx = df_test.index.get_loc(idx)
                    explanation = self.generate_llm_explanation(row, shap_values, sample_idx)
                    if explanation:
                        alerts.at[idx, "explanation"] = explanation
                        logging.info(f"\nAlert Explanation for {row['user']}:\n{explanation}")

        logging.info("\nSample Alerts for Job Search Behavior:")
        for _, row in alerts.head().iterrows():
            logging.info(
                f"User {row['user']} on {row['date']} visited {row['url']} (LinkedIn: {row['is_linkedin']}, Monster: {row['is_monster']})"
            )
            logging.info(f"Content: {row['http_content'][:50]}...")
            if "explanation" in row:
                logging.info(f"Explanation: {row['explanation']}")

        logging.info("\nSuspicious Users (Alerts > 3 per hour):")
        logging.info(suspicious_users)

        return alerts, suspicious_users

    def generate_shap_explanations(self):
        """Generate SHAP explanations for model predictions"""
        if self.model is None:
            logging.warning("No model available. Skipping SHAP explanations.")
            return None

        pca_transformer = self.model.named_steps['pca']
        clf = self.model.named_steps['clf']
        X_background = self.df[self.features].fillna(0)
        X_background_pca = pca_transformer.transform(X_background)
        X_test_pca = pca_transformer.transform(self.X_test)

        explainer = shap.TreeExplainer(clf, X_background_pca)
        shap_values = explainer.shap_values(X_test_pca)

        if isinstance(shap_values, list):
            plot_values = shap_values[1]
        else:
            plot_values = shap_values

        if len(plot_values.shape) > 2:
            plot_values = plot_values[:, :, 0]

        shap.summary_plot(plot_values, X_test_pca,
                         feature_names=[f"PCA_Component_{i}" for i in range(pca_transformer.n_components_)],
                         show=False)
        plt.savefig("shap_summary_plot.png")
        plt.close()

        # Map PCA components to original features
        components = pca_transformer.components_
        feature_contributions = pd.DataFrame(components, columns=self.features)
        logging.info("\nTop contributing original features per PCA component:")
        for i, row in feature_contributions.iterrows():
            top_features = row.abs().nlargest(3).index.tolist()
            logging.info(f"PCA_Component_{i}: {top_features}")

        importances = pd.DataFrame({
            "Feature": [f"PCA_Component_{i}" for i in range(pca_transformer.n_components_)],
            "Importance": np.abs(plot_values).mean(axis=0)
        }).sort_values("Importance", ascending=False)

        logging.info("\nFeature Importance (PCA-transformed):")
        logging.info(importances.head(10))

        return shap_values

    def run(self):
        """Run the entire pipeline"""
        logging.info("Current working directory: " + os.getcwd())
        logging.info("Files in directory: " + str(os.listdir(os.getcwd())))

        self.load_and_preprocess_data()
        if self.df is None:
            logging.error("Failed to load data. Exiting.")
            return

        self.generate_features()
        self.train_and_evaluate_model()
        self.generate_alerts()
        self.generate_shap_explanations()

if __name__ == "__main__":
    file_path = r"D:\CV Neda\New folder\dataset\r4.2 (2)\r4.2\amazon-employee-access-challenge\Nanamou\data_rowsNanamou.xlsx"
    pipeline = InsiderDetectionPipeline(
        file_path,
        use_llm_explanations=False,
        llm_model_name="mistralai/Mistral-7B-v0.1",
        max_fpr=0.1,
        batch_size=16
    )
    pipeline.run()