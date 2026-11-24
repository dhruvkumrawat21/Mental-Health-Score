import os
import joblib
import pandas as pd
import numpy as np
import shap
from typing import List, Dict, Any
from core.config import MODEL_PATH
from models.schemas import FeatureContribution

class ShapExplainerService:
    """
    Computes local feature attributions using SHAP TreeExplainer on Random Forest.
    Fulfills State Street requirements for Explainable AI (XAI) and model transparency.
    """
    def __init__(self, model_path: str = MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}. Run retrain_model.py first.")

        self.pipeline = joblib.load(model_path)
        self.preprocessor = self.pipeline.named_steps['preprocessor']
        self.rf_model = self.pipeline.named_steps['rf']
        self.explainer = shap.TreeExplainer(self.rf_model)
        try:
            self.feature_names = list(self.preprocessor.get_feature_names_out())
        except Exception:
            # Fallback if FunctionTransformer in saved pkl lacked feature_names_out
            self.feature_names = (
                ['Skewed_Pipeline__Study_Hours'] +
                [f'Plain_Numeric__{c}' for c in ['Age', 'Avg_Daily_Usage_Hours', 'Daily_Unlocks', 'Physical_Activity_Hours', 'Sleep_Hours_Per_Night']] +
                ['Ordinal__Stress_Level'] +
                [f'Normal__{i}' for i in range(25)]
            )

    def explain_instance(self, input_df: pd.DataFrame) -> List[FeatureContribution]:
        """
        Transforms input through the ColumnTransformer, computes exact Shapley values,
        and aggregates them into human-interpretable feature contribution insights.
        """
        # Transform the single row
        transformed_row = self.preprocessor.transform(input_df)
        shap_values = self.explainer.shap_values(transformed_row)[0]

        # Aggregate one-hot and scaled features back to original logical features
        logical_map = {
            "Sleep_Hours_Per_Night"   : 0.0,
            "Daily_Unlocks"           : 0.0,
            "Avg_Daily_Usage_Hours"   : 0.0,
            "Stress_Level"            : 0.0,
            "Physical_Activity_Hours" : 0.0,
            "Study_Hours"             : 0.0,
            "Age"                     : 0.0,
            "Social_Media_Profile"    : 0.0,
        }

        for fname, val in zip(self.feature_names, shap_values):
            if "Sleep_Hours_Per_Night" in fname:
                logical_map["Sleep_Hours_Per_Night"] += val
            elif "Daily_Unlocks" in fname:
                logical_map["Daily_Unlocks"] += val
            elif "Avg_Daily_Usage_Hours" in fname:
                logical_map["Avg_Daily_Usage_Hours"] += val
            elif "Stress_Level" in fname or "Ordinal" in fname:
                logical_map["Stress_Level"] += val
            elif "Physical_Activity_Hours" in fname:
                logical_map["Physical_Activity_Hours"] += val
            elif "Study_Hours" in fname:
                logical_map["Study_Hours"] += val
            elif "Age" in fname:
                logical_map["Age"] += val
            else:
                logical_map["Social_Media_Profile"] += val

        # Generate descriptive insights based on feature value and Shapley direction
        row = input_df.iloc[0]
        contributions: List[FeatureContribution] = []

        for feat, impact in logical_map.items():
            impact_pts = round(float(impact), 2)
            if abs(impact_pts) < 0.01:
                continue

            direction = "positive" if impact_pts > 0 else "negative"

            if feat == "Sleep_Hours_Per_Night":
                insight = (
                    f"Healthy sleep of {row['Sleep_Hours_Per_Night']} hrs supported emotional stability (+{impact_pts} pts)"
                    if impact_pts > 0 else
                    f"Low sleep duration of {row['Sleep_Hours_Per_Night']} hrs created cognitive fatigue ({impact_pts} pts)"
                )
            elif feat == "Daily_Unlocks":
                insight = (
                    f"Controlled phone check-ins ({row['Daily_Unlocks']} unlocks) helped sustain focus (+{impact_pts} pts)"
                    if impact_pts > 0 else
                    f"Frequent phone unlocks ({row['Daily_Unlocks']} times/day) fragmented attention ({impact_pts} pts)"
                )
            elif feat == "Avg_Daily_Usage_Hours":
                insight = (
                    f"Balanced screen time ({row['Avg_Daily_Usage_Hours']} hrs) kept cognitive load low (+{impact_pts} pts)"
                    if impact_pts > 0 else
                    f"High screen time ({row['Avg_Daily_Usage_Hours']} hrs) increased digital fatigue ({impact_pts} pts)"
                )
            elif feat == "Physical_Activity_Hours":
                insight = (
                    f"Regular exercise ({row['Physical_Activity_Hours']} hrs/day) released neurotrophic benefits (+{impact_pts} pts)"
                    if impact_pts > 0 else
                    f"Sedentary routine ({row['Physical_Activity_Hours']} hrs activity) limited dopamine rebalancing ({impact_pts} pts)"
                )
            elif feat == "Stress_Level":
                insight = (
                    f"Reported {row['Stress_Level']} stress level was managed well (+{impact_pts} pts)"
                    if impact_pts > 0 else
                    f"Elevated stress ({row['Stress_Level']}) added substantial mental strain ({impact_pts} pts)"
                )
            elif feat == "Study_Hours":
                insight = (
                    f"Structured academic study ({row['Study_Hours']} hrs) provided productive structure (+{impact_pts} pts)"
                    if impact_pts > 0 else
                    f"Study hours ({row['Study_Hours']} hrs) placed strain on work-rest balance ({impact_pts} pts)"
                )
            else:
                insight = f"{feat.replace('_', ' ')} contributed {impact_pts:+} pts to baseline wellness score."

            contributions.append(FeatureContribution(
                feature=feat,
                impact_points=impact_pts,
                direction=direction,
                insight=insight
            ))

        # Sort features by absolute impact magnitude
        contributions.sort(key=lambda x: abs(x.impact_points), reverse=True)
        return contributions[:5]
