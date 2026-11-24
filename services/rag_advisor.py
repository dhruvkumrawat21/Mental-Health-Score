import json
import os
from pathlib import Path
from typing import List, Dict, Any
from core.config import BASE_DIR, GEMINI_API_KEY
from models.schemas import WellnessActionPlan, ActionItem

GUIDELINES_PATH = BASE_DIR / "data" / "wellness_guidelines.json"

class RagAdvisorService:
    """
    Retrieval-Augmented Generation (RAG) Cognitive Wellness Engine.
    Grounds LLM recommendations in clinically vetted student lifestyle protocols,
    eliminating hallucinated medical advice.
    """
    def __init__(self, guidelines_path: Path = GUIDELINES_PATH):
        if not os.path.exists(guidelines_path):
            raise FileNotFoundError(f"Guidelines knowledge base not found at {guidelines_path}")

        with open(guidelines_path, "r", encoding="utf-8") as f:
            self.guidelines: List[Dict[str, Any]] = json.load(f)

    def retrieve_guidelines(self, student_data: Dict[str, Any], score: float) -> List[Dict[str, Any]]:
        """
        Retrieval Step: Filters and scores evidence-based lifestyle guidelines
        matching the student's highest behavioral risk vectors.
        """
        matched = []
        sleep = float(student_data.get("sleep_hours_per_night", 7.0))
        unlocks = int(student_data.get("daily_unlocks", 50))
        usage = float(student_data.get("avg_daily_usage_hours", 3.0))
        exercise = float(student_data.get("physical_activity_hours", 1.0))
        stress = student_data.get("stress_level", "Medium")

        for g in self.guidelines:
            if g["id"] == "SLEEP_01" and sleep < 6.5:
                matched.append(g)
            elif g["id"] == "SCREEN_01" and unlocks > 70:
                matched.append(g)
            elif g["id"] == "SCREEN_02" and usage > 4.5:
                matched.append(g)
            elif g["id"] == "PHYS_01" and exercise < 1.0:
                matched.append(g)
            elif g["id"] == "STRESS_01" and stress in ["High", "Very High"]:
                matched.append(g)

        # Ensure we always provide 3 complete actionable steps by padding with baseline protocols
        for g in self.guidelines:
            if len(matched) >= 3:
                break
            if g not in matched:
                matched.append(g)

        return matched[:3]

    def generate_plan(self, student_data: Dict[str, Any], score: float) -> WellnessActionPlan:
        """
        Augmentation & Generation Step:
        Retrieves matching protocols and synthesizes an actionable, empathetic 3-step wellness plan.
        Uses Google Gemini API when available, with a deterministic grounded fallback.
        """
        risk_level = (
            "Severe" if score < 4.5 else
            ("High" if score < 6.0 else
             ("Moderate" if score < 7.5 else "Thriving"))
        )

        retrieved = self.retrieve_guidelines(student_data, score)
        sources = [f"{g['title']} ({g['evidence_source']})" for g in retrieved]

        # 1. Try Gemini GenAI synthesis if API Key is configured
        if GEMINI_API_KEY and len(GEMINI_API_KEY.strip()) > 10:
            try:
                import google.generativeai as genai
                genai.configure(api_key=GEMINI_API_KEY)
                model = genai.GenerativeModel("gemini-flash-lite-latest")

                context_text = "\n".join([f"- {g['title']}: {g['guideline_text']} | Action: {g['recommendation']}" for g in retrieved])
                prompt = f"""
You are an empathetic, evidence-based Student Wellness AI Advisor.
Student Profile:
- Predicted Wellness Score: {score}/10 (Risk Level: {risk_level})
- Sleep: {student_data.get('sleep_hours_per_night')} hrs/night
- Daily Screen Time: {student_data.get('avg_daily_usage_hours')} hrs
- Daily Unlocks: {student_data.get('daily_unlocks')} times
- Stress Level: {student_data.get('stress_level')}

Ground-truth clinical guidelines context:
{context_text}

Task:
Write a concise, professional 2-sentence clinical synthesis explaining how their daily sleep, screen, and stress habits interact to shape this wellness score, and why the restorative protocol below is vital.
Do NOT output numbered steps. Do NOT give medical prescriptions. Return ONLY the 2-sentence synthesis.
"""
                response = model.generate_content(prompt)
                ai_text = response.text.strip()
                
                action_items = []
                for idx, g in enumerate(retrieved, start=1):
                    action_items.append(ActionItem(
                        step_number=idx,
                        title=g["title"],
                        recommendation=g["recommendation"],
                        target_metric=g["target_metric"]
                    ))

                clean_summary = ai_text.strip()
                if len(clean_summary) > 800:
                    clean_summary = clean_summary[:800].rsplit(" ", 1)[0] + "..."

                return WellnessActionPlan(
                    risk_level=risk_level,
                    clinical_summary=clean_summary,
                    grounded_guidelines=sources,
                    action_items=action_items,
                    advisor_type="Google Gemini LLM + RAG (Live)"
                )
            except Exception as e:
                # Log error and fall through to grounded template
                pass

        # 2. Deterministic Grounded RAG Fallback (Zero external network failure risk)
        summary = (
            f"Student exhibits a wellness score of {score:.2f}/10 (Clinical Risk Category: {risk_level}). "
            f"Primary behavioral bottlenecks stem from {retrieved[0]['category'].replace('_', ' ')} "
            f"and daily digital lifestyle patterns. Adhering to the evidence-based protocol below will accelerate restorative recovery."
        )

        action_items = []
        for idx, g in enumerate(retrieved, start=1):
            action_items.append(ActionItem(
                step_number=idx,
                title=g["title"],
                recommendation=g["recommendation"],
                target_metric=g["target_metric"]
            ))

        return WellnessActionPlan(
            risk_level=risk_level,
            clinical_summary=summary,
            grounded_guidelines=sources,
            action_items=action_items,
            advisor_type="RAG Clinical Protocol Engine (Ground-Truth)"
        )
